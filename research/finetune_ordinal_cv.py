"""Phase 2 (EXP-005): Context-Aware Ordinal Multi-Task Fine-Tuning on GPU.

    .venv-gpu\\Scripts\\python.exe -m research.finetune_ordinal_cv --enc specter2 --seeds 0
    .venv-gpu\\Scripts\\python.exe -m research.finetune_ordinal_cv --enc deberta_v3_base --seeds 0 --folds 0 1 2 3 4

Key upgrades over EXP-004:
  1. Q-10 neighbor context: input includes position decile, DOI type, and immediate prev/next titles in (venue, year).
     (Zero label leakage: metadata only, NFR-05, Q-10 approved 2026-11-25.)
  2. 4-head cumulative ordinal BCE (y >= 2, 3, 4, 5) with weights [1.5, 1.0, 1.0, 1.0]:
     pb = P(y >= 2), eg = mean_k P(y >= k) = E[(y - 1) / 4].
  3. Gradient accumulation (bs=16, accum=2, max_len=160, bf16 autocast) to fit 4 GB VRAM cleanly.
"""
from __future__ import annotations

import argparse
import gc
import math
import os
import time

import numpy as np
import pandas as pd

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

from research.ens_compare import compare, exp004, restrict
from research.finetune_cv import OUT
from src.data import load_all
from src.embeddings import MODELS as BASE_MODELS
from src.embeddings import PREFIX
from src.features_q10 import parse_doi
from src.validation import folds, scored_mask

ORD_MODELS = {
    **BASE_MODELS,
    "deberta_v3_base": "microsoft/deberta-v3-base",
    "roberta_base": "FacebookAI/roberta-base",
    "modernbert": "answerdotai/ModernBERT-base",
}
LOSS_WEIGHTS = (1.5, 1.0, 1.0, 1.0)


def free_gpu():
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def build_context_texts(all_meta: pd.DataFrame, use_context: bool = True, enc_prefix: str = "") -> dict[int, str]:
    """Map paper id -> formatted input text (with Q-10 neighbor titles when use_context=True)."""
    df = all_meta.sort_values("id").reset_index(drop=True)
    texts: dict[int, str] = {}
    for (v, yr), g in df.groupby(["venue", "year"]):
        g = g.reset_index(drop=True)
        cnt = len(g)
        for i in range(cnt):
            r = g.iloc[i]
            pid = int(r["id"])
            if not use_context:
                texts[pid] = f"{enc_prefix}{v} {yr}: {r['title']}"
                continue
            decile = int(i * 10 / max(cnt, 1)) + 1
            _, _, dtype = parse_doi(r["doi"])
            prev_t = g.iloc[i - 1]["title"][:70] if i > 0 else "START"
            next_t = g.iloc[i + 1]["title"][:70] if i + 1 < cnt else "END"
            texts[pid] = (
                f"{enc_prefix}{v} {yr} p{decile}/10 {dtype}: {r['title']} "
                f"| prev: {prev_t} | next: {next_t}"
            )
    return texts


def mean_pool(last_hidden, attention_mask):
    import torch

    mask = attention_mask.unsqueeze(-1).type_as(last_hidden)
    summed = (last_hidden * mask).sum(dim=1)
    denom = mask.sum(dim=1).clamp(min=1e-9)
    return summed / denom


def train_and_predict_ordinal(
    model_name: str,
    train_texts: list[str],
    y: np.ndarray,
    val_texts: list[str],
    seed: int,
    device: str,
    epochs: int = 4,
    bs: int = 16,
    accum: int = 2,
    max_len: int = 160,
    lr: float = 2e-5,
    head_lr: float = 1e-3,
    scale: float = 20.0,
) -> np.ndarray:
    import torch
    from transformers import AutoModel, AutoTokenizer

    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    tok = AutoTokenizer.from_pretrained(model_name)
    enc = AutoModel.from_pretrained(model_name, dtype=torch.float32).to(device)
    dim = enc.config.hidden_size
    head = torch.nn.Linear(dim, 4).to(device)

    opt = torch.optim.AdamW(
        [{"params": enc.parameters(), "lr": lr}, {"params": head.parameters(), "lr": head_lr}],
        lr=lr,
        weight_decay=0.01,
        fused=(device == "cuda"),
    )
    total_opt_steps = epochs * math.ceil(math.ceil(len(y) / bs) / accum)
    warm = max(1, int(total_opt_steps * 0.1))
    sch = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / warm, max(0.0, (total_opt_steps - s) / max(1, total_opt_steps - warm)))
    )

    targets_np = np.column_stack([(y >= thr).astype(np.float32) for thr in (2, 3, 4, 5)])
    yt = torch.from_numpy(targets_np).to(device)
    lw = torch.tensor(LOSS_WEIGHTS, dtype=torch.float32, device=device)

    rng = np.random.default_rng(seed)
    enc.train()
    head.train()
    opt.zero_grad(set_to_none=True)

    for _ in range(epochs):
        order = rng.permutation(len(y))
        n_batches = math.ceil(len(y) / bs)
        for b_idx in range(n_batches):
            bi = order[b_idx * bs : (b_idx + 1) * bs]
            batch_txt = [train_texts[i] for i in bi]
            inp = tok(batch_txt, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
            inp = {k: v.to(device) for k, v in inp.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                out_enc = enc(**inp)
                pooled = mean_pool(out_enc.last_hidden_state, inp["attention_mask"]).float()
            emb = torch.nn.functional.normalize(pooled, dim=-1)
            logits = head(scale * emb)
            loss_mat = torch.nn.functional.binary_cross_entropy_with_logits(logits, yt[bi], reduction="none")
            loss = (loss_mat * lw).mean() / accum
            loss.backward()
            if (b_idx + 1) % accum == 0 or (b_idx + 1) == n_batches:
                opt.step()
                sch.step()
                opt.zero_grad(set_to_none=True)

    enc.eval()
    head.eval()
    preds = []
    with torch.no_grad():
        for s in range(0, len(val_texts), 64):
            inp = tok(val_texts[s : s + 64], padding=True, truncation=True, max_length=max_len, return_tensors="pt")
            inp = {k: v.to(device) for k, v in inp.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                out_enc = enc(**inp)
                pooled = mean_pool(out_enc.last_hidden_state, inp["attention_mask"]).float()
            emb = torch.nn.functional.normalize(pooled, dim=-1)
            q = torch.sigmoid(head(scale * emb)).float().cpu().numpy()
            preds.append(q)

    del opt, sch, enc, head, tok, yt, lw
    free_gpu()
    return np.vstack(preds)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--enc", required=True, choices=sorted(ORD_MODELS))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--max-len", type=int, default=160)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--no-context", action="store_true")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()

    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_name = ORD_MODELS[a.enc]
    enc_prefix = PREFIX.get(a.enc, "")
    ctx_tag = "noctx" if a.no_context else "ctx"
    tag_str = f"_{a.tag}" if a.tag else ""
    run_name = f"ft_ord_{ctx_tag}_{a.enc}{tag_str}"
    print(f"{run_name}: model={model_name} device={device} args={vars(a)}", flush=True)

    tr, te = load_all()
    all_meta = pd.concat(
        [tr[["id", "venue", "year", "title", "doi"]], te[["id", "venue", "year", "title", "doi"]]],
        ignore_index=True,
    )
    text_map = build_context_texts(all_meta, use_context=not a.no_context, enc_prefix=enc_prefix)

    rows = []
    t0 = time.time()
    for seed in a.seeds:
        for k, (ia, iv) in enumerate(folds(tr, seed)):
            if k not in a.folds:
                continue
            tf = time.time()
            f_df = tr.iloc[ia]
            v_df = tr.iloc[iv]
            v_df = v_df[scored_mask(v_df)]
            tr_tx = [text_map[int(i)] for i in f_df["id"]]
            va_tx = [text_map[int(i)] for i in v_df["id"]]
            y_tr = f_df["label"].to_numpy(int)

            q = train_and_predict_ordinal(
                model_name=model_name,
                train_texts=tr_tx,
                y=y_tr,
                val_texts=va_tx,
                seed=seed,
                device=device,
                epochs=a.epochs,
                bs=a.bs,
                accum=a.accum,
                max_len=a.max_len,
                lr=a.lr,
            )
            df_f = pd.DataFrame({
                "seed": seed,
                "fold": k,
                "id": v_df["id"].to_numpy(int),
                "label": v_df["label"].to_numpy(int),
                "venue": v_df["venue"].to_numpy(),
                "pb": q[:, 0],
                "eg": q.mean(axis=1),
                "q2": q[:, 0],
                "q3": q[:, 1],
                "q4": q[:, 2],
                "q5": q[:, 3],
            })
            rows.append(df_f)
            print(f"  seed {seed} fold {k} done in {time.time() - tf:.1f}s (n={len(v_df)})", flush=True)

    oof = pd.concat(rows, ignore_index=True).set_index(["seed", "fold", "id"]).sort_index()
    out_path = OUT / f"{run_name}_oof.pkl"
    oof.to_pickle(out_path)
    print(f"saved {out_path.name} in {time.time() - t0:.1f}s", flush=True)

    if len(a.folds) == 5:
        _, E = exp004()
        Eb = restrict(E, a.seeds)
        compare(f"{run_name} (standalone)", oof.loc[Eb.index], Eb)
        # 50/50 logit blend with EXP-004
        from research.finetune_cv import logit

        c = Eb.copy()
        c["pb"] = 1.0 / (1.0 + np.exp(-0.5 * (logit(Eb.pb.to_numpy()) + logit(oof.loc[Eb.index, "pb"].to_numpy()))))
        c["eg"] = 0.5 * (Eb.eg.to_numpy() + oof.loc[Eb.index, "eg"].to_numpy())
        compare(f"0.5*E4 + 0.5*{run_name}", c, Eb)


if __name__ == "__main__":
    main()
