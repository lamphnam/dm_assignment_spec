"""Crash-proof, T4-compatible Context-Aware Ordinal Multi-Task training script for Google Colab (EXP-006).

    python -m scripts.colab_train_ordinal --enc deberta_v3_base --seeds 0 1 2 --out-dir outputs/research

Features:
  - Exact 15-fold protocol (`src/validation.py`) and Test.csv parser (`src/data.py`).
  - T4 GPU compatibility: `fp32` for DeBERTa-v3 (prevents fp16 NaN overflow), `bf16` or `fp16 + GradScaler`
    otherwise; gradient checkpointing for large encoders.
  - Per-fold checkpointing under `<out_dir>/colab_folds/` + automatic resume (skips folds already saved
    in `colab_folds/` or an existing `<out_dir>/ft_ord_ctx_<enc>_oof.pkl`).
  - Merges completed folds into `<out_dir>/ft_ord_ctx_<enc>_oof.pkl` and fits 1 full-train model (`seed=0`)
    to save `<out_dir>/test_pred_ft_ord_ctx_<enc>.npz`.
"""
from __future__ import annotations

import argparse
import gc
import math
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

from src.data import ROOT, load_all, title_key
from src.embeddings import PREFIX
from src.features_q10 import parse_doi
from src.validation import folds, scored_mask

COLAB_PRESETS = {
    "deberta_v3_base": dict(
        model_name="microsoft/deberta-v3-base",
        precision="fp32",
        grad_ckpt=False,
        bs=16,
        accum=2,
        max_len=160,
        lr=2e-5,
        epochs=4,
    ),
    "roberta_large": dict(
        model_name="FacebookAI/roberta-large",
        precision="auto_fp16",
        grad_ckpt=True,
        bs=8,
        accum=4,
        max_len=160,
        lr=1.2e-5,
        epochs=4,
    ),
    "deberta_v3_large": dict(
        model_name="microsoft/deberta-v3-large",
        precision="fp32",
        grad_ckpt=True,
        bs=8,
        accum=4,
        max_len=160,
        lr=1.2e-5,
        epochs=4,
    ),
    "scincl": dict(
        model_name="malteos/scincl",
        precision="auto_fp16",
        grad_ckpt=False,
        bs=32,
        accum=1,
        max_len=160,
        lr=2e-5,
        epochs=4,
    ),
    "mpnet": dict(
        model_name="sentence-transformers/all-mpnet-base-v2",
        precision="auto_fp16",
        grad_ckpt=False,
        bs=32,
        accum=1,
        max_len=160,
        lr=2e-5,
        epochs=4,
    ),
    "bge_large": dict(
        model_name="BAAI/bge-large-en-v1.5",
        precision="auto_fp16",
        grad_ckpt=True,
        bs=16,
        accum=2,
        max_len=160,
        lr=1.5e-5,
        epochs=4,
    ),
    "minilm": dict(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        precision="auto_fp16",
        grad_ckpt=False,
        bs=32,
        accum=1,
        max_len=160,
        lr=2e-5,
        epochs=4,
    ),
}
LOSS_WEIGHTS = (1.5, 1.0, 1.0, 1.0)


def free_gpu():
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _dblp_series_map() -> dict[str, str]:
    p1_path = ROOT / "leader_csv_file" / "proceedings.csv"
    p2_path = ROOT / "leader_csv_file" / "proceedings_contents.csv"
    if not (p1_path.exists() and p2_path.exists()):
        return {}
    p1 = pd.read_csv(p1_path)
    p2 = pd.read_csv(p2_path)
    vol_to_series = (
        p1.dropna(subset=["volume_key", "event_series"])
        .drop_duplicates("volume_key")
        .set_index("volume_key")["event_series"]
        .to_dict()
    )
    p2["tkey"] = p2["title"].fillna("").map(title_key)
    p2_dedup = p2.drop_duplicates("tkey").set_index("tkey")
    return {tk: vol_to_series.get(vk, "") for tk, vk in p2_dedup["volume_key"].items()}


def build_context_texts(all_meta: pd.DataFrame, enc_prefix: str = "", use_dblp: bool = False) -> dict[int, str]:
    """Map paper id -> Q-10 neighbor-context text within each (venue, year)."""
    ser_map = _dblp_series_map() if use_dblp else {}
    df = all_meta.sort_values("id").reset_index(drop=True)
    texts: dict[int, str] = {}
    for (v, yr), g in df.groupby(["venue", "year"]):
        g = g.reset_index(drop=True)
        cnt = len(g)
        for i in range(cnt):
            r = g.iloc[i]
            pid = int(r["id"])
            decile = int(i * 10 / max(cnt, 1)) + 1
            _, _, dtype = parse_doi(r["doi"])
            prev_t = g.iloc[i - 1]["title"][:70] if i > 0 else "START"
            next_t = g.iloc[i + 1]["title"][:70] if i + 1 < cnt else "END"
            ser = ser_map.get(title_key(r["title"]), "") if use_dblp else ""
            ser_tag = f" | series: {ser}" if ser else ""
            texts[pid] = (
                f"{enc_prefix}{v} {yr} p{decile}/10 {dtype}: {r['title']}"
                f"{ser_tag} | prev: {prev_t} | next: {next_t}"
            )
    return texts


def mean_pool(last_hidden, attention_mask):
    import torch

    mask = attention_mask.unsqueeze(-1).type_as(last_hidden)
    summed = (last_hidden * mask).sum(dim=1)
    denom = mask.sum(dim=1).clamp(min=1e-9)
    return summed / denom


def train_and_predict(
    model_name: str,
    train_texts: list[str],
    y: np.ndarray,
    pred_texts: list[str],
    seed: int,
    precision: str,
    grad_ckpt: bool,
    epochs: int,
    bs: int,
    accum: int,
    max_len: int,
    lr: float,
    head_lr: float = 1e-3,
    scale: float = 20.0,
) -> np.ndarray:
    import torch
    from transformers import AutoModel, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and precision == "auto_fp16":
        major, _ = torch.cuda.get_device_capability(0)
        amp_dtype = torch.bfloat16 if (major >= 8 and torch.cuda.is_bf16_supported()) else torch.float16
        use_amp = True
        use_scaler = amp_dtype == torch.float16
    else:
        amp_dtype = torch.float32
        use_amp = False
        use_scaler = False

    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    try:
        tok = AutoTokenizer.from_pretrained(model_name)
    except Exception:
        tok = AutoTokenizer.from_pretrained(model_name, use_fast=False)
    enc = AutoModel.from_pretrained(model_name).float().to(device)
    if grad_ckpt:
        try:
            enc.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            enc.gradient_checkpointing_enable()

    head = torch.nn.Linear(enc.config.hidden_size, 4).to(device)
    fused_ok = (device == "cuda") and (not use_scaler)
    opt_params = [{"params": enc.parameters(), "lr": lr}, {"params": head.parameters(), "lr": head_lr}]
    try:
        opt = torch.optim.AdamW(opt_params, lr=lr, weight_decay=0.01, fused=fused_ok)
    except (RuntimeError, TypeError):
        opt = torch.optim.AdamW(opt_params, lr=lr, weight_decay=0.01, fused=False)
    total_opt_steps = epochs * math.ceil(math.ceil(len(y) / bs) / accum)
    warm = max(1, int(total_opt_steps * 0.1))
    sch = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / warm, max(0.0, (total_opt_steps - s) / max(1, total_opt_steps - warm)))
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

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
            inp = tok([train_texts[i] for i in bi], padding=True, truncation=True, max_length=max_len, return_tensors="pt")
            inp = {k: v.to(device) for k, v in inp.items()}
            with torch.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                out_enc = enc(**inp)
                pooled = mean_pool(out_enc.last_hidden_state, inp["attention_mask"]).float()
            emb = torch.nn.functional.normalize(pooled, dim=-1)
            logits = head(scale * emb)
            loss_mat = torch.nn.functional.binary_cross_entropy_with_logits(logits, yt[bi], reduction="none")
            loss = (loss_mat * lw).mean() / accum
            if use_scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            if (b_idx + 1) % accum == 0 or (b_idx + 1) == n_batches:
                if use_scaler:
                    scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(list(enc.parameters()) + list(head.parameters()), max_norm=1.0)
                if use_scaler:
                    scaler.step(opt)
                    scaler.update()
                else:
                    opt.step()
                sch.step()
                opt.zero_grad(set_to_none=True)

    enc.eval()
    head.eval()
    preds = []
    with torch.no_grad():
        for s in range(0, len(pred_texts), 64):
            inp = tok(pred_texts[s : s + 64], padding=True, truncation=True, max_length=max_len, return_tensors="pt")
            inp = {k: v.to(device) for k, v in inp.items()}
            with torch.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                out_enc = enc(**inp)
                pooled = mean_pool(out_enc.last_hidden_state, inp["attention_mask"]).float()
            emb = torch.nn.functional.normalize(pooled, dim=-1)
            q = torch.sigmoid(head(scale * emb)).float().cpu().numpy()
            preds.append(q)

    q_all = np.vstack(preds)
    assert np.isfinite(q_all).all(), f"Non-finite predictions detected for {model_name}!"
    del opt, sch, scaler, enc, head, tok, yt, lw
    free_gpu()
    return q_all


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--enc", required=True, choices=sorted(COLAB_PRESETS))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--bs", type=int, default=None)
    ap.add_argument("--accum", type=int, default=None)
    ap.add_argument("--max-len", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--precision", choices=["fp32", "auto_fp16"], default=None)
    ap.add_argument("--use-dblp", action="store_true")
    ap.add_argument("--skip-test", action="store_true")
    ap.add_argument("--out-dir", default="outputs/research")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()

    import torch

    preset = dict(COLAB_PRESETS[a.enc])
    for k, arg_k in (("epochs", a.epochs), ("bs", a.bs), ("accum", a.accum), ("max_len", a.max_len), ("lr", a.lr), ("precision", a.precision)):
        if arg_k is not None:
            preset[k] = arg_k

    out_dir = Path(a.out_dir)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    fold_dir = out_dir / "colab_folds"
    fold_dir.mkdir(parents=True, exist_ok=True)

    run_name = f"ft_ord_ctx_{a.enc}{('_' + a.tag) if a.tag else ''}"
    merged_path = out_dir / f"{run_name}_oof.pkl"
    test_path = out_dir / f"test_pred_{run_name}.npz"

    dev_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    bf16_ok = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    print(f"[{run_name}] device={dev_name} bf16_supported={bf16_ok} preset={preset} use_dblp={a.use_dblp}", flush=True)

    tr, te = load_all()
    all_meta = pd.concat(
        [tr[["id", "venue", "year", "title", "doi"]], te[["id", "venue", "year", "title", "doi"]]],
        ignore_index=True,
    )
    text_map = build_context_texts(all_meta, enc_prefix=PREFIX.get(a.enc, ""), use_dblp=a.use_dblp)

    # Check if an existing merged OOF already contains some (seed, fold) pairs (e.g. seed 0 uploaded from local)
    legacy_folds: dict[tuple[int, int], pd.DataFrame] = {}
    if merged_path.exists():
        old = pd.read_pickle(merged_path).reset_index()
        for (s, k), g in old.groupby(["seed", "fold"]):
            legacy_folds[(int(s), int(k))] = g.copy()
        print(f"  found existing merged {merged_path.name} with {len(legacy_folds)} folds", flush=True)

    fold_dfs = []
    for seed in a.seeds:
        for k, (ia, iv) in enumerate(folds(tr, seed)):
            if k not in a.folds:
                continue
            fpath = fold_dir / f"{run_name}_s{seed}_f{k}.pkl"
            if fpath.exists():
                df_f = pd.read_pickle(fpath)
                print(f"  [SKIP] seed {seed} fold {k} loaded from {fpath.name}", flush=True)
                fold_dfs.append(df_f)
                continue
            if (seed, k) in legacy_folds:
                df_f = legacy_folds[(seed, k)]
                df_f.to_pickle(fpath)
                print(f"  [SKIP] seed {seed} fold {k} migrated from {merged_path.name}", flush=True)
                fold_dfs.append(df_f)
                continue

            tf = time.time()
            f_df = tr.iloc[ia]
            v_df = tr.iloc[iv]
            v_df = v_df[scored_mask(v_df)]
            tr_tx = [text_map[int(i)] for i in f_df["id"]]
            va_tx = [text_map[int(i)] for i in v_df["id"]]
            y_tr = f_df["label"].to_numpy(int)

            q = train_and_predict(
                model_name=preset["model_name"],
                train_texts=tr_tx,
                y=y_tr,
                pred_texts=va_tx,
                seed=seed,
                precision=preset["precision"],
                grad_ckpt=preset["grad_ckpt"],
                epochs=preset["epochs"],
                bs=preset["bs"],
                accum=preset["accum"],
                max_len=preset["max_len"],
                lr=preset["lr"],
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
            df_f.to_pickle(fpath)
            auc_f = roc_auc_score(df_f["label"] > 1, df_f["pb"])
            print(f"  [DONE] seed {seed} fold {k} in {time.time() - tf:.1f}s  AUC={auc_f:.4f} -> {fpath.name}", flush=True)
            fold_dfs.append(df_f)

    oof = pd.concat(fold_dfs, ignore_index=True).set_index(["seed", "fold", "id"]).sort_index()
    oof.to_pickle(merged_path)
    n_folds_done = oof.reset_index()[["seed", "fold"]].drop_duplicates().shape[0]
    auc_all = roc_auc_score(oof["label"] > 1, oof["pb"])
    print(f"[{run_name}] merged {n_folds_done} folds ({len(oof)} rows), OOF AUC={auc_all:.4f} -> {merged_path}", flush=True)

    if not a.skip_test:
        if test_path.exists():
            print(f"  [SKIP] test predictions already exist: {test_path.name}", flush=True)
        else:
            tt = time.time()
            tr_tx = [text_map[int(i)] for i in tr["id"]]
            te_tx = [text_map[int(i)] for i in te["id"]]
            q_te = train_and_predict(
                model_name=preset["model_name"],
                train_texts=tr_tx,
                y=tr["label"].to_numpy(int),
                pred_texts=te_tx,
                seed=0,
                precision=preset["precision"],
                grad_ckpt=preset["grad_ckpt"],
                epochs=preset["epochs"],
                bs=preset["bs"],
                accum=preset["accum"],
                max_len=preset["max_len"],
                lr=preset["lr"],
            )
            np.savez(
                test_path,
                id=te["id"].to_numpy(int),
                pb=q_te[:, 0],
                eg=q_te.mean(axis=1),
                q2=q_te[:, 0],
                q3=q_te[:, 1],
                q4=q_te[:, 2],
                q5=q_te[:, 3],
            )
            print(f"  [TEST DONE] {test_path.name} in {time.time() - tt:.1f}s (mean pb={q_te[:, 0].mean():.3f})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
