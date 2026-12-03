"""Portable, crash-proof, maximum-throughput T4x2 training script for EXP-007 Pure-Semantic Abstract+Topics Encoders.

Key Tesla T4 (SM 7.5) throughput optimizations:
  1. Hardware capability check (`major >= 8`): forces native FP16 Tensor Cores on T4 instead of emulated BF16 (4-5x faster).
  2. Pre-tokenization + length-bucketed shuffled batches + dynamic pad_to_multiple_of=8 (1.5-2x faster).
  3. `roberta_large` configured with `bs=16, accum=2, grad_ckpt=True` (~6-7 GB VRAM) + clean post-except OOM fallback.
  4. Exchanges 100% via CSV / NPZ / JSON (zero .pkl files, zero sklearn split mismatch).

    python -m scripts.kaggle_train_abs_ordinal --enc specter2 --data-dir data/interim --out-dir outputs/research --seeds 0 1 2
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]

KAGGLE_PRESETS = {
    "specter2": dict(
        model_name="allenai/specter2_base",
        text_col="sci_text",
        precision="auto_fp16",
        grad_ckpt=False,
        bs=32,
        accum=1,
        max_len=320,
        lr=2e-5,
        epochs=4,
    ),
    "scincl": dict(
        model_name="malteos/scincl",
        text_col="sci_text",
        precision="auto_fp16",
        grad_ckpt=False,
        bs=32,
        accum=1,
        max_len=320,
        lr=2e-5,
        epochs=4,
    ),
    "roberta_large": dict(
        model_name="FacebookAI/roberta-large",
        text_col="roberta_text",
        precision="auto_fp16",
        grad_ckpt=True,
        bs=16,
        accum=2,
        max_len=320,
        lr=1.2e-5,
        epochs=4,
    ),
    "minilm": dict(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        text_col="sci_text",
        precision="auto_fp16",
        grad_ckpt=False,
        bs=32,
        accum=1,
        max_len=320,
        lr=3e-5,
        epochs=1,
    ),
}
LOSS_WEIGHTS = (1.5, 1.0, 1.0, 1.0)


def free_gpu() -> None:
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def mean_pool(last_hidden, attention_mask):
    mask = attention_mask.unsqueeze(-1).type_as(last_hidden)
    summed = (last_hidden * mask).sum(dim=1)
    denom = mask.sum(dim=1).clamp(min=1e-9)
    return summed / denom


def _select_amp(device: str, precision: str):
    import torch

    if device == "cuda" and precision == "auto_fp16":
        major, _ = torch.cuda.get_device_capability(0)
        amp_dtype = torch.bfloat16 if (major >= 8 and torch.cuda.is_bf16_supported()) else torch.float16
        return amp_dtype, True, (amp_dtype == torch.float16)
    return torch.float32, False, False


def _collate_batch(id_lists: list[list[int]], pad_id: int, device: str) -> dict:
    import torch

    max_l = max(len(x) for x in id_lists)
    pad_len = max(8, ((max_l + 7) // 8) * 8)
    n = len(id_lists)
    input_ids = torch.full((n, pad_len), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((n, pad_len), dtype=torch.long)
    for row_i, ids in enumerate(id_lists):
        l = len(ids)
        input_ids[row_i, :l] = torch.tensor(ids, dtype=torch.long)
        attention_mask[row_i, :l] = 1
    return {
        "input_ids": input_ids.to(device, non_blocking=True),
        "attention_mask": attention_mask.to(device, non_blocking=True),
    }


def _train_and_predict_once(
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
    amp_dtype, use_amp, use_scaler = _select_amp(device, precision)

    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(False)
    try:
        tok = AutoTokenizer.from_pretrained(model_name)
    except Exception:
        tok = AutoTokenizer.from_pretrained(model_name, use_fast=False)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0

    # Pre-tokenize once per fold
    tr_ids = tok(train_texts, truncation=True, max_length=max_len, padding=False)["input_ids"]
    pr_ids = tok(pred_texts, truncation=True, max_length=max_len, padding=False)["input_ids"]
    tr_lens = np.array([len(x) for x in tr_ids], dtype=np.float32)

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
        # Jittered length-bucketed batching, then random batch order
        noisy_lens = tr_lens + rng.uniform(-24.0, 24.0, size=len(tr_lens))
        sorted_idx = np.argsort(noisy_lens, kind="mergesort")
        batches = [sorted_idx[i : i + bs] for i in range(0, len(sorted_idx), bs)]
        batch_order = rng.permutation(len(batches))
        n_batches = len(batches)

        for step_b, b_slot in enumerate(batch_order):
            bi = batches[b_slot]
            inp = _collate_batch([tr_ids[int(i)] for i in bi], pad_id, device)
            bi_t = torch.as_tensor(bi, dtype=torch.long, device=device)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                out_enc = enc(**inp)
                pooled = mean_pool(out_enc.last_hidden_state, inp["attention_mask"]).float()
            emb = torch.nn.functional.normalize(pooled, dim=-1)
            logits = head(scale * emb)
            loss_mat = torch.nn.functional.binary_cross_entropy_with_logits(logits, yt[bi_t], reduction="none")
            loss = (loss_mat * lw).mean() / accum
            if use_scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            if (step_b + 1) % accum == 0 or (step_b + 1) == n_batches:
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
    # Length-sorted inference with eval_bs=128, then unsort back to original order
    pr_order = np.argsort([len(x) for x in pr_ids], kind="mergesort")
    preds_sorted = []
    eval_bs = 128
    with torch.inference_mode():
        for s in range(0, len(pr_order), eval_bs):
            chunk_idx = pr_order[s : s + eval_bs]
            inp = _collate_batch([pr_ids[int(i)] for i in chunk_idx], pad_id, device)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                out_enc = enc(**inp)
                pooled = mean_pool(out_enc.last_hidden_state, inp["attention_mask"]).float()
            emb = torch.nn.functional.normalize(pooled, dim=-1)
            q = torch.sigmoid(head(scale * emb)).float().cpu().numpy()
            preds_sorted.append(q)

    q_sorted = np.vstack(preds_sorted)
    q_all = np.empty_like(q_sorted)
    q_all[pr_order] = q_sorted
    assert np.isfinite(q_all).all(), f"Non-finite predictions detected for {model_name}!"
    del opt, sch, scaler, enc, head, tok, yt, lw
    free_gpu()
    return q_all


def train_and_predict(**kwargs) -> np.ndarray:
    """Run training with clean post-except CUDA OOM fallback (frees traceback frame before retry)."""
    import torch

    oom = False
    try:
        return _train_and_predict_once(**kwargs)
    except torch.cuda.OutOfMemoryError:
        oom = True

    if oom:
        free_gpu()
        if kwargs["grad_ckpt"] and kwargs["bs"] <= 8:
            raise RuntimeError(f"CUDA OOM even with grad_ckpt=True and bs={kwargs['bs']}")
        fb = dict(kwargs)
        fb["bs"] = min(8, kwargs["bs"])
        fb["accum"] = max(4, (kwargs["bs"] * kwargs["accum"]) // fb["bs"])
        fb["grad_ckpt"] = True
        print(
            f"  [OOM FALLBACK] Retrying with bs={fb['bs']}, accum={fb['accum']}, grad_ckpt=True",
            flush=True,
        )
        return _train_and_predict_once(**fb)
    raise AssertionError("Unreachable")


def venue_aucs(df: pd.DataFrame) -> dict[str, float]:
    yb = (df["label"] > 1).to_numpy(int)
    pb = df["pb"].to_numpy(float)
    out = {"all": float(roc_auc_score(yb, pb))}
    for v in ("cav", "kr", "lics", "lpnmr"):
        m = (df["venue"] == v).to_numpy()
        if m.any() and len(np.unique(yb[m])) > 1:
            out[v] = float(roc_auc_score(yb[m], pb[m]))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--enc", required=True, choices=sorted(KAGGLE_PRESETS))
    ap.add_argument("--data-dir", default="data/interim")
    ap.add_argument("--out-dir", default="outputs/research")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--test-seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--bs", type=int, default=None)
    ap.add_argument("--accum", type=int, default=None)
    ap.add_argument("--max-len", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--skip-test", action="store_true")
    a = ap.parse_args()

    import torch

    t0 = time.time()
    preset = dict(KAGGLE_PRESETS[a.enc])
    for k, arg_k in (("epochs", a.epochs), ("bs", a.bs), ("accum", a.accum), ("max_len", a.max_len), ("lr", a.lr)):
        if arg_k is not None:
            preset[k] = arg_k

    data_dir = Path(a.data_dir)
    if not data_dir.is_absolute():
        data_dir = ROOT / data_dir
    out_dir = Path(a.out_dir)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    fold_dir = out_dir / "folds"
    fold_dir.mkdir(parents=True, exist_ok=True)

    run_name = f"exp007_abs_{a.enc}"
    oof_csv_path = out_dir / f"{run_name}_oof.csv"
    test_npz_path = out_dir / f"test_pred_{run_name}.npz"
    summary_path = out_dir / f"{run_name}_summary.json"

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dev_name = torch.cuda.get_device_name(0) if dev == "cuda" else "cpu"
    cap = torch.cuda.get_device_capability(0) if dev == "cuda" else (0, 0)
    amp_dtype, use_amp, use_scaler = _select_amp(dev, preset["precision"])
    print(
        f"[{run_name}] device={dev_name} cc={cap[0]}.{cap[1]} amp_dtype={amp_dtype} "
        f"use_amp={use_amp} scaler={use_scaler} preset={preset}",
        flush=True,
    )

    folds_df = pd.read_csv(data_dir / "folds_15.csv")
    texts_df = pd.read_csv(data_dir / "exp007_texts.csv")
    text_col = preset["text_col"]
    texts_df[text_col] = texts_df[text_col].fillna("").astype(str)

    by_id = texts_df.set_index("id")
    tr_df = texts_df[texts_df["split"] == "train"].sort_values("id").reset_index(drop=True)
    te_df = texts_df[texts_df["split"] == "test"].sort_values("id").reset_index(drop=True)

    fold_dfs: list[pd.DataFrame] = []
    for seed in a.seeds:
        f_seed = folds_df[folds_df["seed"] == seed]
        for k in a.folds:
            val_ids = f_seed[f_seed["fold"] == k]["id"].to_numpy(int)
            tr_ids = f_seed[f_seed["fold"] != k]["id"].to_numpy(int)

            v_sub = by_id.loc[val_ids].reset_index()
            v_scored = v_sub[v_sub["venue"] != "iclp"].sort_values("id").reset_index(drop=True)
            f_sub = by_id.loc[tr_ids].reset_index().sort_values("id").reset_index(drop=True)

            fpath = fold_dir / f"{run_name}_s{seed}_f{k}.csv"
            if fpath.exists():
                df_cached = pd.read_csv(fpath)
                if len(df_cached) == len(v_scored) and set(df_cached["id"]) == set(v_scored["id"]):
                    print(f"  [SKIP] seed {seed} fold {k} loaded from {fpath.name} ({len(df_cached)} rows)", flush=True)
                    fold_dfs.append(df_cached)
                    continue

            tf = time.time()
            q = train_and_predict(
                model_name=preset["model_name"],
                train_texts=f_sub[text_col].tolist(),
                y=f_sub["label"].to_numpy(int),
                pred_texts=v_scored[text_col].tolist(),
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
                "seed": int(seed),
                "fold": int(k),
                "id": v_scored["id"].to_numpy(int),
                "label": v_scored["label"].to_numpy(int),
                "venue": v_scored["venue"].astype(str),
                "pb": q[:, 0].astype(np.float64),
                "eg": q.mean(axis=1).astype(np.float64),
                "q2": q[:, 0].astype(np.float64),
                "q3": q[:, 1].astype(np.float64),
                "q4": q[:, 2].astype(np.float64),
                "q5": q[:, 3].astype(np.float64),
            })
            df_f.to_csv(fpath, index=False)
            auc_f = roc_auc_score(df_f["label"] > 1, df_f["pb"])
            print(f"  [DONE] seed {seed} fold {k} in {time.time() - tf:.1f}s  AUC={auc_f:.4f} -> {fpath.name}", flush=True)
            fold_dfs.append(df_f)

    oof = pd.concat(fold_dfs, ignore_index=True).sort_values(["seed", "fold", "id"]).reset_index(drop=True)
    oof.to_csv(oof_csv_path, index=False)
    aucs = venue_aucs(oof)
    n_folds_done = oof[["seed", "fold"]].drop_duplicates().shape[0]
    print(f"[{run_name}] merged {n_folds_done} folds ({len(oof)} rows), AUCs={aucs} -> {oof_csv_path.name}", flush=True)

    if not a.skip_test:
        te_ids = te_df["id"].to_numpy(np.int64)
        te_texts = te_df[text_col].tolist()
        tr_texts = tr_df[text_col].tolist()
        y_all = tr_df["label"].to_numpy(int)

        seed_qs: list[np.ndarray] = []
        for ts in a.test_seeds:
            spath = fold_dir / f"test_{run_name}_s{ts}.npz"
            if spath.exists():
                z = np.load(spath)
                if len(z["id"]) == len(te_ids) and np.array_equal(z["id"], te_ids):
                    q_s = np.column_stack([z[f"q{c}"] for c in (2, 3, 4, 5)]).astype(np.float64)
                    print(f"  [SKIP] full-train test seed {ts} loaded from {spath.name}", flush=True)
                    seed_qs.append(q_s)
                    continue
            tt = time.time()
            q_s = train_and_predict(
                model_name=preset["model_name"],
                train_texts=tr_texts,
                y=y_all,
                pred_texts=te_texts,
                seed=ts,
                precision=preset["precision"],
                grad_ckpt=preset["grad_ckpt"],
                epochs=preset["epochs"],
                bs=preset["bs"],
                accum=preset["accum"],
                max_len=preset["max_len"],
                lr=preset["lr"],
            )
            np.savez(
                spath,
                id=te_ids,
                q2=q_s[:, 0].astype(np.float64),
                q3=q_s[:, 1].astype(np.float64),
                q4=q_s[:, 2].astype(np.float64),
                q5=q_s[:, 3].astype(np.float64),
            )
            print(f"  [TEST SEED {ts}] done in {time.time() - tt:.1f}s (mean pb={q_s[:, 0].mean():.3f}) -> {spath.name}", flush=True)
            seed_qs.append(q_s)

        q_seeds_arr = np.stack(seed_qs, axis=0)
        q_avg = q_seeds_arr.mean(axis=0)
        np.savez(
            test_npz_path,
            id=te_ids,
            pb=q_avg[:, 0].astype(np.float64),
            eg=q_avg.mean(axis=1).astype(np.float64),
            q2=q_avg[:, 0].astype(np.float64),
            q3=q_avg[:, 1].astype(np.float64),
            q4=q_avg[:, 2].astype(np.float64),
            q5=q_avg[:, 3].astype(np.float64),
            q_seeds=q_seeds_arr.astype(np.float64),
        )
        print(f"  [TEST BAGGED ({len(seed_qs)} seeds)] saved -> {test_npz_path.name} (mean pb={q_avg[:, 0].mean():.4f})", flush=True)

    summary = {
        "run_name": run_name,
        "preset": preset,
        "n_folds": int(n_folds_done),
        "n_oof_rows": int(len(oof)),
        "aucs": aucs,
        "test_seeds": [int(s) for s in a.test_seeds] if not a.skip_test else [],
        "elapsed_sec": round(time.time() - t0, 1),
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
