"""Kaggle T4 x2 Trainer for EXP-014 (identical to EXP-011 trainer; only the text file differs: exp014_texts.csv = EXP-011 joint_text + S2 fill-in for papers without OA abstract):
Stage 1: 5 Diverse `joint_text` Encoders (SPECTER2, SciNCL, BGE-large, E5-large, ModernBERT-large)
         with LLRD(0.92) + Multi-Sample Dropout Cosine Head + Hybrid Ordinal-RankNet Loss.
Stage 2: Fold-Isolated Soft Pseudo-Labeling (self-training on Train + Test(pseudo_s_f)) for top 3 diverse backbones.

CLI modes:
  --mode self_test
  --mode worker --preset joint_specter2 [--pseudo-dir ... --pl-weight 0.45]
  --mode assemble --preset joint_specter2
  --mode build_pseudo --presets joint_specter2 joint_scincl joint_bge_large joint_e5_large joint_modernbert_large
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

SEEDS = (0, 1, 2)
LOSS_WEIGHTS = (1.5, 1.0, 1.0, 1.0)
ROOT = Path(__file__).resolve().parents[1]

BASE_PRESETS = {
    "joint_specter2": dict(
        model_name="allenai/specter2_base",
        fallback_model=None,
        prefix="",
        max_len=448,
        epochs=4,
        bs=32,
        accum=1,
        grad_ckpt=False,
        lr=2.5e-5,
        head_lr=1e-3,
        llrd=0.92,
        scale=20.0,
        rank_w=0.25,
        attn_impl=None,
    ),
    "joint_scincl": dict(
        model_name="malteos/scincl",
        fallback_model=None,
        prefix="",
        max_len=448,
        epochs=4,
        bs=32,
        accum=1,
        grad_ckpt=False,
        lr=2.5e-5,
        head_lr=1e-3,
        llrd=0.92,
        scale=20.0,
        rank_w=0.25,
        attn_impl=None,
    ),
    "joint_bge_large": dict(
        model_name="BAAI/bge-large-en-v1.5",
        fallback_model=None,
        prefix="",
        max_len=448,
        epochs=4,
        bs=16,
        accum=2,
        grad_ckpt=True,
        lr=1.5e-5,
        head_lr=1e-3,
        llrd=0.92,
        scale=20.0,
        rank_w=0.25,
        attn_impl=None,
    ),
    "joint_e5_large": dict(
        model_name="intfloat/e5-large-v2",
        fallback_model=None,
        prefix="passage: ",
        max_len=448,
        epochs=4,
        bs=16,
        accum=2,
        grad_ckpt=True,
        lr=1.5e-5,
        head_lr=1e-3,
        llrd=0.92,
        scale=20.0,
        rank_w=0.25,
        attn_impl=None,
    ),
    "joint_modernbert_large": dict(
        model_name="answerdotai/ModernBERT-large",
        fallback_model="FacebookAI/roberta-large",
        fallback_bs=16,
        fallback_accum=2,
        fallback_lr=1.2e-5,
        prefix="",
        max_len=448,
        epochs=4,
        bs=8,
        accum=4,
        grad_ckpt=True,
        lr=1.8e-5,
        head_lr=1e-3,
        llrd=0.92,
        scale=20.0,
        rank_w=0.25,
        attn_impl="sdpa",
    ),
}

PRESETS = {
    **BASE_PRESETS,
    "joint_pl_specter2": {**BASE_PRESETS["joint_specter2"], "base_preset": "joint_specter2"},
    "joint_pl_bge_large": {**BASE_PRESETS["joint_bge_large"], "base_preset": "joint_bge_large"},
    "joint_pl_modernbert_large": {**BASE_PRESETS["joint_modernbert_large"], "base_preset": "joint_modernbert_large"},
}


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


def _select_amp(device: str):
    import torch

    if device == "cuda":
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


def _build_llrd_param_groups(enc, head, base_lr: float, head_lr: float, llrd: float, weight_decay: float = 0.01):
    n_layers = int(getattr(enc.config, "num_hidden_layers", 12))
    layer_re = re.compile(r"(?:encoder\.layer|layers)\.(\d+)\.")
    no_decay = ("bias", "LayerNorm.weight", "LayerNorm.bias", ".norm.weight", "norm.weight", "final_norm")
    groups: dict[tuple[float, float], list] = {}

    for name, p in enc.named_parameters():
        if not p.requires_grad:
            continue
        wd = 0.0 if any(nd in name for nd in no_decay) else weight_decay
        m = layer_re.search(name)
        if m:
            layer_idx = int(m.group(1))
            lr_i = base_lr * (llrd ** max(0, n_layers - layer_idx))
        elif "embeddings" in name or "embed" in name:
            lr_i = base_lr * (llrd ** (n_layers + 1))
        else:
            lr_i = base_lr
        groups.setdefault((lr_i, wd), []).append(p)

    param_groups = [{"params": ps, "lr": lr_v, "weight_decay": wd_v} for (lr_v, wd_v), ps in groups.items()]
    param_groups.append({"params": [p for p in head.parameters() if p.requires_grad], "lr": head_lr, "weight_decay": 0.0})
    return param_groups


def _compute_hybrid_loss(logits, q_target, sample_w, hard_y, lw, rank_w: float):
    import torch
    import torch.nn.functional as F

    loss_mat = F.binary_cross_entropy_with_logits(logits, q_target, reduction="none") * lw
    l_ord = (loss_mat.mean(dim=1) * sample_w).sum() / sample_w.sum().clamp(min=1e-6)
    hm = hard_y > 0
    if rank_w > 0.0 and int(hm.sum().item()) >= 2:
        eg_h = torch.sigmoid(logits[hm]).mean(dim=-1)
        yh = hard_y[hm]
        mask_p = (yh[:, None] - yh[None, :]) > 0
        if mask_p.any():
            l_rank = F.softplus(-6.0 * (eg_h[:, None] - eg_h[None, :]))[mask_p].mean()
        else:
            l_rank = logits.new_zeros(())
    else:
        l_rank = logits.new_zeros(())
    return l_ord + rank_w * l_rank


def _load_encoder_and_tok(cfg: dict, device: str):
    import torch
    from transformers import AutoModel, AutoTokenizer

    mname = cfg["model_name"]
    attn_impl = cfg.get("attn_impl")
    try:
        tok = AutoTokenizer.from_pretrained(mname)
    except Exception:
        tok = AutoTokenizer.from_pretrained(mname, use_fast=False)

    kwargs: dict = {}
    if attn_impl:
        kwargs["attn_implementation"] = attn_impl
    if "ModernBERT" in mname:
        try:
            enc = AutoModel.from_pretrained(mname, reference_compile=False, **kwargs)
        except TypeError:
            enc = AutoModel.from_pretrained(mname, **kwargs)
    else:
        enc = AutoModel.from_pretrained(mname, **kwargs)
    return tok, enc.float().to(device)


def _train_predict_once(
    cfg: dict,
    train_texts: list[str],
    q_targets_np: np.ndarray,
    sample_w_np: np.ndarray,
    hard_y_np: np.ndarray,
    pred_texts: list[str],
    seed: int,
    bs: int,
    accum: int,
    grad_ckpt: bool,
    lr: float,
) -> np.ndarray:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from transformers import get_cosine_schedule_with_warmup

    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp_dtype, use_amp, use_scaler = _select_amp(device)

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(False)

    tok, enc = _load_encoder_and_tok(cfg, device)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    max_len = int(cfg["max_len"])

    tr_ids = tok(train_texts, truncation=True, max_length=max_len, padding=False)["input_ids"]
    pr_ids = tok(pred_texts, truncation=True, max_length=max_len, padding=False)["input_ids"]
    tr_lens = np.array([len(x) for x in tr_ids], dtype=np.float32)

    if grad_ckpt:
        try:
            enc.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            enc.gradient_checkpointing_enable()

    head = nn.Linear(enc.config.hidden_size, 4).float().to(device)
    msd_drops = nn.ModuleList([nn.Dropout(0.1) for _ in range(5)])

    param_groups = _build_llrd_param_groups(
        enc, head, base_lr=float(lr), head_lr=float(cfg["head_lr"]), llrd=float(cfg["llrd"]), weight_decay=0.01
    )
    opt = torch.optim.AdamW(param_groups)

    epochs = int(cfg["epochs"])
    total_opt_steps = max(1, epochs * math.ceil(math.ceil(len(train_texts) / bs) / accum))
    sch = get_cosine_schedule_with_warmup(opt, max(1, int(0.10 * total_opt_steps)), total_opt_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    qt_t = torch.from_numpy(q_targets_np.astype(np.float32)).to(device)
    sw_t = torch.from_numpy(sample_w_np.astype(np.float32)).to(device)
    hy_t = torch.from_numpy(hard_y_np.astype(np.int64)).to(device)
    lw = torch.tensor(LOSS_WEIGHTS, dtype=torch.float32, device=device)
    scale = float(cfg["scale"])
    rank_w = float(cfg["rank_w"])

    rng = np.random.default_rng(seed)
    enc.train()
    head.train()
    msd_drops.train()
    opt.zero_grad(set_to_none=True)

    for _ in range(epochs):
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
            logits = torch.stack([head(scale * F.normalize(d(pooled), dim=-1)) for d in msd_drops], dim=0).mean(dim=0)
            loss = _compute_hybrid_loss(logits, qt_t[bi_t], sw_t[bi_t], hy_t[bi_t], lw, rank_w=rank_w) / accum

            if use_scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            if (step_b + 1) % accum == 0 or (step_b + 1) == n_batches:
                if use_scaler:
                    scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(list(enc.parameters()) + list(head.parameters()), max_norm=1.0)
                if use_scaler:
                    old_scale = scaler.get_scale()
                    scaler.step(opt)
                    scaler.update()
                    if scaler.get_scale() == old_scale:
                        sch.step()
                else:
                    opt.step()
                    sch.step()
                opt.zero_grad(set_to_none=True)

    enc.eval()
    head.eval()
    pr_order = np.argsort([len(x) for x in pr_ids], kind="mergesort")
    preds_sorted = []
    eval_bs = 64
    with torch.inference_mode():
        for s in range(0, len(pr_order), eval_bs):
            chunk_idx = pr_order[s : s + eval_bs]
            inp = _collate_batch([pr_ids[int(i)] for i in chunk_idx], pad_id, device)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                out_enc = enc(**inp)
                pooled = mean_pool(out_enc.last_hidden_state, inp["attention_mask"]).float()
            emb = F.normalize(pooled, dim=-1)
            q = torch.sigmoid(head(scale * emb)).float().cpu().numpy()
            preds_sorted.append(q)

    q_sorted = np.vstack(preds_sorted)
    q_all = np.empty_like(q_sorted)
    q_all[pr_order] = q_sorted
    assert np.isfinite(q_all).all(), f"Non-finite predictions detected for {cfg['model_name']}!"
    del opt, sch, scaler, enc, head, msd_drops, tok, qt_t, sw_t, hy_t, lw
    free_gpu()
    return q_all


def train_and_predict(cfg: dict, **kwargs) -> tuple[np.ndarray, int, str]:
    import torch

    cur_cfg = dict(cfg)
    cur_bs = int(cur_cfg["bs"])
    cur_accum = int(cur_cfg["accum"])
    cur_ckpt = bool(cur_cfg["grad_ckpt"])
    cur_lr = float(cur_cfg["lr"])

    for attempt in range(3):
        err_kind = None
        err_msg = ""
        try:
            q_out = _train_predict_once(
                cur_cfg,
                bs=cur_bs,
                accum=cur_accum,
                grad_ckpt=cur_ckpt,
                lr=cur_lr,
                **kwargs,
            )
            return q_out, cur_bs, cur_cfg["model_name"]
        except torch.cuda.OutOfMemoryError as exc:
            err_kind = "oom"
            err_msg = str(exc)
        except Exception as exc:
            if cur_cfg.get("fallback_model") and attempt == 0:
                err_kind = "fallback_model"
                err_msg = str(exc)
            else:
                raise

        free_gpu()
        if err_kind == "oom":
            if cur_ckpt and cur_bs <= 4:
                raise RuntimeError(f"CUDA OOM even at bs={cur_bs}, grad_ckpt=True: {err_msg}")
            new_bs = max(4, cur_bs // 2)
            cur_accum = max(1, (cur_bs * cur_accum) // new_bs)
            cur_bs = new_bs
            cur_ckpt = True
            print(f"  [OOM FALLBACK] Retrying with bs={cur_bs}, accum={cur_accum}, grad_ckpt=True", flush=True)
        elif err_kind == "fallback_model":
            print(f"  [MODEL FALLBACK] {cur_cfg['model_name']} failed ({err_msg[:180]}) -> {cur_cfg['fallback_model']}", flush=True)
            cur_cfg["model_name"] = cur_cfg["fallback_model"]
            cur_cfg["fallback_model"] = None
            cur_cfg["attn_impl"] = None
            cur_bs = int(cur_cfg.get("fallback_bs", 16))
            cur_accum = int(cur_cfg.get("fallback_accum", 2))
            cur_lr = float(cur_cfg.get("fallback_lr", 1.2e-5))
            cur_ckpt = True

    raise AssertionError("Unreachable retry loop exit")


def _atomic_try_claim(lock_path: Path) -> bool:
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        try:
            os.write(fd, f"pid={os.getpid()} ts={time.time():.0f}\n".encode("utf-8"))
        finally:
            os.close(fd)
        return True
    except FileExistsError:
        return False


def _fmt_texts(df_sub: pd.DataFrame, prefix: str) -> list[str]:
    col = df_sub["joint_text"].astype(str).tolist()
    return [f"{prefix}{t}" if prefix else t for t in col]


def run_worker(args) -> int:
    cfg = dict(PRESETS[args.preset])
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    folds_dir = out_dir / "folds"
    locks_dir = out_dir / "locks"
    folds_dir.mkdir(parents=True, exist_ok=True)
    locks_dir.mkdir(parents=True, exist_ok=True)

    df_txt = pd.read_csv(data_dir / "exp014_texts.csv")
    df_folds = pd.read_csv(data_dir / "folds_15.csv")
    tr_df = df_txt[df_txt["split"] == "train"].copy().set_index("id")
    te_df = df_txt[df_txt["split"] == "test"].sort_values("orig_pos").reset_index(drop=True)
    all_tr_ids = sorted(tr_df.index.astype(int).tolist())

    pseudo_dir = Path(args.pseudo_dir) if args.pseudo_dir else None
    te_texts = _fmt_texts(te_df, cfg["prefix"])

    # Honor marker if ModernBERT failed during self_test
    mb_fb = out_dir / "modernbert_fallback.txt"
    if "ModernBERT" in cfg["model_name"] and mb_fb.exists() and cfg.get("fallback_model"):
        cfg["model_name"] = cfg["fallback_model"]
        cfg["fallback_model"] = None
        cfg["attn_impl"] = None
        cfg["bs"] = int(cfg.get("fallback_bs", 16))
        cfg["accum"] = int(cfg.get("fallback_accum", 2))
        cfg["lr"] = float(cfg.get("fallback_lr", 1.2e-5))

    jobs = []
    for s in args.seeds:
        for k in range(5):
            jobs.append({"kind": "fold", "seed": int(s), "fold": int(k), "tag": f"s{s}_f{k}"})
    for ts in args.test_seeds:
        jobs.append({"kind": "test", "seed": int(ts), "fold": -1, "tag": f"test_s{ts}"})

    gpu_tag = os.environ.get("CUDA_VISIBLE_DEVICES", "0")
    for job in jobs:
        if args.deadline_epoch > 0 and time.time() >= args.deadline_epoch:
            print(f"[GPU{gpu_tag}] Reached deadline before {args.preset} {job['tag']}; stopping.", flush=True)
            break

        tag = job["tag"]
        seed = job["seed"]
        if job["kind"] == "fold":
            out_file = folds_dir / f"{args.preset}_{tag}.csv"
            ft_file = folds_dir / f"{args.preset}_foldtest_{tag}.npy"
            done_cond = out_file.exists() and (pseudo_dir is not None or ft_file.exists())
        else:
            out_file = folds_dir / f"{args.preset}_{tag}.npy"
            ft_file = None
            done_cond = out_file.exists()

        if done_cond:
            continue
        lock_file = locks_dir / f"{args.preset}_{tag}.lock"
        if not _atomic_try_claim(lock_file):
            continue

        tf = time.time()
        try:
            if job["kind"] == "fold":
                k = job["fold"]
                va_ids_all = set(df_folds.loc[(df_folds["seed"] == seed) & (df_folds["fold"] == k), "id"].to_numpy(int))
                tr_ids = [pid for pid in all_tr_ids if pid not in va_ids_all]
                f_sub = tr_df.loc[tr_ids]
                v_sub = tr_df.loc[sorted(va_ids_all)]
                v_scored = v_sub[v_sub["venue"] != "iclp"].copy()

                train_texts = _fmt_texts(f_sub, cfg["prefix"])
                y_tr = f_sub["label"].to_numpy(int)
                q_targets = np.column_stack([(y_tr >= thr).astype(np.float32) for thr in (2, 3, 4, 5)])
                sample_w = np.ones(len(y_tr), dtype=np.float32)
                hard_y = y_tr.astype(np.int64)

                if pseudo_dir is not None:
                    pl_arr = np.load(pseudo_dir / f"pseudo_{tag}.npy").astype(np.float32)
                    assert pl_arr.shape == (len(te_df), 4) and np.isfinite(pl_arr).all()
                    train_texts = train_texts + te_texts
                    q_targets = np.vstack([q_targets, pl_arr])
                    sample_w = np.concatenate([sample_w, np.full(len(te_df), float(args.pl_weight), dtype=np.float32)])
                    hard_y = np.concatenate([hard_y, np.full(len(te_df), -1, dtype=np.int64)])
                    pred_texts = _fmt_texts(v_scored, cfg["prefix"])
                else:
                    pred_texts = _fmt_texts(v_scored, cfg["prefix"]) + te_texts

                q_pred, used_bs, used_model = train_and_predict(
                    cfg,
                    train_texts=train_texts,
                    q_targets_np=q_targets,
                    sample_w_np=sample_w,
                    hard_y_np=hard_y,
                    pred_texts=pred_texts,
                    seed=seed,
                )
                n_val = len(v_scored)
                q_val = q_pred[:n_val]
                if pseudo_dir is None:
                    q_ft = q_pred[n_val:].astype(np.float32)
                    assert q_ft.shape == (len(te_df), 4)
                    tmp_ft = ft_file.with_suffix(".tmp.npy")
                    np.save(tmp_ft, q_ft)
                    os.replace(tmp_ft, ft_file)

                fold_auc = float(roc_auc_score((v_scored["label"].to_numpy(int) > 1).astype(int), q_val[:, 0]))
                out_df = pd.DataFrame({
                    "seed": seed,
                    "fold": k,
                    "id": v_scored.index.to_numpy(int),
                    "label": v_scored["label"].to_numpy(int),
                    "venue": v_scored["venue"].to_numpy(),
                    "pb": q_val[:, 0],
                    "eg": q_val.mean(axis=1),
                    "q2": q_val[:, 0],
                    "q3": q_val[:, 1],
                    "q4": q_val[:, 2],
                    "q5": q_val[:, 3],
                })
                tmp_csv = out_file.with_suffix(".tmp.csv")
                out_df.to_csv(tmp_csv, index=False)
                os.replace(tmp_csv, out_file)
                print(
                    f"[GPU{gpu_tag}] [DONE] {args.preset} ({used_model.split('/')[-1]}) {tag} in {time.time() - tf:.1f}s "
                    f"(bs={used_bs}) AUC={fold_auc:.4f}",
                    flush=True,
                )
            else:
                f_sub = tr_df.loc[all_tr_ids]
                train_texts = _fmt_texts(f_sub, cfg["prefix"])
                y_tr = f_sub["label"].to_numpy(int)
                q_targets = np.column_stack([(y_tr >= thr).astype(np.float32) for thr in (2, 3, 4, 5)])
                sample_w = np.ones(len(y_tr), dtype=np.float32)
                hard_y = y_tr.astype(np.int64)

                if pseudo_dir is not None:
                    pl_arr = np.load(pseudo_dir / "pseudo_full.npy").astype(np.float32)
                    assert pl_arr.shape == (len(te_df), 4) and np.isfinite(pl_arr).all()
                    train_texts = train_texts + te_texts
                    q_targets = np.vstack([q_targets, pl_arr])
                    sample_w = np.concatenate([sample_w, np.full(len(te_df), float(args.pl_weight), dtype=np.float32)])
                    hard_y = np.concatenate([hard_y, np.full(len(te_df), -1, dtype=np.int64)])

                q_te, used_bs, used_model = train_and_predict(
                    cfg,
                    train_texts=train_texts,
                    q_targets_np=q_targets,
                    sample_w_np=sample_w,
                    hard_y_np=hard_y,
                    pred_texts=te_texts,
                    seed=seed,
                )
                tmp_npy = out_file.with_suffix(".tmp.npy")
                np.save(tmp_npy, q_te.astype(np.float32))
                os.replace(tmp_npy, out_file)
                print(
                    f"[GPU{gpu_tag}] [DONE] {args.preset} ({used_model.split('/')[-1]}) {tag} in {time.time() - tf:.1f}s "
                    f"(bs={used_bs}) mean_pb={q_te[:, 0].mean():.3f}",
                    flush=True,
                )
        finally:
            lock_file.unlink(missing_ok=True)
            free_gpu()
    return 0


def _score_arrays_vec(ids: np.ndarray, prio: np.ndarray, y: np.ndarray) -> float:
    chosen = np.where(prio > 0.0)[0]
    if len(chosen) == 0:
        return 0.0
    order_idx = sorted(chosen.tolist(), key=lambda i: (-float(prio[i]), str(int(ids[i]))))
    ranks = np.arange(1, len(order_idx) + 1, dtype=np.float64)
    w = 1.0 / np.log2(ranks + 1.0)
    q = float(np.dot(w, (y[order_idx] - 1.0) / 4.0) / w.sum())
    pos = int((y > 1).sum())
    r = float((y[order_idx] > 1).sum() / pos) if pos > 0 else 0.0
    return 0.0 if (q == 0.0 or r == 0.0) else float(2.0 * q * r / (q + r))


def assemble_preset(preset: str, data_dir: Path, out_dir: Path) -> dict | None:
    folds_dir = out_dir / "folds"
    df_txt = pd.read_csv(data_dir / "exp014_texts.csv")
    ha_map = dict(zip(df_txt["id"].to_numpy(int), df_txt["has_abs"].to_numpy(int)))
    te_df = df_txt[df_txt["split"] == "test"].sort_values("orig_pos").reset_index(drop=True)
    te_ids = te_df["id"].to_numpy(np.int64)

    fold_dfs = []
    for s in SEEDS:
        for k in range(5):
            fp = folds_dir / f"{preset}_s{s}_f{k}.csv"
            if not fp.exists():
                print(f"[INCOMPLETE] {preset}: missing {fp.name}", flush=True)
                return None
            fold_dfs.append(pd.read_csv(fp))
    oof_df = pd.concat(fold_dfs, ignore_index=True).sort_values(["seed", "fold", "id"]).reset_index(drop=True)
    assert len(oof_df) == 6114, f"{preset} OOF rows {len(oof_df)} != 6114"
    oof_path = out_dir / f"{preset}_oof.csv"
    oof_df.to_csv(oof_path, index=False)

    test_parts = []
    for ts in SEEDS:
        tp = folds_dir / f"{preset}_test_s{ts}.npy"
        if tp.exists():
            test_parts.append(np.load(tp).astype(np.float64))
    if test_parts:
        q_te = np.mean(test_parts, axis=0)
        assert q_te.shape == (596, 4) and np.isfinite(q_te).all()
        np.savez(
            out_dir / f"test_pred_{preset}.npz",
            id=te_ids,
            pb=q_te[:, 0],
            eg=q_te.mean(axis=1),
            q2=q_te[:, 0],
            q3=q_te[:, 1],
            q4=q_te[:, 2],
            q5=q_te[:, 3],
        )

    yb = (oof_df["label"].to_numpy(int) > 1).astype(int)
    pb = oof_df["pb"].to_numpy(float)
    eg = oof_df["eg"].to_numpy(float)
    ha = np.array([ha_map[int(i)] for i in oof_df["id"]], dtype=int) == 1
    aucs = {
        "all": float(roc_auc_score(yb, pb)),
        "has_abs_1": float(roc_auc_score(yb[ha], pb[ha])),
        "has_abs_0": float(roc_auc_score(yb[~ha], pb[~ha])),
    }
    for v in ("cav", "kr", "lics", "lpnmr"):
        mv = (oof_df["venue"] == v).to_numpy()
        aucs[v] = float(roc_auc_score(yb[mv], pb[mv]))

    # Exact FixedT55 15-fold CV
    sc_list = []
    for s in SEEDS:
        for k in range(5):
            m = (oof_df["seed"] == s).to_numpy() & (oof_df["fold"] == k).to_numpy()
            sel = pb[m] >= 0.55
            prio = np.zeros(int(m.sum()), dtype=np.float64)
            if sel.any():
                vals = eg[m][sel]
                lo, hi = float(vals.min()), float(vals.max())
                prio[sel] = 1.0 + 9.0 * (vals - lo) / max(hi - lo, 1e-12)
            sc_list.append(_score_arrays_vec(oof_df.loc[m, "id"].to_numpy(int), prio, oof_df.loc[m, "label"].to_numpy(int)))
    cv_t55 = float(np.mean(sc_list))

    summ = {"preset": preset, "aucs": {k: round(v, 4) for k, v in aucs.items()}, "fixed_t55": round(cv_t55, 5), "n_test_seeds": len(test_parts)}
    (out_dir / f"{preset}_summary.json").write_text(json.dumps(summ, indent=2), encoding="utf-8")
    print(f"[ASSEMBLE] {preset:26s} | AUC={aucs['all']:.4f} (abs1={aucs['has_abs_1']:.4f}, lics={aucs['lics']:.4f}, cav={aucs['cav']:.4f}) | T55={cv_t55:.5f}", flush=True)
    return summ


def build_pseudo(presets: list[str], out_dir: Path, pseudo_dir: Path, min_auc: float = 0.795) -> int:
    folds_dir = out_dir / "folds"
    pseudo_dir.mkdir(parents=True, exist_ok=True)
    kept = []
    for p in presets:
        sp = out_dir / f"{p}_summary.json"
        if not sp.exists():
            print(f"[PSEUDO SKIP] {p}: missing summary JSON", flush=True)
            continue
        sm = json.loads(sp.read_text(encoding="utf-8"))
        auc = float(sm["aucs"]["all"])
        has_all_ft = all((folds_dir / f"{p}_foldtest_s{s}_f{k}.npy").exists() for s in SEEDS for k in range(5))
        has_all_ts = all((folds_dir / f"{p}_test_s{ts}.npy").exists() for ts in SEEDS)
        if auc >= min_auc and has_all_ft and has_all_ts:
            kept.append((p, auc))
        else:
            print(f"[PSEUDO DROP] {p}: auc={auc:.4f} (min={min_auc:.3f}), ft={has_all_ft}, ts={has_all_ts}", flush=True)

    assert kept, f"No Stage 1 presets met min_auc={min_auc}!"
    print(f"[BUILD PSEUDO] Averaging {len(kept)} Stage 1 presets: {kept}", flush=True)
    for s in SEEDS:
        for k in range(5):
            arrs = [np.load(folds_dir / f"{p}_foldtest_s{s}_f{k}.npy").astype(np.float64) for p, _ in kept]
            pl = np.mean(arrs, axis=0).astype(np.float32)
            assert pl.shape == (596, 4) and np.isfinite(pl).all()
            np.save(pseudo_dir / f"pseudo_s{s}_f{k}.npy", pl)

    full_arrs = [np.load(folds_dir / f"{p}_test_s{ts}.npy").astype(np.float64) for p, _ in kept for ts in SEEDS]
    pl_full = np.mean(full_arrs, axis=0).astype(np.float32)
    assert pl_full.shape == (596, 4) and np.isfinite(pl_full).all()
    np.save(pseudo_dir / "pseudo_full.npy", pl_full)
    (pseudo_dir / "pseudo_sources.json").write_text(
        json.dumps({"kept": kept, "mean_full_pb": round(float(pl_full[:, 0].mean()), 4)}, indent=2),
        encoding="utf-8",
    )
    print(f"[BUILD PSEUDO DONE] Saved 15 fold-isolated pseudo arrays + pseudo_full.npy (mean_pb={pl_full[:, 0].mean():.4f})", flush=True)
    return 0


def self_test(data_dir: Path, out_dir: Path) -> int:
    import tempfile
    import torch

    sys.path.insert(0, str(ROOT / "tools"))
    import score as score_mod

    assert score_mod.selftest() == 0
    df_txt = pd.read_csv(data_dir / "exp014_texts.csv")
    df_folds = pd.read_csv(data_dir / "folds_15.csv")
    assert len(df_txt) == 3090 and len(df_folds) == 7482
    te_pos = df_txt.loc[df_txt["split"] == "test", "orig_pos"].to_numpy(int)
    assert np.array_equal(np.sort(te_pos), np.arange(596))

    with tempfile.TemporaryDirectory() as td:
        lp = Path(td) / "t.lock"
        assert _atomic_try_claim(lp) and not _atomic_try_claim(lp)
        lp.unlink()

    # Loss finiteness smoke check with mixed hard + soft targets
    lg = torch.randn(6, 4, requires_grad=True)
    qt = torch.rand(6, 4)
    sw = torch.tensor([1.0, 1.0, 1.0, 1.0, 0.45, 0.45])
    hy = torch.tensor([1, 2, 4, 5, -1, -1])
    lw = torch.tensor(LOSS_WEIGHTS)
    l = _compute_hybrid_loss(lg, qt, sw, hy, lw, rank_w=0.25)
    l.backward()
    assert torch.isfinite(l).item()

    # Smoke test ModernBERT-large forward+backward on T4 GPU so fallback marker is set upfront if incompatible
    out_dir.mkdir(parents=True, exist_ok=True)
    mb_fb = out_dir / "modernbert_fallback.txt"
    if torch.cuda.is_available():
        try:
            smoke_cfg = {**BASE_PRESETS["joint_modernbert_large"], "epochs": 1}
            q_sm = _train_predict_once(
                smoke_cfg,
                train_texts=["Test Logic Paper Title. Abstract about SAT solving."] * 4,
                q_targets_np=np.array([[1, 1, 0, 0], [0, 0, 0, 0], [1, 1, 1, 0], [0, 0, 0, 0]], dtype=np.float32),
                sample_w_np=np.ones(4, dtype=np.float32),
                hard_y_np=np.array([3, 1, 4, 1], dtype=np.int64),
                pred_texts=["Query paper about verification."] * 2,
                seed=0,
                bs=4,
                accum=1,
                grad_ckpt=True,
                lr=1e-5,
            )
            assert np.isfinite(q_sm).all()
            print("ModernBERT-large 2-step GPU smoke test PASSED!", flush=True)
        except Exception as exc:
            print(f"[SMOKE WARN] ModernBERT-large failed on T4 ({exc}); setting fallback to roberta-large", flush=True)
            mb_fb.write_text(str(exc), encoding="utf-8")

    print("SELF-TEST PASS", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["self_test", "worker", "assemble", "build_pseudo"])
    ap.add_argument("--preset", choices=sorted(PRESETS), default="joint_specter2")
    ap.add_argument("--presets", nargs="+", default=list(BASE_PRESETS))
    ap.add_argument("--data-dir", default="data/interim")
    ap.add_argument("--out-dir", default="/kaggle/working/exp014_outputs")
    ap.add_argument("--pseudo-dir", default="")
    ap.add_argument("--pl-weight", type=float, default=0.45)
    ap.add_argument("--min-auc", type=float, default=0.795)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--test-seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--deadline-epoch", type=float, default=0.0)
    a = ap.parse_args()

    if a.mode == "self_test":
        return self_test(Path(a.data_dir), Path(a.out_dir))
    if a.mode == "worker":
        return run_worker(a)
    if a.mode == "assemble":
        assemble_preset(a.preset, Path(a.data_dir), Path(a.out_dir))
        return 0
    if a.mode == "build_pseudo":
        return build_pseudo(a.presets, Path(a.out_dir), Path(a.out_dir) / "pseudo", min_auc=a.min_auc)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
