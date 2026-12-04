"""Kaggle T4 x2 Pipeline for EXP-013:
  94.0%-Coverage S2-Enriched Texts (`sem_text_s2`, `joint_text_s2`) + Importance Weighting (`iclp=0.35`, `kr>=2024=0.50`)

Stage 0: S2 Embeddings (`qwen3_4b_s2`, `bge_m3_s2`, `specter2_s2`)
Stage 1: Bidirectional Encoders (`s2iw_specter2`, `s2iw_scincl`, `s2iw_bge_large`) with LLRD + MSD Cosine + Ordinal+RankNet + IW
Stage 1b: Supervised Decoder (`s2iw_qwen25_3b_lora` FP16 LoRA) with Seed-0 Gate Check (`min_auc=0.790`)
Stage 2: Fold-Isolated Soft Pseudo-Labeling (`s2iw_pl_specter2`, `s2iw_pl_bge_large`, `pl_weight=0.45`)

Clean Output Hygiene: locks, fold CSVs/NPYs, and pseudo arrays go in `--tmp-dir`; only final assembled artifacts go in `--out-dir`.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import shutil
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

EMB_PRESETS = {
    "qwen3_4b_s2": dict(
        model_name="Qwen/Qwen3-Embedding-4B",
        pooling="last",
        max_len=512,
        bs=8,
        prefix="Instruct: Represent this computer science research paper for relevance classification and ranking.\nQuery: ",
        out_file="emb_exp013_qwen3_4b_s2.npz",
    ),
    "bge_m3_s2": dict(
        model_name="BAAI/bge-m3",
        pooling="cls",
        max_len=512,
        bs=32,
        prefix="",
        out_file="emb_exp013_bge_m3_s2.npz",
    ),
    "specter2_s2": dict(
        model_name="allenai/specter2_base",
        pooling="cls",
        max_len=512,
        bs=64,
        prefix="",
        out_file="emb_exp013_specter2_s2.npz",
    ),
}

BASE_ENC_PRESETS = {
    "s2iw_specter2": dict(
        kind="encoder",
        model_name="allenai/specter2_base",
        prefix="",
        max_len=512,
        epochs=4,
        bs=32,
        accum=1,
        grad_ckpt=False,
        lr=2.5e-5,
        head_lr=1e-3,
        llrd=0.92,
        scale=20.0,
        rank_w=0.25,
    ),
    "s2iw_scincl": dict(
        kind="encoder",
        model_name="malteos/scincl",
        prefix="",
        max_len=512,
        epochs=4,
        bs=32,
        accum=1,
        grad_ckpt=False,
        lr=2.5e-5,
        head_lr=1e-3,
        llrd=0.92,
        scale=20.0,
        rank_w=0.25,
    ),
    "s2iw_bge_large": dict(
        kind="encoder",
        model_name="BAAI/bge-large-en-v1.5",
        prefix="",
        max_len=512,
        epochs=4,
        bs=16,
        accum=2,
        grad_ckpt=True,
        lr=1.5e-5,
        head_lr=1e-3,
        llrd=0.92,
        scale=20.0,
        rank_w=0.25,
    ),
    "s2iw_qwen25_3b_lora": dict(
        kind="llm_lora",
        model_name="Qwen/Qwen2.5-3B-Instruct",
        prefix="",
        max_len=512,
        epochs=3,
        bs=4,
        accum=8,
        grad_ckpt=True,
        lr=1.5e-4,
        head_lr=1e-3,
        scale=20.0,
        rank_w=0.25,
        lora_r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"),
    ),
}

PRESETS = {
    **BASE_ENC_PRESETS,
    "s2iw_pl_specter2": {**BASE_ENC_PRESETS["s2iw_specter2"], "base_preset": "s2iw_specter2"},
    "s2iw_pl_bge_large": {**BASE_ENC_PRESETS["s2iw_bge_large"], "base_preset": "s2iw_bge_large"},
}


def free_gpu() -> None:
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _select_amp(device: str):
    import torch

    if device == "cuda":
        major, _ = torch.cuda.get_device_capability(0)
        amp_dtype = torch.bfloat16 if (major >= 8 and torch.cuda.is_bf16_supported()) else torch.float16
        return amp_dtype, True, (amp_dtype == torch.float16)
    return torch.float32, False, False


def _importance_weights(df_sub: pd.DataFrame) -> np.ndarray:
    """Verified Test-alignment importance weights: iclp=0.35, kr>=2024=0.50, else 1.0."""
    w = np.ones(len(df_sub), dtype=np.float32)
    v = df_sub["venue"].astype(str).to_numpy()
    y = df_sub["year"].to_numpy(int)
    w[v == "iclp"] = 0.35
    w[(v == "kr") & (y >= 2024)] = 0.50
    return w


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


def _pool_hidden(last_h, attn_mask, pooling: str):
    import torch

    if pooling == "last":
        seq_idx = attn_mask.sum(dim=1) - 1
        return last_h[torch.arange(last_h.size(0), device=last_h.device), seq_idx].float()
    if pooling == "cls":
        return last_h[:, 0].float()
    mask = attn_mask.unsqueeze(-1).type_as(last_h)
    return ((last_h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)).float()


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


# ---------------------------------------------------------------------------
# Stage 0: S2 Embeddings
# ---------------------------------------------------------------------------
def extract_emb(emb_key: str, data_dir: Path, out_dir: Path) -> int:
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoTokenizer

    cfg = EMB_PRESETS[emb_key]
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / cfg["out_file"]
    if out_path.is_file():
        print(f"[EMB SKIP] {out_path.name} already exists.", flush=True)
        return 0

    df_txt = pd.read_csv(data_dir / "exp012_texts_s2.csv")
    assert len(df_txt) == 3090
    ids_all = df_txt["id"].to_numpy(np.int64)
    texts = [f"{cfg['prefix']}{t}" for t in df_txt["sem_text_s2"].astype(str)]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(cfg["model_name"], trust_remote_code=False)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token or tok.unk_token
    tok.padding_side = "right"

    load_kw = {"torch_dtype": dtype, "trust_remote_code": False}
    try:
        model = AutoModel.from_pretrained(cfg["model_name"], attn_implementation="sdpa", **load_kw).to(device)
    except Exception:
        model = AutoModel.from_pretrained(cfg["model_name"], **load_kw).to(device)
    model.eval()

    enc_ids = tok(texts, truncation=True, max_length=int(cfg["max_len"]), padding=False)["input_ids"]
    order = np.argsort([len(x) for x in enc_ids], kind="mergesort")
    embs_sorted = []
    idx = 0
    bs = int(cfg["bs"])
    pad_id = int(tok.pad_token_id)

    while idx < len(order):
        cur_bs = min(bs, len(order) - idx)
        chunk = order[idx : idx + cur_bs]
        inp = _collate_batch([enc_ids[int(i)] for i in chunk], pad_id, device)
        try:
            with torch.inference_mode():
                out = model(**inp)
                pooled = _pool_hidden(out.last_hidden_state, inp["attention_mask"], cfg["pooling"])
                normed = F.normalize(pooled, dim=-1).half().cpu().numpy()
            embs_sorted.append(normed)
            idx += cur_bs
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower() and cur_bs > 1:
                del inp
                free_gpu()
                bs = max(1, cur_bs // 2)
                print(f"  [EMB OOM] {emb_key}: bs -> {bs}", flush=True)
                continue
            raise

    E_sorted = np.vstack(embs_sorted)
    E_all = np.empty_like(E_sorted)
    E_all[order] = E_sorted
    assert np.isfinite(E_all).all() and E_all.shape[0] == 3090

    tmp_npz = out_path.with_suffix(".tmp.npz")
    np.savez(tmp_npz, id=ids_all, emb=E_all, model_name=np.array([cfg["model_name"]]))
    os.replace(tmp_npz, out_path)
    del model, tok
    free_gpu()
    print(f"[EMB DONE] {out_path.name} shape={E_all.shape} in {time.time() - t0:.1f}s", flush=True)
    return 0


# ---------------------------------------------------------------------------
# Stage 1/1b/2: Encoders + Supervised Qwen2.5-3B LoRA
# ---------------------------------------------------------------------------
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
            lr_i = base_lr * (llrd ** max(0, n_layers - int(m.group(1))))
        elif "embeddings" in name or "embed" in name:
            lr_i = base_lr * (llrd ** (n_layers + 1))
        else:
            lr_i = base_lr
        groups.setdefault((lr_i, wd), []).append(p)
    pgs = [{"params": ps, "lr": lr_v, "weight_decay": wd_v} for (lr_v, wd_v), ps in groups.items()]
    pgs.append({"params": [p for p in head.parameters() if p.requires_grad], "lr": head_lr, "weight_decay": 0.0})
    return pgs


def _train_predict_encoder(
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
    from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp_dtype, use_amp, use_scaler = _select_amp(device)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    tok = AutoTokenizer.from_pretrained(cfg["model_name"])
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    enc = AutoModel.from_pretrained(cfg["model_name"]).float().to(device)
    if grad_ckpt:
        try:
            enc.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            enc.gradient_checkpointing_enable()

    tr_ids = tok(train_texts, truncation=True, max_length=int(cfg["max_len"]), padding=False)["input_ids"]
    pr_ids = tok(pred_texts, truncation=True, max_length=int(cfg["max_len"]), padding=False)["input_ids"]
    tr_lens = np.array([len(x) for x in tr_ids], dtype=np.float32)

    head = nn.Linear(enc.config.hidden_size, 4).float().to(device)
    msd_drops = nn.ModuleList([nn.Dropout(0.1) for _ in range(5)])
    opt = torch.optim.AdamW(
        _build_llrd_param_groups(enc, head, base_lr=lr, head_lr=float(cfg["head_lr"]), llrd=float(cfg["llrd"]))
    )
    epochs = int(cfg["epochs"])
    total_steps = max(1, epochs * math.ceil(math.ceil(len(train_texts) / bs) / accum))
    sch = get_cosine_schedule_with_warmup(opt, max(1, int(0.10 * total_steps)), total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    qt_t = torch.from_numpy(q_targets_np.astype(np.float32)).to(device)
    sw_t = torch.from_numpy(sample_w_np.astype(np.float32)).to(device)
    hy_t = torch.from_numpy(hard_y_np.astype(np.int64)).to(device)
    lw = torch.tensor(LOSS_WEIGHTS, dtype=torch.float32, device=device)
    scale, rank_w = float(cfg["scale"]), float(cfg["rank_w"])

    rng = np.random.default_rng(seed)
    enc.train(); head.train(); msd_drops.train(); opt.zero_grad(set_to_none=True)

    for _ in range(epochs):
        noisy_lens = tr_lens + rng.uniform(-24.0, 24.0, size=len(tr_lens))
        sorted_idx = np.argsort(noisy_lens, kind="mergesort")
        batches = [sorted_idx[i : i + bs] for i in range(0, len(sorted_idx), bs)]
        order = rng.permutation(len(batches))
        for step_b, slot in enumerate(order):
            bi = batches[slot]
            inp = _collate_batch([tr_ids[int(i)] for i in bi], pad_id, device)
            bi_t = torch.as_tensor(bi, dtype=torch.long, device=device)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                pooled = _pool_hidden(enc(**inp).last_hidden_state, inp["attention_mask"], "mean")
            logits = torch.stack([head(scale * F.normalize(d(pooled), dim=-1)) for d in msd_drops], dim=0).mean(dim=0)
            loss = _compute_hybrid_loss(logits, qt_t[bi_t], sw_t[bi_t], hy_t[bi_t], lw, rank_w=rank_w) / accum
            scaler.scale(loss).backward() if use_scaler else loss.backward()
            if (step_b + 1) % accum == 0 or (step_b + 1) == len(batches):
                if use_scaler:
                    scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(list(enc.parameters()) + list(head.parameters()), 1.0)
                if use_scaler:
                    old_s = scaler.get_scale()
                    scaler.step(opt); scaler.update()
                    if scaler.get_scale() == old_s:
                        sch.step()
                else:
                    opt.step(); sch.step()
                opt.zero_grad(set_to_none=True)

    enc.eval(); head.eval()
    pr_order = np.argsort([len(x) for x in pr_ids], kind="mergesort")
    preds_sorted = []
    with torch.inference_mode():
        for s in range(0, len(pr_order), 64):
            chunk = pr_order[s : s + 64]
            inp = _collate_batch([pr_ids[int(i)] for i in chunk], pad_id, device)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                pooled = _pool_hidden(enc(**inp).last_hidden_state, inp["attention_mask"], "mean")
            q = torch.sigmoid(head(scale * F.normalize(pooled, dim=-1))).float().cpu().numpy()
            preds_sorted.append(q)
    q_sorted = np.vstack(preds_sorted)
    q_all = np.empty_like(q_sorted)
    q_all[pr_order] = q_sorted
    assert np.isfinite(q_all).all()
    del opt, sch, scaler, enc, head, msd_drops, tok, qt_t, sw_t, hy_t, lw
    free_gpu()
    return q_all


def _load_llm_lora_state(cfg: dict):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModel, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp_dtype, use_amp, use_scaler = _select_amp(device)
    tok = AutoTokenizer.from_pretrained(cfg["model_name"], trust_remote_code=False)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token or tok.unk_token
    tok.padding_side = "right"

    kw = {"torch_dtype": amp_dtype, "trust_remote_code": False}
    try:
        base = AutoModel.from_pretrained(cfg["model_name"], attn_implementation="sdpa", **kw).to(device)
    except Exception:
        base = AutoModel.from_pretrained(cfg["model_name"], **kw).to(device)
    base.config.use_cache = False
    try:
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    except TypeError:
        base.gradient_checkpointing_enable()
    if hasattr(base, "enable_input_require_grads"):
        base.enable_input_require_grads()

    lora_cfg = LoraConfig(
        r=int(cfg["lora_r"]),
        lora_alpha=int(cfg["lora_alpha"]),
        lora_dropout=float(cfg["lora_dropout"]),
        bias="none",
        target_modules=list(cfg["target_modules"]),
    )
    peft_model = get_peft_model(base, lora_cfg)
    for _, p in peft_model.named_parameters():
        if p.requires_grad:
            p.data = p.data.float()
    assert all(p.dtype == torch.float32 for p in peft_model.parameters() if p.requires_grad)
    return tok, peft_model, device, amp_dtype, use_amp, use_scaler


def _reset_lora_(peft_model, seed: int) -> None:
    import torch

    torch.manual_seed(seed)
    n_a, n_b, max_b = 0, 0, 0.0
    for name, p in peft_model.named_parameters():
        if not p.requires_grad:
            continue
        with torch.no_grad():
            if "lora_A" in name:
                torch.nn.init.kaiming_uniform_(p, a=math.sqrt(5))
                n_a += 1
            elif "lora_B" in name:
                p.zero_()
                n_b += 1
                max_b = max(max_b, float(p.abs().max().item()))
    assert n_a > 0 and n_b > 0 and max_b == 0.0


def _train_predict_llm_lora(
    peft_state: tuple,
    cfg: dict,
    train_texts: list[str],
    q_targets_np: np.ndarray,
    sample_w_np: np.ndarray,
    hard_y_np: np.ndarray,
    pred_texts: list[str],
    seed: int,
    bs: int,
    accum: int,
) -> np.ndarray:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from transformers import get_cosine_schedule_with_warmup

    tok, peft_model, device, amp_dtype, use_amp, use_scaler = peft_state
    pad_id = int(tok.pad_token_id)
    _reset_lora_(peft_model, seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    tr_ids = tok(train_texts, truncation=True, max_length=int(cfg["max_len"]), padding=False)["input_ids"]
    pr_ids = tok(pred_texts, truncation=True, max_length=int(cfg["max_len"]), padding=False)["input_ids"]
    tr_lens = np.array([len(x) for x in tr_ids], dtype=np.float32)

    head = nn.Linear(peft_model.config.hidden_size, 4).float().to(device)
    msd_drops = nn.ModuleList([nn.Dropout(0.1) for _ in range(5)])
    lora_params = [p for p in peft_model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([
        {"params": lora_params, "lr": float(cfg["lr"]), "weight_decay": 0.01},
        {"params": list(head.parameters()), "lr": float(cfg["head_lr"]), "weight_decay": 0.0},
    ])
    epochs = int(cfg["epochs"])
    total_steps = max(1, epochs * math.ceil(math.ceil(len(train_texts) / bs) / accum))
    sch = get_cosine_schedule_with_warmup(opt, max(1, int(0.10 * total_steps)), total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    qt_t = torch.from_numpy(q_targets_np.astype(np.float32)).to(device)
    sw_t = torch.from_numpy(sample_w_np.astype(np.float32)).to(device)
    hy_t = torch.from_numpy(hard_y_np.astype(np.int64)).to(device)
    lw = torch.tensor(LOSS_WEIGHTS, dtype=torch.float32, device=device)
    scale, rank_w = float(cfg["scale"]), float(cfg["rank_w"])

    rng = np.random.default_rng(seed)
    peft_model.train(); head.train(); msd_drops.train(); opt.zero_grad(set_to_none=True)

    for _ in range(epochs):
        noisy_lens = tr_lens + rng.uniform(-24.0, 24.0, size=len(tr_lens))
        sorted_idx = np.argsort(noisy_lens, kind="mergesort")
        batches = [sorted_idx[i : i + bs] for i in range(0, len(sorted_idx), bs)]
        order = rng.permutation(len(batches))
        for step_b, slot in enumerate(order):
            bi = batches[slot]
            inp = _collate_batch([tr_ids[int(i)] for i in bi], pad_id, device)
            bi_t = torch.as_tensor(bi, dtype=torch.long, device=device)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                out_m = peft_model(**inp, use_cache=False)
                pooled = _pool_hidden(out_m.last_hidden_state, inp["attention_mask"], "last")
            logits = torch.stack([head(scale * F.normalize(d(pooled), dim=-1)) for d in msd_drops], dim=0).mean(dim=0)
            loss = _compute_hybrid_loss(logits, qt_t[bi_t], sw_t[bi_t], hy_t[bi_t], lw, rank_w=rank_w) / accum
            scaler.scale(loss).backward() if use_scaler else loss.backward()
            if (step_b + 1) % accum == 0 or (step_b + 1) == len(batches):
                if use_scaler:
                    scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(lora_params + list(head.parameters()), 1.0)
                if use_scaler:
                    old_s = scaler.get_scale()
                    scaler.step(opt); scaler.update()
                    if scaler.get_scale() == old_s:
                        sch.step()
                else:
                    opt.step(); sch.step()
                opt.zero_grad(set_to_none=True)

    peft_model.eval(); head.eval()
    pr_order = np.argsort([len(x) for x in pr_ids], kind="mergesort")
    preds_sorted = []
    with torch.inference_mode():
        for s in range(0, len(pr_order), 16):
            chunk = pr_order[s : s + 16]
            inp = _collate_batch([pr_ids[int(i)] for i in chunk], pad_id, device)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                pooled = _pool_hidden(peft_model(**inp, use_cache=False).last_hidden_state, inp["attention_mask"], "last")
            q = torch.sigmoid(head(scale * F.normalize(pooled, dim=-1))).float().cpu().numpy()
            preds_sorted.append(q)
    q_sorted = np.vstack(preds_sorted)
    q_all = np.empty_like(q_sorted)
    q_all[pr_order] = q_sorted
    assert np.isfinite(q_all).all()
    del opt, sch, scaler, head, msd_drops, qt_t, sw_t, hy_t, lw
    free_gpu()
    return q_all


def run_worker(args) -> int:
    import torch

    cfg = dict(PRESETS[args.preset])
    data_dir, tmp_dir, out_dir = Path(args.data_dir), Path(args.tmp_dir), Path(args.out_dir)
    folds_dir, locks_dir = tmp_dir / "folds", tmp_dir / "locks"
    folds_dir.mkdir(parents=True, exist_ok=True)
    locks_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    df_txt = pd.read_csv(data_dir / "exp012_texts_s2.csv")
    df_folds = pd.read_csv(data_dir / "folds_15.csv")
    tr_df = df_txt[df_txt["split"] == "train"].copy().set_index("id")
    te_df = df_txt[df_txt["split"] == "test"].sort_values("orig_pos").reset_index(drop=True)
    all_tr_ids = sorted(tr_df.index.astype(int).tolist())
    te_texts = [f"{cfg['prefix']}{t}" for t in te_df["joint_text_s2"].astype(str)]
    pseudo_dir = Path(args.pseudo_dir) if args.pseudo_dir else None

    jobs = [{"kind": "fold", "seed": int(s), "fold": int(k), "tag": f"s{s}_f{k}"} for s in args.seeds for k in range(5)]
    for ts in args.test_seeds:
        jobs.append({"kind": "test", "seed": int(ts), "fold": -1, "tag": f"test_s{ts}"})

    peft_state = _load_llm_lora_state(cfg) if cfg["kind"] == "llm_lora" else None
    gpu_tag = os.environ.get("CUDA_VISIBLE_DEVICES", "0")

    for job in jobs:
        if args.deadline_epoch > 0 and time.time() >= args.deadline_epoch:
            print(f"[GPU{gpu_tag}] Deadline reached before {args.preset} {job['tag']}", flush=True)
            break
        tag, seed = job["tag"], job["seed"]
        if job["kind"] == "fold":
            out_file = folds_dir / f"{args.preset}_{tag}.csv"
            ft_file = folds_dir / f"{args.preset}_foldtest_{tag}.npy"
            done = out_file.exists() and (pseudo_dir is not None or ft_file.exists())
        else:
            out_file, ft_file = folds_dir / f"{args.preset}_{tag}.npy", None
            done = out_file.exists()
        if done or not _atomic_try_claim(locks_dir / f"{args.preset}_{tag}.lock"):
            continue

        tf = time.time()
        try:
            if job["kind"] == "fold":
                k = job["fold"]
                va_ids_all = set(df_folds.loc[(df_folds["seed"] == seed) & (df_folds["fold"] == k), "id"].to_numpy(int))
                tr_ids = [pid for pid in all_tr_ids if pid not in va_ids_all]
                f_sub = tr_df.loc[tr_ids]
                v_scored = tr_df.loc[sorted(va_ids_all)]
                v_scored = v_scored[v_scored["venue"] != "iclp"].copy()

                train_texts = [f"{cfg['prefix']}{t}" for t in f_sub["joint_text_s2"].astype(str)]
                y_tr = f_sub["label"].to_numpy(int)
                q_targets = np.column_stack([(y_tr >= thr).astype(np.float32) for thr in (2, 3, 4, 5)])
                sample_w = _importance_weights(f_sub)
                hard_y = y_tr.astype(np.int64)
                val_texts = [f"{cfg['prefix']}{t}" for t in v_scored["joint_text_s2"].astype(str)]
                pred_texts = val_texts if pseudo_dir is not None else (val_texts + te_texts)
                if pseudo_dir is not None:
                    pl_arr = np.load(pseudo_dir / f"pseudo_{tag}.npy").astype(np.float32)
                    train_texts = train_texts + te_texts
                    q_targets = np.vstack([q_targets, pl_arr])
                    sample_w = np.concatenate([sample_w, np.full(len(te_df), float(args.pl_weight), dtype=np.float32)])
                    hard_y = np.concatenate([hard_y, np.full(len(te_df), -1, dtype=np.int64)])
            else:
                f_sub = tr_df.loc[all_tr_ids]
                train_texts = [f"{cfg['prefix']}{t}" for t in f_sub["joint_text_s2"].astype(str)]
                y_tr = f_sub["label"].to_numpy(int)
                q_targets = np.column_stack([(y_tr >= thr).astype(np.float32) for thr in (2, 3, 4, 5)])
                sample_w = _importance_weights(f_sub)
                hard_y = y_tr.astype(np.int64)
                pred_texts = te_texts
                if pseudo_dir is not None:
                    pl_arr = np.load(pseudo_dir / "pseudo_full.npy").astype(np.float32)
                    train_texts = train_texts + te_texts
                    q_targets = np.vstack([q_targets, pl_arr])
                    sample_w = np.concatenate([sample_w, np.full(len(te_df), float(args.pl_weight), dtype=np.float32)])
                    hard_y = np.concatenate([hard_y, np.full(len(te_df), -1, dtype=np.int64)])

            cur_bs, cur_accum, cur_ckpt = int(cfg["bs"]), int(cfg["accum"]), bool(cfg["grad_ckpt"])
            while True:
                try:
                    if cfg["kind"] == "llm_lora":
                        q_pred = _train_predict_llm_lora(peft_state, cfg, train_texts, q_targets, sample_w, hard_y, pred_texts, seed, cur_bs, cur_accum)
                    else:
                        q_pred = _train_predict_encoder(cfg, train_texts, q_targets, sample_w, hard_y, pred_texts, seed, cur_bs, cur_accum, cur_ckpt, float(cfg["lr"]))
                    break
                except torch.cuda.OutOfMemoryError:
                    free_gpu()
                    if cur_bs <= 1 or (cfg["kind"] == "encoder" and cur_ckpt and cur_bs <= 4):
                        raise
                    new_bs = max(1 if cfg["kind"] == "llm_lora" else 4, cur_bs // 2)
                    cur_accum = max(1, (cur_bs * cur_accum) // new_bs)
                    cur_bs, cur_ckpt = new_bs, True
                    print(f"  [GPU{gpu_tag} OOM] {args.preset} {tag}: bs->{cur_bs}, accum->{cur_accum}", flush=True)

            if job["kind"] == "fold":
                n_val = len(v_scored)
                q_val = q_pred[:n_val]
                if pseudo_dir is None:
                    tmp_ft = ft_file.with_suffix(".tmp.npy")
                    np.save(tmp_ft, q_pred[n_val:].astype(np.float32))
                    os.replace(tmp_ft, ft_file)
                fold_auc = float(roc_auc_score((v_scored["label"].to_numpy(int) > 1).astype(int), q_val[:, 0]))
                out_df = pd.DataFrame({
                    "seed": seed, "fold": k, "id": v_scored.index.to_numpy(int),
                    "label": v_scored["label"].to_numpy(int), "venue": v_scored["venue"].to_numpy(),
                    "pb": q_val[:, 0], "eg": q_val.mean(axis=1),
                    "q2": q_val[:, 0], "q3": q_val[:, 1], "q4": q_val[:, 2], "q5": q_val[:, 3],
                })
                tmp_c = out_file.with_suffix(".tmp.csv")
                out_df.to_csv(tmp_c, index=False)
                os.replace(tmp_c, out_file)
                print(f"[GPU{gpu_tag}] [DONE] {args.preset} {tag} in {time.time() - tf:.1f}s (bs={cur_bs}) AUC={fold_auc:.4f}", flush=True)
            else:
                tmp_n = out_file.with_suffix(".tmp.npy")
                np.save(tmp_n, q_pred.astype(np.float32))
                os.replace(tmp_n, out_file)
                print(f"[GPU{gpu_tag}] [DONE] {args.preset} {tag} in {time.time() - tf:.1f}s mean_pb={q_pred[:, 0].mean():.3f}", flush=True)
        finally:
            (locks_dir / f"{args.preset}_{tag}.lock").unlink(missing_ok=True)
            free_gpu()

    if peft_state is not None:
        del peft_state
        free_gpu()
    return 0


def gate_preset(preset: str, tmp_dir: Path, out_dir: Path, min_auc: float) -> int:
    folds_dir = tmp_dir / "folds"
    parts = [folds_dir / f"{preset}_s0_f{k}.csv" for k in range(5)]
    if not all(p.is_file() for p in parts):
        res = {"preset": preset, "passed": False, "reason": "incomplete_seed0"}
        (out_dir / f"gate_{preset}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(f"[GATE {preset}] INCOMPLETE Seed 0 -> FAIL", flush=True)
        return 0
    s0 = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
    yb = (s0["label"].to_numpy(int) > 1).astype(int)
    auc = float(roc_auc_score(yb, s0["pb"].to_numpy(float)))
    passed = auc >= min_auc
    res = {"preset": preset, "seed0_auc": round(auc, 5), "min_auc": min_auc, "passed": bool(passed)}
    (out_dir / f"gate_{preset}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[GATE {preset}] Seed-0 AUC={auc:.4f} (min={min_auc:.3f}) -> {'PASS' if passed else 'FAIL'}", flush=True)
    return 0


def assemble_preset(preset: str, data_dir: Path, tmp_dir: Path, out_dir: Path) -> int:
    folds_dir = tmp_dir / "folds"
    out_dir.mkdir(parents=True, exist_ok=True)
    df_txt = pd.read_csv(data_dir / "exp012_texts_s2.csv")
    ha_map = dict(zip(df_txt["id"].to_numpy(int), df_txt["has_abs_oa"].to_numpy(int)))
    te_ids = df_txt.loc[df_txt["split"] == "test"].sort_values("orig_pos")["id"].to_numpy(np.int64)

    fold_dfs, seeds_ok = [], []
    for s in SEEDS:
        fps = [folds_dir / f"{preset}_s{s}_f{k}.csv" for k in range(5)]
        if all(p.is_file() for p in fps):
            fold_dfs.extend(pd.read_csv(p) for p in fps)
            seeds_ok.append(s)
    if not fold_dfs:
        print(f"[ASSEMBLE SKIP] {preset}: no complete seed found", flush=True)
        return 0

    oof_df = pd.concat(fold_dfs, ignore_index=True).sort_values(["seed", "fold", "id"]).reset_index(drop=True)
    oof_df.to_csv(out_dir / f"{preset}_oof.csv", index=False)

    test_parts = [np.load(folds_dir / f"{preset}_test_s{ts}.npy").astype(np.float64) for ts in SEEDS if (folds_dir / f"{preset}_test_s{ts}.npy").is_file()]
    if test_parts:
        q_te = np.mean(test_parts, axis=0)
        assert q_te.shape == (596, 4) and np.isfinite(q_te).all()
        np.savez(
            out_dir / f"test_pred_{preset}.npz",
            id=te_ids, pb=q_te[:, 0], eg=q_te.mean(axis=1),
            q2=q_te[:, 0], q3=q_te[:, 1], q4=q_te[:, 2], q5=q_te[:, 3],
        )

    yb = (oof_df["label"].to_numpy(int) > 1).astype(int)
    pb, eg = oof_df["pb"].to_numpy(float), oof_df["eg"].to_numpy(float)
    ha = np.array([ha_map[int(i)] for i in oof_df["id"]], dtype=int) == 1
    aucs = {"all": float(roc_auc_score(yb, pb)), "abs_oa_1": float(roc_auc_score(yb[ha], pb[ha])), "abs_oa_0": float(roc_auc_score(yb[~ha], pb[~ha]))}
    for v in ("cav", "kr", "lics", "lpnmr"):
        mv = (oof_df["venue"] == v).to_numpy()
        aucs[v] = float(roc_auc_score(yb[mv], pb[mv]))

    sc_list = []
    for s in seeds_ok:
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

    summ = {"preset": preset, "seeds": seeds_ok, "n_test_seeds": len(test_parts), "aucs": {k: round(v, 4) for k, v in aucs.items()}, "fixed_t55": round(cv_t55, 5)}
    (out_dir / f"{preset}_summary.json").write_text(json.dumps(summ, indent=2), encoding="utf-8")
    print(f"[ASSEMBLE] {preset:22s} s={seeds_ok} ts={len(test_parts)} | AUC={aucs['all']:.4f} (abs0={aucs['abs_oa_0']:.4f} lics={aucs['lics']:.4f}) | T55={cv_t55:.5f}", flush=True)
    return 0


def build_pseudo(presets: list[str], tmp_dir: Path, out_dir: Path, min_auc: float = 0.795) -> int:
    folds_dir, pseudo_dir = tmp_dir / "folds", tmp_dir / "pseudo"
    pseudo_dir.mkdir(parents=True, exist_ok=True)
    kept = []
    for p in presets:
        sp = out_dir / f"{p}_summary.json"
        if not sp.is_file():
            continue
        sm = json.loads(sp.read_text(encoding="utf-8"))
        auc = float(sm["aucs"]["all"])
        ok_ft = all((folds_dir / f"{p}_foldtest_s{s}_f{k}.npy").is_file() for s in SEEDS for k in range(5))
        ok_ts = all((folds_dir / f"{p}_test_s{ts}.npy").is_file() for ts in SEEDS)
        if sm.get("seeds") == [0, 1, 2] and auc >= min_auc and ok_ft and ok_ts:
            kept.append((p, auc))
    assert kept, f"No Stage 1 encoder met min_auc={min_auc} with full 15-fold + 3-seed coverage!"
    print(f"[BUILD PSEUDO] Averaging {kept}", flush=True)
    for s in SEEDS:
        for k in range(5):
            pl = np.mean([np.load(folds_dir / f"{p}_foldtest_s{s}_f{k}.npy").astype(np.float64) for p, _ in kept], axis=0).astype(np.float32)
            np.save(pseudo_dir / f"pseudo_s{s}_f{k}.npy", pl)
    pl_full = np.mean([np.load(folds_dir / f"{p}_test_s{ts}.npy").astype(np.float64) for p, _ in kept for ts in SEEDS], axis=0).astype(np.float32)
    np.save(pseudo_dir / "pseudo_full.npy", pl_full)
    (out_dir / "pseudo_sources.json").write_text(json.dumps({"kept": kept, "mean_pb": round(float(pl_full[:, 0].mean()), 4)}, indent=2), encoding="utf-8")
    return 0


def self_test(data_dir: Path, tmp_dir: Path, out_dir: Path, skip_gpu: bool) -> int:
    import tempfile

    sys.path.insert(0, str(ROOT / "tools"))
    import score as score_mod

    assert score_mod.selftest() == 0
    df_txt = pd.read_csv(data_dir / "exp012_texts_s2.csv")
    df_folds = pd.read_csv(data_dir / "folds_15.csv")
    assert len(df_txt) == 3090 and len(df_folds) == 7482
    assert np.array_equal(np.sort(df_txt.loc[df_txt["split"] == "test", "orig_pos"].to_numpy(int)), np.arange(596))

    w = _importance_weights(df_txt[df_txt["split"] == "train"])
    assert np.isclose(w[df_txt.loc[df_txt["split"] == "train", "venue"] == "iclp"], 0.35).all()
    assert np.isclose(w[(df_txt.loc[df_txt["split"] == "train", "venue"] == "kr") & (df_txt.loc[df_txt["split"] == "train", "year"] >= 2024)], 0.50).all()

    import torch
    lg = torch.randn(6, 4, requires_grad=True)
    l = _compute_hybrid_loss(lg, torch.rand(6, 4), torch.tensor([1.0, 0.35, 0.5, 1.0, 0.45, 0.45]), torch.tensor([1, 2, 4, 5, -1, -1]), torch.tensor(LOSS_WEIGHTS), 0.25)
    l.backward()
    assert torch.isfinite(l).item()

    with tempfile.TemporaryDirectory() as td:
        lp = Path(td) / "t.lock"
        assert _atomic_try_claim(lp) and not _atomic_try_claim(lp)
        lp.unlink()

    if not skip_gpu:
        import peft  # noqa: F401
        assert torch.cuda.is_available(), "CUDA required!"
        print(f"GPU OK: count={torch.cuda.device_count()} | torch={torch.__version__} | peft={peft.__version__}", flush=True)
    else:
        print("[SKIP-GPU] Local CPU self-test check only.", flush=True)

    tmp_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    print("EXP-013 SELF-TEST PASS", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["self_test", "extract_emb", "worker", "gate_preset", "assemble", "build_pseudo"])
    ap.add_argument("--emb-model", choices=sorted(EMB_PRESETS), default="qwen3_4b_s2")
    ap.add_argument("--preset", choices=sorted(PRESETS), default="s2iw_specter2")
    ap.add_argument("--presets", nargs="+", default=["s2iw_specter2", "s2iw_scincl", "s2iw_bge_large"])
    ap.add_argument("--data-dir", default="data/interim")
    ap.add_argument("--tmp-dir", default="/tmp/exp013_tmp")
    ap.add_argument("--out-dir", default="/kaggle/working/exp013_outputs")
    ap.add_argument("--pseudo-dir", default="")
    ap.add_argument("--pl-weight", type=float, default=0.45)
    ap.add_argument("--min-auc", type=float, default=0.790)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--test-seeds", type=int, nargs="*", default=[0, 1, 2])
    ap.add_argument("--deadline-epoch", type=float, default=0.0)
    ap.add_argument("--skip-gpu", action="store_true")
    a = ap.parse_args()

    dd, td, od = Path(a.data_dir), Path(a.tmp_dir), Path(a.out_dir)
    if a.mode == "self_test":
        return self_test(dd, td, od, skip_gpu=a.skip_gpu)
    if a.mode == "extract_emb":
        return extract_emb(a.emb_model, dd, od)
    if a.mode == "worker":
        return run_worker(a)
    if a.mode == "gate_preset":
        return gate_preset(a.preset, td, od, min_auc=a.min_auc)
    if a.mode == "assemble":
        return assemble_preset(a.preset, dd, td, od)
    if a.mode == "build_pseudo":
        return build_pseudo(a.presets, td, od, min_auc=a.min_auc)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
