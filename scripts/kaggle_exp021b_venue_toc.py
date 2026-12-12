"""EXP-021b: Dual-GPU Parallel Venue-Decoupled & TOC Multi-Arch Fine-Tuning Engine (Kaggle T4 x2).

Architecture:
  - Normalized embedding + scale=16.0 cosine head + 5x multi-sample dropout (0.1)
  - 4-threshold ordinal BCE (y >= 2,3,4,5) + gain-weighted pairwise RankNet (rank_w=0.35)
  - LLRD (0.9) on full encoders; Pure-PyTorch LoRA (r=16, alpha=32) on Qwen3-Embedding-0.6B
  - Snapshot ensembling: 0.35 * Epoch 3 + 0.65 * Epoch 4
  - Per-preset `venue_weights` for LICS TOC-only specialist (`lics=2.5`) & CAV full-abstract specialist (`cav=2.5`)
  - Seed-0 Gate before Seeds 1-2 & Test; FP32 forced for `microsoft/deberta-v3-large`

CLI modes:
  --mode self_test
  --mode worker   --preset <name> --seeds ... --test-seeds ... --data-dir <dir> --out-dir <dir>
  --mode gate_eval --preset <name> --data-dir <dir> --out-dir <dir>
  --mode assemble --preset <name> --data-dir <dir> --out-dir <dir>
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

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (0, 1, 2)
LOSS_WEIGHTS = (1.6, 1.1, 0.9, 0.7)

_COMMON = {
    "prefix": "",
    "max_len": 256,
    "epochs": 4,
    "snapshot_prev_w": 0.35,
    "head_lr": 3e-4,
    "llrd": 0.90,
    "scale": 16.0,
    "rank_w": 0.35,
    "grad_ckpt": True,
    "abs1_only": False,
    "use_lora": False,
    "force_fp32": False,
    "venue_weights": {},
    "gate_venue": None,
    "min_gate_auc": 0.785,
}

PRESETS: dict[str, dict] = {
    "toc21_arctic_l_v2": {
        **_COMMON,
        "model_name": "Snowflake/snowflake-arctic-embed-l-v2.0",
        "text_col": "meta_toc_text",
        "pool": "cls",
        "bs": 16,
        "accum": 2,
        "lr": 1.2e-5,
    },
    "toc21_me5_large": {
        **_COMMON,
        "model_name": "intfloat/multilingual-e5-large",
        "text_col": "meta_toc_text",
        "prefix": "passage: ",
        "pool": "mean",
        "bs": 16,
        "accum": 2,
        "lr": 1.5e-5,
    },
    "toc21_bge_m3": {
        **_COMMON,
        "model_name": "BAAI/bge-m3",
        "text_col": "meta_toc_text",
        "pool": "mean",
        "bs": 16,
        "accum": 2,
        "lr": 1.2e-5,
    },
    "lics21_spec_arctic_l_v2": {
        **_COMMON,
        "model_name": "Snowflake/snowflake-arctic-embed-l-v2.0",
        "text_col": "meta_toc_text",
        "pool": "cls",
        "bs": 16,
        "accum": 2,
        "lr": 1.2e-5,
        "venue_weights": {"lics": 2.5, "lpnmr": 1.0, "cav": 0.4, "kr": 0.4},
        "gate_venue": "lics",
        "min_gate_auc": 0.765,
    },
    "cav21_spec_arctic_l_v2": {
        **_COMMON,
        "model_name": "Snowflake/snowflake-arctic-embed-l-v2.0",
        "text_col": "cav_hybrid_text",
        "max_len": 512,
        "pool": "cls",
        "bs": 8,
        "accum": 4,
        "lr": 1.2e-5,
        "venue_weights": {"cav": 2.5, "lics": 0.4, "kr": 0.6, "lpnmr": 0.6},
        "gate_venue": "cav",
        "min_gate_auc": 0.775,
    },
    "toc21_deberta_v3_large": {
        **_COMMON,
        "model_name": "microsoft/deberta-v3-large",
        "text_col": "meta_toc_text",
        "pool": "mean",
        "bs": 16,
        "accum": 2,
        "lr": 1.2e-5,
        "force_fp32": True,
        "min_gate_auc": 0.780,
    },
    "toc21_qwen3_06b_lora": {
        **_COMMON,
        "model_name": "Qwen/Qwen3-Embedding-0.6B",
        "text_col": "meta_toc_text",
        "pool": "last",
        "bs": 32,
        "accum": 1,
        "lr": 1.5e-4,
        "head_lr": 1e-3,
        "llrd": 1.0,
        "use_lora": True,
        "lora_r": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.05,
        "min_gate_auc": 0.780,
    },
}

LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def free_gpu() -> None:
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def pool_hidden(last_hidden, attention_mask, mode: str):
    import torch

    att = attention_mask.to(last_hidden.device)
    if mode == "mean":
        mask = att.unsqueeze(-1).type_as(last_hidden)
        return (last_hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
    if mode == "cls":
        return last_hidden[:, 0]
    if mode == "last":
        idx_last = (att.sum(dim=1) - 1).clamp(min=0)
        batch_idx = torch.arange(last_hidden.size(0), device=last_hidden.device)
        return last_hidden[batch_idx, idx_last]
    raise ValueError(f"Unsupported pool mode: {mode!r}")


def _select_amp(device: str, force_fp32: bool = False):
    import torch

    if force_fp32 or device != "cuda":
        return torch.float32, False, False
    major, _ = torch.cuda.get_device_capability(0)
    amp_dtype = torch.bfloat16 if (major >= 8 and torch.cuda.is_bf16_supported()) else torch.float16
    return amp_dtype, True, (amp_dtype == torch.float16)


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


def _tokenize_for_pool(tok, texts: list[str], max_len: int, pool_mode: str) -> list[list[int]]:
    if pool_mode == "last" and getattr(tok, "eos_token", None):
        eos = tok.eos_token
        proc = [t if t.endswith(eos) else f"{t}{eos}" for t in texts]
    else:
        proc = texts
    ids_list = tok(proc, truncation=True, max_length=max_len, padding=False)["input_ids"]
    if pool_mode == "last" and tok.eos_token_id is not None:
        eos_id = int(tok.eos_token_id)
        for row in ids_list:
            if row and row[-1] != eos_id:
                row[-1] = eos_id
    return ids_list


def _make_lora_linear_cls():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class LoRALinear(nn.Module):
        def __init__(self, base: nn.Linear, r: int = 16, alpha: int = 32, dropout: float = 0.05) -> None:
            super().__init__()
            self.base = base
            self.base.weight.requires_grad_(False)
            if self.base.bias is not None:
                self.base.bias.requires_grad_(False)
            self.scaling = float(alpha) / float(r)
            self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
            dev = base.weight.device
            self.lora_a = nn.Parameter(torch.empty(r, base.in_features, device=dev, dtype=torch.float32))
            self.lora_b = nn.Parameter(torch.zeros(base.out_features, r, device=dev, dtype=torch.float32))
            nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out = self.base(x)
            delta = F.linear(F.linear(self.drop(x.float()), self.lora_a), self.lora_b) * self.scaling
            return out + delta.to(out.dtype)

    return LoRALinear


def _apply_lora_adapters(enc, r: int, alpha: int, dropout: float, targets: tuple[str, ...] = LORA_TARGETS) -> int:
    import torch.nn as nn

    for p in enc.parameters():
        p.requires_grad = False
    lora_cls = _make_lora_linear_cls()
    replaced = 0
    for _mod_name, mod in list(enc.named_modules()):
        for child_name, child in list(mod.named_children()):
            if isinstance(child, nn.Linear) and child_name in targets:
                setattr(mod, child_name, lora_cls(child, r=r, alpha=alpha, dropout=dropout))
                replaced += 1
    if replaced == 0:
        raise RuntimeError(f"No nn.Linear modules matched LoRA targets {targets}")
    return replaced


def _enable_grad_ckpt_with_inputs(enc) -> None:
    try:
        enc.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    except TypeError:
        enc.gradient_checkpointing_enable()
    if hasattr(enc, "enable_input_require_grads"):
        enc.enable_input_require_grads()
    else:
        emb_layer = enc.get_input_embeddings()
        if emb_layer is not None:
            emb_layer.register_forward_hook(lambda _mod, _inp, out: out.requires_grad_(True))


def _build_llrd_param_groups(enc, head, base_lr: float, head_lr: float, llrd: float, weight_decay: float = 0.01):
    n_layers = int(getattr(enc.config, "num_hidden_layers", 12))
    layer_re = re.compile(r"(?:encoder\.layer|layers)\.(\d+)\.")
    no_decay = ("bias", "LayerNorm.weight", "LayerNorm.bias", ".norm.weight", "norm.weight", "final_norm")
    groups: dict[tuple[float, float], list] = {}

    for name, p in enc.named_parameters():
        if not p.requires_grad:
            continue
        wd = 0.0 if ("lora_" in name or any(nd in name for nd in no_decay)) else weight_decay
        if abs(llrd - 1.0) < 1e-6:
            lr_i = base_lr
        else:
            m = layer_re.search(name)
            if m:
                layer_idx = int(m.group(1))
                lr_i = base_lr * (llrd ** max(0, n_layers - layer_idx))
            elif "rel_embeddings" in name:
                lr_i = base_lr * 0.5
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
        sw_h = sample_w[hm]
        mask_p = (yh[:, None] - yh[None, :]) > 0
        if mask_p.any():
            pair_gain = (yh[:, None] - yh[None, :]).float() / 4.0
            wp = (torch.sqrt(sw_h[:, None] * sw_h[None, :]) * pair_gain)[mask_p]
            l_pair = F.softplus(-6.0 * (eg_h[:, None] - eg_h[None, :]))[mask_p]
            l_rank = (l_pair * wp).sum() / wp.sum().clamp(min=1e-6)
        else:
            l_rank = logits.new_zeros(())
    else:
        l_rank = logits.new_zeros(())
    return l_ord + rank_w * l_rank


def _load_encoder_and_tok(cfg: dict, device: str, force_fp32: bool = False):
    import torch
    from transformers import AutoModel, AutoTokenizer

    mname = cfg["model_name"]
    try:
        tok = AutoTokenizer.from_pretrained(mname)
    except Exception:
        tok = AutoTokenizer.from_pretrained(mname, use_fast=False)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token or tok.unk_token

    if cfg.get("use_lora", False):
        dtype = torch.float16 if (device == "cuda" and not force_fp32) else torch.float32
        enc = AutoModel.from_pretrained(mname, torch_dtype=dtype).to(device)
        if hasattr(enc.config, "use_cache"):
            enc.config.use_cache = False
        _apply_lora_adapters(enc, r=int(cfg["lora_r"]), alpha=int(cfg["lora_alpha"]), dropout=float(cfg["lora_dropout"]))
        return tok, enc

    enc = AutoModel.from_pretrained(mname)
    if hasattr(enc.config, "use_cache"):
        enc.config.use_cache = False
    for name, p in enc.named_parameters():
        if "pooler" in name:
            p.requires_grad = False
    return tok, enc.float().to(device)


def _predict_probs(
    enc,
    head,
    pr_ids: list[list[int]],
    pr_order: np.ndarray,
    pad_id: int,
    device: str,
    amp_dtype,
    use_amp: bool,
    pool_mode: str,
    scale: float,
    eval_bs: int = 32,
) -> np.ndarray:
    import torch
    import torch.nn.functional as F

    enc.eval()
    head.eval()
    preds_sorted = []
    with torch.inference_mode():
        for s in range(0, len(pr_order), eval_bs):
            chunk_idx = pr_order[s : s + eval_bs]
            inp = _collate_batch([pr_ids[int(i)] for i in chunk_idx], pad_id, device)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                out_enc = enc(**inp)
                pooled = pool_hidden(out_enc.last_hidden_state, inp["attention_mask"], pool_mode).float()
            emb = F.normalize(pooled, dim=-1)
            q = torch.sigmoid(head(scale * emb)).float().cpu().numpy()
            preds_sorted.append(q)

    q_sorted = np.vstack(preds_sorted)
    q_all = np.empty_like(q_sorted)
    q_all[pr_order] = q_sorted
    return q_all


def _blend_snapshot(q_prev: np.ndarray | None, q_last: np.ndarray, prev_w: float) -> np.ndarray:
    if q_prev is None or prev_w <= 0.0:
        return q_last
    return float(prev_w) * q_prev + (1.0 - float(prev_w)) * q_last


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
    force_fp32: bool = False,
) -> np.ndarray:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from transformers import get_cosine_schedule_with_warmup

    device = "cuda" if torch.cuda.is_available() else "cpu"
    eff_fp32 = bool(force_fp32 or cfg.get("force_fp32", False))
    amp_dtype, use_amp, use_scaler = _select_amp(device, force_fp32=eff_fp32)

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    tok, enc = _load_encoder_and_tok(cfg, device, force_fp32=eff_fp32)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id if tok.eos_token_id is not None else 0)
    max_len = int(cfg["max_len"])
    pool_mode = str(cfg["pool"])

    tr_ids = _tokenize_for_pool(tok, train_texts, max_len, pool_mode)
    pr_ids = _tokenize_for_pool(tok, pred_texts, max_len, pool_mode)
    tr_lens = np.array([len(x) for x in tr_ids], dtype=np.float32)
    pr_order = np.argsort([len(x) for x in pr_ids], kind="mergesort")

    if grad_ckpt:
        _enable_grad_ckpt_with_inputs(enc)

    head = nn.Linear(enc.config.hidden_size, 4).float().to(device)
    msd_drops = nn.ModuleList([nn.Dropout(0.1) for _ in range(5)])

    param_groups = _build_llrd_param_groups(
        enc, head, base_lr=float(lr), head_lr=float(cfg["head_lr"]), llrd=float(cfg["llrd"]), weight_decay=0.01
    )
    opt = torch.optim.AdamW(param_groups)

    epochs = int(cfg["epochs"])
    snap_w = float(cfg.get("snapshot_prev_w", 0.0))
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
    trainable_params = [p for p in enc.parameters() if p.requires_grad] + list(head.parameters())
    q_prev = None

    for ep in range(epochs):
        noisy_lens = tr_lens + rng.uniform(-16.0, 16.0, size=len(tr_lens))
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
                pooled = pool_hidden(out_enc.last_hidden_state, inp["attention_mask"], pool_mode).float()
            logits = torch.stack([head(scale * F.normalize(d(pooled), dim=-1)) for d in msd_drops], dim=0).mean(dim=0)
            loss = _compute_hybrid_loss(logits, qt_t[bi_t], sw_t[bi_t], hy_t[bi_t], lw, rank_w=rank_w) / accum

            if use_scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            if (step_b + 1) % accum == 0 or (step_b + 1) == n_batches:
                if use_scaler:
                    scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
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

        if snap_w > 0.0 and epochs >= 2 and ep == epochs - 2:
            q_prev = _predict_probs(
                enc, head, pr_ids, pr_order, pad_id, device, amp_dtype, use_amp, pool_mode, scale, eval_bs=32
            )
            enc.train()
            head.train()
            msd_drops.train()
            free_gpu()

    q_last = _predict_probs(enc, head, pr_ids, pr_order, pad_id, device, amp_dtype, use_amp, pool_mode, scale, eval_bs=32)
    q_all = _blend_snapshot(q_prev, q_last, snap_w)
    assert np.isfinite(q_all).all(), f"Non-finite predictions detected for {cfg['model_name']}!"
    del opt, sch, scaler, enc, head, msd_drops, tok, qt_t, sw_t, hy_t, lw, trainable_params
    free_gpu()
    return q_all


def train_and_predict(cfg: dict, force_fp32: bool = False, **kwargs) -> tuple[np.ndarray, int, str]:
    import torch

    bs = int(cfg["bs"])
    accum = int(cfg["accum"])
    grad_ckpt = bool(cfg["grad_ckpt"])
    lr = float(cfg["lr"])
    eff_eff_bs = bs * accum

    cur_bs, cur_acc, cur_gc = bs, accum, grad_ckpt
    while True:
        try:
            q = _train_predict_once(
                cfg, bs=cur_bs, accum=cur_acc, grad_ckpt=cur_gc, lr=lr, force_fp32=force_fp32, **kwargs
            )
            return q, cur_bs, cfg["model_name"]
        except torch.cuda.OutOfMemoryError:
            free_gpu()
            if not cur_gc:
                cur_gc = True
            elif cur_bs > 4:
                cur_bs = max(4, cur_bs // 2)
                cur_acc = max(1, eff_eff_bs // cur_bs)
            elif cur_bs > 2:
                cur_bs = 2
                cur_acc = max(1, eff_eff_bs // cur_bs)
            else:
                raise
            print(f"[OOM] Retrying {cfg['model_name']} with bs={cur_bs}, accum={cur_acc}, grad_ckpt={cur_gc}", flush=True)


def _atomic_try_claim(lock_path: Path) -> bool:
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, f"pid={os.getpid()} t={time.time():.1f}\n".encode())
        os.close(fd)
        return True
    except FileExistsError:
        return False


def _fmt_texts(df_sub: pd.DataFrame, text_col: str, prefix: str) -> list[str]:
    vals = df_sub[text_col].astype(str).tolist()
    return [f"{prefix}{t}" for t in vals] if prefix else vals


def _train_sample_weights(
    f_sub: pd.DataFrame, iclp_w: float, kr24_w: float, venue_weights: dict[str, float] | None = None
) -> np.ndarray:
    w = np.ones(len(f_sub), dtype=np.float32)
    venues = f_sub["venue"].astype(str).to_numpy()
    years = f_sub["year"].to_numpy(int)
    if venue_weights:
        for v_name, vw in venue_weights.items():
            w[venues == v_name] *= float(vw)
    w[venues == "iclp"] = float(iclp_w)
    m_kr24 = (venues == "kr") & (years >= 2024)
    w[m_kr24] = np.minimum(w[m_kr24], float(kr24_w))
    return w


def _filter_train_df(f_sub: pd.DataFrame, abs1_only: bool) -> pd.DataFrame:
    if not abs1_only:
        return f_sub
    return f_sub[f_sub["has_abs"].to_numpy(int) == 1].copy()


def run_worker(args) -> int:
    cfg = dict(PRESETS[args.preset])
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)

    if (out_dir / f"{args.preset}_skip.txt").exists():
        print(f"[SKIP] {args.preset}: {args.preset}_skip.txt present.", flush=True)
        return 0

    force_fp32 = bool(cfg.get("force_fp32", False) or (out_dir / f"{args.preset}_fp32.txt").exists())
    folds_dir = out_dir / "folds"
    locks_dir = out_dir / "locks"
    folds_dir.mkdir(parents=True, exist_ok=True)
    locks_dir.mkdir(parents=True, exist_ok=True)

    df_txt = pd.read_csv(data_dir / "exp021_texts.csv")
    df_folds = pd.read_csv(data_dir / "folds_15.csv")
    tr_df = df_txt[df_txt["split"] == "train"].copy().set_index("id")
    te_df = df_txt[df_txt["split"] == "test"].sort_values("orig_pos").reset_index(drop=True)
    all_tr_ids = sorted(tr_df.index.astype(int).tolist())
    te_texts = _fmt_texts(te_df, cfg["text_col"], cfg["prefix"])
    abs1_only = bool(cfg.get("abs1_only", False))
    vw = cfg.get("venue_weights") or {}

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
        out_file = folds_dir / (f"{args.preset}_{tag}.csv" if job["kind"] == "fold" else f"{args.preset}_{tag}.npy")
        if out_file.exists():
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
                f_sub = _filter_train_df(tr_df.loc[tr_ids], abs1_only=abs1_only)
                v_sub = tr_df.loc[sorted(va_ids_all)]
                v_scored = v_sub[v_sub["venue"] != "iclp"].copy()

                train_texts = _fmt_texts(f_sub, cfg["text_col"], cfg["prefix"])
                y_tr = f_sub["label"].to_numpy(int)
                q_targets = np.column_stack([(y_tr >= thr).astype(np.float32) for thr in (2, 3, 4, 5)])
                sample_w = _train_sample_weights(f_sub, iclp_w=args.iclp_w, kr24_w=args.kr24_w, venue_weights=vw)
                hard_y = y_tr.astype(np.int64)
                pred_texts = _fmt_texts(v_scored, cfg["text_col"], cfg["prefix"])

                q_val, used_bs, used_model = train_and_predict(
                    cfg,
                    force_fp32=force_fp32,
                    train_texts=train_texts,
                    q_targets_np=q_targets,
                    sample_w_np=sample_w,
                    hard_y_np=hard_y,
                    pred_texts=pred_texts,
                    seed=seed,
                )
                yb_v = (v_scored["label"].to_numpy(int) > 1).astype(int)
                fold_auc = float(roc_auc_score(yb_v, q_val[:, 0]))
                gv = cfg.get("gate_venue")
                extra = ""
                if gv:
                    mv = (v_scored["venue"] == gv).to_numpy()
                    if mv.any() and len(np.unique(yb_v[mv])) > 1:
                        extra = f" {gv}={roc_auc_score(yb_v[mv], q_val[mv, 0]):.4f}"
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
                out_df.to_csv(tmp_csv, index=False, lineterminator="\n")
                os.replace(tmp_csv, out_file)
                print(
                    f"[GPU{gpu_tag}] [DONE] {args.preset} ({used_model.split('/')[-1]}) {tag} in {time.time() - tf:.1f}s "
                    f"(bs={used_bs}, fp32={force_fp32}, n_tr={len(f_sub)}) AUC={fold_auc:.4f}{extra}",
                    flush=True,
                )
            else:
                f_sub = _filter_train_df(tr_df.loc[all_tr_ids], abs1_only=abs1_only)
                train_texts = _fmt_texts(f_sub, cfg["text_col"], cfg["prefix"])
                y_tr = f_sub["label"].to_numpy(int)
                q_targets = np.column_stack([(y_tr >= thr).astype(np.float32) for thr in (2, 3, 4, 5)])
                sample_w = _train_sample_weights(f_sub, iclp_w=args.iclp_w, kr24_w=args.kr24_w, venue_weights=vw)
                hard_y = y_tr.astype(np.int64)

                q_te, used_bs, used_model = train_and_predict(
                    cfg,
                    force_fp32=force_fp32,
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
                    f"(bs={used_bs}, fp32={force_fp32}) mean_pb={q_te[:, 0].mean():.3f}",
                    flush=True,
                )
        finally:
            lock_file.unlink(missing_ok=True)
            free_gpu()
    return 0


def gate_eval(preset: str, data_dir: Path, out_dir: Path) -> int:
    cfg = PRESETS[preset]
    folds_dir = out_dir / "folds"
    parts = [folds_dir / f"{preset}_s0_f{k}.csv" for k in range(5)]
    if not all(p.is_file() for p in parts):
        print(f"[SEED0 GATE FAIL] {preset}: incomplete seed 0 folds", flush=True)
        (out_dir / f"{preset}_skip.txt").write_text("incomplete_seed0\n", encoding="utf-8", newline="\n")
        return 1
    df0 = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
    yb = (df0["label"].to_numpy(int) > 1).astype(int)
    pb = df0["pb"].to_numpy(float)
    auc_all = float(roc_auc_score(yb, pb))
    v_aucs = {}
    for v in ("cav", "kr", "lics", "lpnmr"):
        mv = (df0["venue"] == v).to_numpy()
        v_aucs[v] = float(roc_auc_score(yb[mv], pb[mv]))
    gv = cfg.get("gate_venue")
    gate_val = max(auc_all, v_aucs[gv]) if gv else auc_all
    min_auc = float(cfg["min_gate_auc"])
    msg = (
        f"[SEED0 GATE] {preset}: all={auc_all:.4f} (lics={v_aucs['lics']:.4f}, cav={v_aucs['cav']:.4f}, "
        f"kr={v_aucs['kr']:.4f}, lpnmr={v_aucs['lpnmr']:.4f}) | gate_val={gate_val:.4f} vs min={min_auc:.4f}"
    )
    print(msg, flush=True)
    if gate_val < min_auc:
        print(f"[SEED0 GATE FAIL] Skipping Seeds 1-2 & Test for {preset}.", flush=True)
        (out_dir / f"{preset}_skip.txt").write_text(msg + "\n", encoding="utf-8", newline="\n")
        return 1
    print(f"[SEED0 GATE PASS] {preset} proceeding to Seeds 1-2 & Test.", flush=True)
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
    df_txt = pd.read_csv(data_dir / "exp021_texts.csv")
    ha_map = dict(zip(df_txt["id"].to_numpy(int), df_txt["has_abs"].to_numpy(int)))
    te_df = df_txt[df_txt["split"] == "test"].sort_values("orig_pos").reset_index(drop=True)
    te_ids = te_df["id"].to_numpy(np.int64)
    te_ha = te_df["has_abs"].to_numpy(int) == 1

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
    oof_df.to_csv(out_dir / f"{preset}_oof.csv", index=False, lineterminator="\n")

    test_parts = []
    for ts in SEEDS:
        tp = folds_dir / f"{preset}_test_s{ts}.npy"
        if tp.exists():
            test_parts.append(np.load(tp).astype(np.float64))

    te_pb_abs1, te_pb_abs0 = float("nan"), float("nan")
    if test_parts:
        q_te = np.mean(test_parts, axis=0)
        assert q_te.shape == (596, 4) and np.isfinite(q_te).all()
        te_pb_abs1 = float(q_te[te_ha, 0].mean())
        te_pb_abs0 = float(q_te[~te_ha, 0].mean())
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

    summ = {
        "preset": preset,
        "text_col": PRESETS[preset]["text_col"],
        "venue_weights": PRESETS[preset]["venue_weights"],
        "use_lora": bool(PRESETS[preset].get("use_lora", False)),
        "aucs": {k: round(v, 4) for k, v in aucs.items()},
        "fixed_t55": round(cv_t55, 5),
        "n_test_seeds": len(test_parts),
        "oof_pb_abs1": round(float(pb[ha].mean()), 4),
        "oof_pb_abs0": round(float(pb[~ha].mean()), 4),
        "te_pb_abs1": round(te_pb_abs1, 4) if np.isfinite(te_pb_abs1) else None,
        "te_pb_abs0": round(te_pb_abs0, 4) if np.isfinite(te_pb_abs0) else None,
    }
    (out_dir / f"{preset}_summary.json").write_text(json.dumps(summ, indent=2), encoding="utf-8", newline="\n")
    print(
        f"[ASSEMBLE] {preset:22s} | AUC={aucs['all']:.4f} "
        f"(abs1={aucs['has_abs_1']:.4f}, abs0={aucs['has_abs_0']:.4f}, "
        f"lics={aucs['lics']:.4f}, cav={aucs['cav']:.4f}, kr={aucs['kr']:.4f}, lpnmr={aucs['lpnmr']:.4f}) "
        f"| T55={cv_t55:.5f} | pb(a1/a0) te={te_pb_abs1:.3f}/{te_pb_abs0:.3f}",
        flush=True,
    )
    return summ


def self_test(data_dir: Path, out_dir: Path, iclp_w: float = 0.25, kr24_w: float = 0.45) -> int:
    import tempfile
    import torch
    import torch.nn as nn

    sys.path.insert(0, str(ROOT / "tools"))
    import score as score_mod

    assert score_mod.selftest() == 0
    df_txt = pd.read_csv(data_dir / "exp021_texts.csv")
    df_folds = pd.read_csv(data_dir / "folds_15.csv")
    assert len(df_txt) == 3090 and len(df_folds) == 7482
    ha1 = df_txt["has_abs"].to_numpy(int) == 1
    assert int(ha1.sum()) == 2203 and int((~ha1).sum()) == 887
    for c in ("meta_toc_text", "cav_hybrid_text"):
        assert c in df_txt.columns and df_txt[c].notna().all()
        assert (~df_txt[c].astype(str).str.contains("TLDR:", regex=False)).all()
    assert (~df_txt["meta_toc_text"].astype(str).str.contains("\nAbstract:", regex=False)).all()
    assert df_txt.loc[ha1, "cav_hybrid_text"].astype(str).str.contains("\nAbstract:", regex=False).all()

    te_pos = df_txt.loc[df_txt["split"] == "test", "orig_pos"].to_numpy(int)
    assert np.array_equal(np.sort(te_pos), np.arange(596))

    tr_sub = df_txt[df_txt["split"] == "train"]
    w_lics = _train_sample_weights(tr_sub, iclp_w=iclp_w, kr24_w=kr24_w, venue_weights=PRESETS["lics21_spec_arctic_l_v2"]["venue_weights"])
    assert np.isclose(w_lics[tr_sub["venue"] == "iclp"], iclp_w).all()
    assert np.isclose(w_lics[tr_sub["venue"] == "lics"], 2.5).all()
    assert np.isclose(w_lics[(tr_sub["venue"] == "kr") & (tr_sub["year"] >= 2024)], min(0.4, kr24_w)).all()

    with tempfile.TemporaryDirectory() as td:
        lp = Path(td) / "t.lock"
        assert _atomic_try_claim(lp) and not _atomic_try_claim(lp)
        lp.unlink()

    hid = torch.arange(2 * 5 * 3, dtype=torch.float32).reshape(2, 5, 3)
    att = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]], dtype=torch.long)
    assert torch.allclose(pool_hidden(hid, att, "mean")[0], hid[0, :3].mean(dim=0))
    assert torch.allclose(pool_hidden(hid, att, "cls")[1], hid[1, 0])
    assert torch.allclose(pool_hidden(hid, att, "last")[0], hid[0, 2])
    assert torch.allclose(pool_hidden(hid, att, "last")[1], hid[1, 4])

    class _ToyBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.q_proj = nn.Linear(16, 16)
            self.v_proj = nn.Linear(16, 16)
            self.o_proj = nn.Linear(16, 16)

    class _ToyEnc(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = type("Cfg", (), {"num_hidden_layers": 2, "hidden_size": 16})()
            self.layers = nn.ModuleList([_ToyBlock(), _ToyBlock()])

        def forward(self, x):
            for b in self.layers:
                x = x + b.o_proj(b.q_proj(x) + b.v_proj(x))
            return x

    toy = _ToyEnc()
    assert _apply_lora_adapters(toy, r=4, alpha=8, dropout=0.05) == 6
    head_t = nn.Linear(16, 4)
    opt_t = torch.optim.AdamW(_build_llrd_param_groups(toy, head_t, base_lr=1.5e-2, head_lr=1e-2, llrd=1.0))
    x_in = torch.randn(6, 5, 16)
    qt_t = torch.tensor([[1, 1, 0, 0], [0, 0, 0, 0], [1, 1, 1, 0], [0, 0, 0, 0], [1, 0, 0, 0], [1, 1, 1, 1]], dtype=torch.float32)
    sw_t = torch.tensor([1.0, float(iclp_w), float(kr24_w), 2.5, 0.4, 1.0])
    hy_t = torch.tensor([3, 1, 4, 1, 2, 5], dtype=torch.long)
    lw_t = torch.tensor(LOSS_WEIGHTS)
    for _step in range(2):
        opt_t.zero_grad(set_to_none=True)
        loss_t = _compute_hybrid_loss(head_t(pool_hidden(toy(x_in), torch.ones(6, 5, dtype=torch.long), "last")), qt_t, sw_t, hy_t, lw_t, rank_w=0.35)
        loss_t.backward()
        assert torch.isfinite(loss_t).item()
        if _step == 0:
            opt_t.step()
    for b in toy.layers:
        for proj_name in ("q_proj", "v_proj", "o_proj"):
            m = getattr(b, proj_name)
            assert m.base.weight.grad is None
            assert m.lora_a.grad is not None and float(m.lora_a.grad.abs().sum()) > 0.0
            assert m.lora_b.grad is not None and float(m.lora_b.grad.abs().sum()) > 0.0

    print("SELF-TEST PASS", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["self_test", "worker", "gate_eval", "assemble"], required=True)
    ap.add_argument("--preset", choices=sorted(PRESETS.keys()))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--test-seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--iclp-w", type=float, default=0.25)
    ap.add_argument("--kr24-w", type=float, default=0.45)
    ap.add_argument("--deadline-epoch", type=float, default=0.0)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "self_test":
        return self_test(data_dir, out_dir, iclp_w=args.iclp_w, kr24_w=args.kr24_w)
    if args.mode == "worker":
        assert args.preset
        return run_worker(args)
    if args.mode == "gate_eval":
        assert args.preset
        return gate_eval(args.preset, data_dir, out_dir)
    if args.mode == "assemble":
        assert args.preset
        assemble_preset(args.preset, data_dir, out_dir)
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
