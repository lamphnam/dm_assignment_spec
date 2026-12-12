"""Kaggle T4 x2 Final Boss Trainer for EXP-020:
- Stage 0: 7 Giant 4B-8B LLM Retrieval Embedding Matrices (`sem_full_text` & `joint_full_text`,
  max_len=768, pure FP16 with device_map='auto' for 7B/8B and cuda:0 for 4B)
- Stage 1: Pure-Semantic Full-Abstract Specialists (`sem_full_text`, 0% Prev/Next shortcut,
  max_len=512, 0% PL, IW iclp=0.35 / kr>=2024=0.50, Snapshot 0.35*ep3 + 0.65*ep4, gain-weighted RankNet)
- Stage 2: Dedicated `has_abs=1`-only Specialists + Decoder-only `Qwen3-Embedding-0.6B` Pure-PyTorch LoRA

CLI modes:
  --mode self_test --data-dir ... --out-dir ...
  --mode extract_emb --emb-group <qwen3_8b|e5_mistral_7b|bge_en_icl_7b|qwen3_4b> --data-dir ... --out-dir ...
  --mode worker --preset <P1..P8> --iclp-w 0.35 --kr24-w 0.50
  --mode assemble --preset <P1..P8>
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

EMB_GROUPS = {
    "qwen3_8b": {
        "model_name": "Qwen/Qwen3-Embedding-8B",
        "sharded": True,
        "max_len": 768,
        "bs": 8,
        "pooling": "last",
        "prefix": "Instruct: Given a research paper title, venue, topics, and abstract, represent it for relevance and priority ranking.\nQuery: ",
        "views": [
            ("sem_full_text", "emb20_qwen3_8b_sem.npz"),
            ("joint_full_text", "emb20_qwen3_8b_joint.npz"),
        ],
    },
    "e5_mistral_7b": {
        "model_name": "intfloat/e5-mistral-7b-instruct",
        "sharded": True,
        "max_len": 768,
        "bs": 8,
        "pooling": "last",
        "prefix": "Instruct: Given a research paper metadata and abstract, retrieve papers worth prioritizing for reading.\nQuery: ",
        "views": [
            ("sem_full_text", "emb20_e5_mistral_7b_sem.npz"),
            ("joint_full_text", "emb20_e5_mistral_7b_joint.npz"),
        ],
    },
    "bge_en_icl_7b": {
        "model_name": "BAAI/bge-en-icl",
        "sharded": True,
        "max_len": 768,
        "bs": 8,
        "pooling": "last",
        "prefix": "Instruct: Represent this computer science research paper for relevance classification and reading priority ranking.\nQuery: ",
        "views": [
            ("sem_full_text", "emb20_bge_en_icl_7b_sem.npz"),
        ],
    },
    "qwen3_4b": {
        "model_name": "Qwen/Qwen3-Embedding-4B",
        "sharded": False,
        "max_len": 768,
        "bs": 8,
        "pooling": "last",
        "prefix": "Instruct: Given a research paper title, venue, topics, and abstract, represent it for relevance and priority ranking.\nQuery: ",
        "views": [
            ("sem_full_text", "emb20_qwen3_4b_sem.npz"),
            ("joint_full_text", "emb20_qwen3_4b_joint.npz"),
        ],
    },
}

_COMMON = dict(
    max_len=512,
    epochs=4,
    snapshot_prev_w=0.35,
    grad_ckpt=True,
    head_lr=1e-3,
    llrd=0.92,
    scale=20.0,
    rank_w=0.30,
    abs1_only=False,
    use_lora=False,
)

PRESETS = {
    # Stage 1: Pure-Semantic Full-Abstract Specialists (0% Prev/Next shortcut)
    "sem20_specter2": {
        **_COMMON,
        "model_name": "allenai/specter2_base",
        "text_col": "sem_full_text",
        "prefix": "",
        "pool": "mean",
        "bs": 32,
        "accum": 1,
        "grad_ckpt": False,
        "lr": 2.5e-5,
    },
    "sem20_e5_large": {
        **_COMMON,
        "model_name": "intfloat/e5-large-v2",
        "text_col": "sem_full_text",
        "prefix": "passage: ",
        "pool": "mean",
        "bs": 16,
        "accum": 2,
        "lr": 1.5e-5,
    },
    "sem20_arctic_l_v2": {
        **_COMMON,
        "model_name": "Snowflake/snowflake-arctic-embed-l-v2.0",
        "text_col": "sem_full_text",
        "prefix": "",
        "pool": "cls",
        "bs": 8,
        "accum": 4,
        "lr": 1.2e-5,
    },
    "sem20_bge_m3": {
        **_COMMON,
        "model_name": "BAAI/bge-m3",
        "text_col": "sem_full_text",
        "prefix": "",
        "pool": "mean",
        "bs": 8,
        "accum": 4,
        "lr": 1.2e-5,
    },
    # Stage 2A: Dedicated has_abs=1-ONLY Specialists (full abstract, 0% has_abs=0 gradient dilution)
    "abs1_spec_specter2": {
        **_COMMON,
        "model_name": "allenai/specter2_base",
        "text_col": "joint_full_text",
        "prefix": "",
        "pool": "mean",
        "bs": 32,
        "accum": 1,
        "grad_ckpt": False,
        "lr": 2.5e-5,
        "abs1_only": True,
    },
    "abs1_spec_e5_large": {
        **_COMMON,
        "model_name": "intfloat/e5-large-v2",
        "text_col": "joint_full_text",
        "prefix": "passage: ",
        "pool": "mean",
        "bs": 16,
        "accum": 2,
        "lr": 1.5e-5,
        "abs1_only": True,
    },
    "abs1_spec_arctic_l_v2": {
        **_COMMON,
        "model_name": "Snowflake/snowflake-arctic-embed-l-v2.0",
        "text_col": "joint_full_text",
        "prefix": "",
        "pool": "cls",
        "bs": 8,
        "accum": 4,
        "lr": 1.2e-5,
        "abs1_only": True,
    },
    # Stage 2B: Decoder-Only Qwen3-Embedding-0.6B with Pure-PyTorch LoRA on untruncated joint_full_text
    "j20_qwen3_06b_lora": {
        **_COMMON,
        "model_name": "Qwen/Qwen3-Embedding-0.6B",
        "text_col": "joint_full_text",
        "prefix": "",
        "pool": "last",
        "bs": 16,
        "accum": 2,
        "lr": 1.5e-4,
        "head_lr": 1e-3,
        "llrd": 1.0,
        "use_lora": True,
        "lora_r": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.05,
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
        summed = (last_hidden * mask).sum(dim=1)
        denom = mask.sum(dim=1).clamp(min=1e-9)
        return summed / denom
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


# ---------------------------------------------------------------------------
# Pure-PyTorch LoRA (Zero `peft` dependency)
# ---------------------------------------------------------------------------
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
    for mod_name, mod in list(enc.named_modules()):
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


# ---------------------------------------------------------------------------
# Stage 0: Giant 4B-8B Retrieval Embeddings (FP16, device_map="auto" for 7B/8B)
# ---------------------------------------------------------------------------
def extract_emb_group(emb_group: str, data_dir: Path, out_dir: Path) -> int:
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoTokenizer

    cfg = EMB_GROUPS[emb_group]
    out_dir.mkdir(parents=True, exist_ok=True)
    pending = [(col, out_dir / fname) for col, fname in cfg["views"] if not (out_dir / fname).is_file()]
    if not pending:
        print(f"[EMB SKIP] All views for {emb_group} already exist.", flush=True)
        return 0

    df_txt = pd.read_csv(data_dir / "exp020_texts.csv")
    assert len(df_txt) == 3090, f"Expected 3090 rows, got {len(df_txt)}"
    ids_all = df_txt["id"].to_numpy(np.int64)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    t0 = time.time()
    try:
        tok = AutoTokenizer.from_pretrained(cfg["model_name"], trust_remote_code=False)
    except Exception:
        tok = AutoTokenizer.from_pretrained(cfg["model_name"], use_fast=False, trust_remote_code=False)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token or tok.unk_token
    tok.padding_side = "right"
    pad_id = int(tok.pad_token_id)

    load_kw: dict = {"torch_dtype": dtype, "trust_remote_code": False}
    if device == "cuda" and cfg["sharded"] and torch.cuda.device_count() >= 2:
        load_kw["device_map"] = "auto"
        load_kw["max_memory"] = {0: "12GiB", 1: "12GiB", "cpu": "12GiB"}
        load_kw["low_cpu_mem_usage"] = True
    elif device == "cuda":
        load_kw["low_cpu_mem_usage"] = True

    try:
        model = AutoModel.from_pretrained(cfg["model_name"], attn_implementation="sdpa", **load_kw)
    except Exception:
        model = AutoModel.from_pretrained(cfg["model_name"], **load_kw)
    if "device_map" not in load_kw:
        model = model.to(device)
    model.eval()
    inp_device = str(next(model.parameters()).device) if device == "cuda" else "cpu"
    if inp_device == "meta":
        inp_device = "cuda:0"

    for text_col, out_path in pending:
        tv = time.time()
        texts = [f"{cfg['prefix']}{t}" if cfg["prefix"] else str(t) for t in df_txt[text_col].astype(str)]
        enc_ids = _tokenize_for_pool(tok, texts, int(cfg["max_len"]), str(cfg["pooling"]))
        order = np.argsort([len(x) for x in enc_ids], kind="mergesort")
        embs_sorted = []
        idx = 0
        bs = int(cfg["bs"])

        while idx < len(order):
            cur_bs = min(bs, len(order) - idx)
            chunk = order[idx : idx + cur_bs]
            inp = _collate_batch([enc_ids[int(i)] for i in chunk], pad_id, inp_device)
            try:
                with torch.inference_mode():
                    out = model(**inp)
                    pooled = pool_hidden(out.last_hidden_state, inp["attention_mask"], str(cfg["pooling"])).float()
                    normed = F.normalize(pooled, dim=-1).half().cpu().numpy()
                embs_sorted.append(normed)
                idx += cur_bs
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower() and cur_bs > 1:
                    del inp
                    free_gpu()
                    bs = max(1, cur_bs // 2)
                    print(f"  [EMB OOM] {emb_group}/{text_col}: bs -> {bs}", flush=True)
                    continue
                raise

        E_sorted = np.vstack(embs_sorted)
        E_all = np.empty_like(E_sorted)
        E_all[order] = E_sorted
        assert np.isfinite(E_all).all() and E_all.shape[0] == 3090

        tmp_npz = out_path.with_suffix(".tmp.npz")
        np.savez(
            tmp_npz,
            id=ids_all,
            emb=E_all,
            model_name=np.array([cfg["model_name"]]),
            text_col=np.array([text_col]),
        )
        os.replace(tmp_npz, out_path)
        print(
            f"[EMB DONE] {out_path.name} shape={E_all.shape} ({text_col}) in {time.time() - tv:.1f}s",
            flush=True,
        )

    del model, tok
    free_gpu()
    print(f"[EMB GROUP COMPLETE] {emb_group} total {time.time() - t0:.1f}s", flush=True)
    return 0


# ---------------------------------------------------------------------------
# Stage 1 & 2: Fine-Tuned Encoders + Pure-PyTorch Qwen3-0.6B LoRA
# ---------------------------------------------------------------------------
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
        _apply_lora_adapters(
            enc,
            r=int(cfg["lora_r"]),
            alpha=int(cfg["lora_alpha"]),
            dropout=float(cfg["lora_dropout"]),
        )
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
    amp_dtype, use_amp, use_scaler = _select_amp(device, force_fp32=force_fp32)

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(False)

    tok, enc = _load_encoder_and_tok(cfg, device, force_fp32=force_fp32)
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

    q_last = _predict_probs(
        enc, head, pr_ids, pr_order, pad_id, device, amp_dtype, use_amp, pool_mode, scale, eval_bs=32
    )
    q_all = _blend_snapshot(q_prev, q_last, snap_w)
    assert np.isfinite(q_all).all(), f"Non-finite predictions detected for {cfg['model_name']}!"
    del opt, sch, scaler, enc, head, msd_drops, tok, qt_t, sw_t, hy_t, lw, trainable_params
    free_gpu()
    return q_all


def train_and_predict(cfg: dict, force_fp32: bool = False, **kwargs) -> tuple[np.ndarray, int, str]:
    import torch

    cur_cfg = dict(cfg)
    cur_bs = int(cur_cfg["bs"])
    cur_accum = int(cur_cfg["accum"])
    cur_ckpt = bool(cur_cfg["grad_ckpt"])
    cur_lr = float(cur_cfg["lr"])

    for _ in range(3):
        try:
            q_out = _train_predict_once(
                cur_cfg,
                bs=cur_bs,
                accum=cur_accum,
                grad_ckpt=cur_ckpt,
                lr=cur_lr,
                force_fp32=force_fp32,
                **kwargs,
            )
            return q_out, cur_bs, cur_cfg["model_name"]
        except torch.cuda.OutOfMemoryError as exc:
            free_gpu()
            if cur_ckpt and cur_bs <= 4:
                raise RuntimeError(f"CUDA OOM even at bs={cur_bs}, grad_ckpt=True: {exc}")
            new_bs = max(4, cur_bs // 2)
            cur_accum = max(1, (cur_bs * cur_accum) // new_bs)
            cur_bs = new_bs
            cur_ckpt = True
            print(f"  [OOM FALLBACK] Retrying with bs={cur_bs}, accum={cur_accum}, grad_ckpt=True", flush=True)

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


def _fmt_texts(df_sub: pd.DataFrame, text_col: str, prefix: str) -> list[str]:
    col = df_sub[text_col].astype(str).tolist()
    return [f"{prefix}{t}" if prefix else t for t in col]


def _train_sample_weights(f_sub: pd.DataFrame, iclp_w: float, kr24_w: float) -> np.ndarray:
    w = np.ones(len(f_sub), dtype=np.float32)
    venues = f_sub["venue"].astype(str).to_numpy()
    years = f_sub["year"].to_numpy(int)
    w[venues == "iclp"] = float(iclp_w)
    w[(venues == "kr") & (years >= 2024)] = float(kr24_w)
    return w


def _filter_train_df(f_sub: pd.DataFrame, abs1_only: bool) -> pd.DataFrame:
    if abs1_only:
        sub = f_sub[f_sub["has_abs"].to_numpy(int) == 1].copy()
        assert len(sub) > 100 and (sub["has_abs"].to_numpy(int) == 1).all()
        return sub
    return f_sub


def run_worker(args) -> int:
    cfg = dict(PRESETS[args.preset])
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)

    if (out_dir / f"{args.preset}_skip.txt").exists():
        print(f"[SKIP] {args.preset}: {args.preset}_skip.txt present.", flush=True)
        return 0

    force_fp32 = False
    if (out_dir / f"{args.preset}_fp32.txt").exists():
        force_fp32 = True
        print(f"[INFO] {args.preset} running in fp32 ({args.preset}_fp32.txt present).", flush=True)

    folds_dir = out_dir / "folds"
    locks_dir = out_dir / "locks"
    folds_dir.mkdir(parents=True, exist_ok=True)
    locks_dir.mkdir(parents=True, exist_ok=True)

    df_txt = pd.read_csv(data_dir / "exp020_texts.csv")
    df_folds = pd.read_csv(data_dir / "folds_15.csv")
    tr_df = df_txt[df_txt["split"] == "train"].copy().set_index("id")
    te_df = df_txt[df_txt["split"] == "test"].sort_values("orig_pos").reset_index(drop=True)
    all_tr_ids = sorted(tr_df.index.astype(int).tolist())
    te_texts = _fmt_texts(te_df, cfg["text_col"], cfg["prefix"])
    abs1_only = bool(cfg.get("abs1_only", False))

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
                sample_w = _train_sample_weights(f_sub, iclp_w=args.iclp_w, kr24_w=args.kr24_w)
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
                ha_v = v_scored["has_abs"].to_numpy(int) == 1
                abs1_auc = float(roc_auc_score(yb_v[ha_v], q_val[ha_v, 0]))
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
                    f"(bs={used_bs}, fp32={force_fp32}, n_tr={len(f_sub)}) AUC={fold_auc:.4f} abs1={abs1_auc:.4f}",
                    flush=True,
                )
            else:
                f_sub = _filter_train_df(tr_df.loc[all_tr_ids], abs1_only=abs1_only)
                train_texts = _fmt_texts(f_sub, cfg["text_col"], cfg["prefix"])
                y_tr = f_sub["label"].to_numpy(int)
                q_targets = np.column_stack([(y_tr >= thr).astype(np.float32) for thr in (2, 3, 4, 5)])
                sample_w = _train_sample_weights(f_sub, iclp_w=args.iclp_w, kr24_w=args.kr24_w)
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
                    f"(bs={used_bs}, fp32={force_fp32}, n_tr={len(f_sub)}) mean_pb={q_te[:, 0].mean():.3f}",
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
    df_txt = pd.read_csv(data_dir / "exp020_texts.csv")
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

    te_pb_abs1 = float("nan")
    te_pb_abs0 = float("nan")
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

    oof_pb_abs1 = float(pb[ha].mean())
    oof_pb_abs0 = float(pb[~ha].mean())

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
        "abs1_only": bool(PRESETS[preset].get("abs1_only", False)),
        "use_lora": bool(PRESETS[preset].get("use_lora", False)),
        "aucs": {k: round(v, 4) for k, v in aucs.items()},
        "fixed_t55": round(cv_t55, 5),
        "n_test_seeds": len(test_parts),
        "oof_pb_abs1": round(oof_pb_abs1, 4),
        "oof_pb_abs0": round(oof_pb_abs0, 4),
        "te_pb_abs1": round(te_pb_abs1, 4) if np.isfinite(te_pb_abs1) else None,
        "te_pb_abs0": round(te_pb_abs0, 4) if np.isfinite(te_pb_abs0) else None,
    }
    (out_dir / f"{preset}_summary.json").write_text(json.dumps(summ, indent=2), encoding="utf-8", newline="\n")
    print(
        f"[ASSEMBLE] {preset:21s} | AUC={aucs['all']:.4f} "
        f"(abs1={aucs['has_abs_1']:.4f}, abs0={aucs['has_abs_0']:.4f}, "
        f"lics={aucs['lics']:.4f}, cav={aucs['cav']:.4f}, kr={aucs['kr']:.4f}, lpnmr={aucs['lpnmr']:.4f}) "
        f"| T55={cv_t55:.5f} | pb(a1/a0) oof={oof_pb_abs1:.3f}/{oof_pb_abs0:.3f} te={te_pb_abs1:.3f}/{te_pb_abs0:.3f}",
        flush=True,
    )
    return summ


def _gpu_smoke_qwen_lora(out_dir: Path, iclp_w: float, kr24_w: float) -> None:
    filler_abs = " ".join(["formal verification model checking satisfiability solver proof synthesis"] * 30)
    smoke_cfg = {**PRESETS["j20_qwen3_06b_lora"], "epochs": 1, "bs": 4, "accum": 1, "grad_ckpt": True}
    smoke_kwargs = dict(
        train_texts=[
            f"Venue: cav (2024) | Pos: p1/10 | Source: s2 | Abs: yes\nTitle: SAT Solving for Hardware.\nAuthors: Alice\nTopics: Verification\nNeighbors: prev=\"START\" | next=\"SMT\"\nAbstract: {filler_abs}",
            "Venue: iclp (2025) | Pos: p2/10 | Source: s2 | Abs: no\nTitle: Answer Set Programming.\nAuthors: Carol\nTopics: Logic Programming\nNeighbors: prev=\"ASP\" | next=\"END\"",
            f"Venue: lics (2022) | Pos: p3/10 | Source: s2 | Abs: yes\nTitle: Parity Games.\nAuthors: Dave\nTopics: Automata; Logic\nNeighbors: prev=\"Games\" | next=\"Logics\"\nAbstract: {filler_abs}",
            "Venue: kr (2024) | Pos: p4/10 | Source: s2 | Abs: no\nTitle: Description Logics.\nAuthors: Eve\nTopics: KR\nNeighbors: prev=\"DL\" | next=\"KR\"",
        ],
        q_targets_np=np.array([[1, 1, 0, 0], [0, 0, 0, 0], [1, 1, 1, 0], [0, 0, 0, 0]], dtype=np.float32),
        sample_w_np=np.array([1.0, float(iclp_w), 1.0, float(kr24_w)], dtype=np.float32),
        hard_y_np=np.array([3, 1, 4, 1], dtype=torch.int64) if False else np.array([3, 1, 4, 1], dtype=np.int64),
        pred_texts=[
            f"Venue: lics (2021) | Pos: p1/10 | Source: doi | Abs: yes\nTitle: Symbolic Synthesis.\nAuthors: Frank\nTopics: Synthesis\nNeighbors: prev=\"A\" | next=\"B\"\nAbstract: {filler_abs}",
            "Venue: cav (2020) | Pos: p5/10 | Source: doi | Abs: no\nTitle: Reachability Analysis.\nAuthors: Grace\nTopics: Verification\nNeighbors: prev=\"C\" | next=\"D\"",
        ],
        seed=0,
        bs=4,
        accum=1,
        grad_ckpt=True,
        lr=float(smoke_cfg["lr"]),
    )
    fp32_flag = out_dir / "j20_qwen3_06b_lora_fp32.txt"
    skip_flag = out_dir / "j20_qwen3_06b_lora_skip.txt"
    try:
        q_sm = _train_predict_once(smoke_cfg, force_fp32=False, **smoke_kwargs)
        assert np.isfinite(q_sm).all() and float(q_sm.std()) > 1e-5, f"Degenerate fp16 LoRA std={q_sm.std()}"
        print("j20_qwen3_06b_lora (Qwen/Qwen3-Embedding-0.6B) max_len=512 fp16 LoRA GPU smoke test PASSED!", flush=True)
    except Exception as exc_fp16:
        print(f"[SMOKE WARN] j20_qwen3_06b_lora fp16 failed ({exc_fp16}); retrying fp32...", flush=True)
        free_gpu()
        try:
            q_sm32 = _train_predict_once(smoke_cfg, force_fp32=True, **smoke_kwargs)
            assert np.isfinite(q_sm32).all() and float(q_sm32.std()) > 1e-5, f"Degenerate fp32 LoRA std={q_sm32.std()}"
            fp32_flag.write_text(str(exc_fp16), encoding="utf-8", newline="\n")
            print("j20_qwen3_06b_lora fp32 LoRA GPU smoke test PASSED! Marked fp32 flag.", flush=True)
        except Exception as exc_fp32:
            skip_flag.write_text(f"fp16={exc_fp16}\nfp32={exc_fp32}\n", encoding="utf-8", newline="\n")
            print(f"[SMOKE WARN] j20_qwen3_06b_lora fp32 failed ({exc_fp32}); marked skip.", flush=True)
    free_gpu()


def self_test(data_dir: Path, out_dir: Path, iclp_w: float = 0.35, kr24_w: float = 0.50) -> int:
    import tempfile
    import torch
    import torch.nn as nn

    sys.path.insert(0, str(ROOT / "tools"))
    import score as score_mod

    assert score_mod.selftest() == 0
    df_txt = pd.read_csv(data_dir / "exp020_texts.csv")
    df_folds = pd.read_csv(data_dir / "folds_15.csv")
    assert len(df_txt) == 3090 and len(df_folds) == 7482
    ha1 = df_txt["has_abs"].to_numpy(int) == 1
    assert int(ha1.sum()) == 2203 and int((~ha1).sum()) == 887

    for col, forbid_nb in (("sem_full_text", True), ("joint_full_text", False)):
        assert col in df_txt.columns and df_txt[col].notna().all()
        assert (df_txt[col].astype(str).str.len() > 25).all()
        l1 = df_txt[col].astype(str).map(lambda s: s.splitlines()[0])
        assert l1[ha1].str.endswith(" | Abs: yes").all()
        assert l1[~ha1].str.endswith(" | Abs: no").all()
        assert df_txt.loc[ha1, col].astype(str).str.contains("\nAbstract:", regex=False).all()
        assert (~df_txt.loc[~ha1, col].astype(str).str.contains("\nAbstract:", regex=False)).all()
        assert (~df_txt[col].astype(str).str.contains("TLDR:", regex=False)).all()
        if forbid_nb:
            assert (~df_txt[col].astype(str).str.contains("Neighbors:", regex=False)).all()

    te_pos = df_txt.loc[df_txt["split"] == "test", "orig_pos"].to_numpy(int)
    assert np.array_equal(np.sort(te_pos), np.arange(596))

    tr_sub = df_txt[df_txt["split"] == "train"]
    assert int((tr_sub["venue"] == "iclp").sum()) == 456
    assert int(((tr_sub["venue"] == "kr") & (tr_sub["year"] >= 2024)).sum()) == 187

    f_abs1 = _filter_train_df(tr_sub, abs1_only=True)
    assert len(f_abs1) < len(tr_sub) and (f_abs1["has_abs"].to_numpy(int) == 1).all()

    w_tr = _train_sample_weights(tr_sub, iclp_w=iclp_w, kr24_w=kr24_w)
    assert np.isclose(w_tr[tr_sub["venue"] == "iclp"], iclp_w).all()
    assert np.isclose(w_tr[(tr_sub["venue"] == "kr") & (tr_sub["year"] >= 2024)], kr24_w).all()
    assert np.isclose(w_tr[(tr_sub["venue"] == "cav")], 1.0).all()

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

    # Pure-PyTorch LoRALinear gradient flow check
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
    n_rep = _apply_lora_adapters(toy, r=4, alpha=8, dropout=0.05)
    assert n_rep == 6
    head_t = nn.Linear(16, 4)
    pg = _build_llrd_param_groups(toy, head_t, base_lr=1.5e-2, head_lr=1e-2, llrd=1.0)
    assert len(pg) == 2
    opt_t = torch.optim.AdamW(pg)
    x_in = torch.randn(6, 5, 16)
    qt_t = torch.tensor([[1, 1, 0, 0], [0, 0, 0, 0], [1, 1, 1, 0], [0, 0, 0, 0], [1, 0, 0, 0], [1, 1, 1, 1]], dtype=torch.float32)
    sw_t = torch.tensor([1.0, float(iclp_w), float(kr24_w), 1.0, 1.0, 1.0])
    hy_t = torch.tensor([3, 1, 4, 1, 2, 5], dtype=torch.long)
    lw_t = torch.tensor(LOSS_WEIGHTS)
    for _step in range(2):
        opt_t.zero_grad(set_to_none=True)
        pooled_t = pool_hidden(toy(x_in), torch.ones(6, 5, dtype=torch.long), "last")
        logits_t = head_t(pooled_t)
        loss_t = _compute_hybrid_loss(logits_t, qt_t, sw_t, hy_t, lw_t, rank_w=0.30)
        loss_t.backward()
        assert torch.isfinite(loss_t).item()
        if _step == 0:
            opt_t.step()
    for b in toy.layers:
        for proj_name in ("q_proj", "v_proj", "o_proj"):
            m = getattr(b, proj_name)
            assert m.base.weight.grad is None, "Base weight should stay frozen"
            assert m.lora_a.grad is not None and float(m.lora_a.grad.abs().sum()) > 0.0, "LoRA A missing grad"
            assert m.lora_b.grad is not None and float(m.lora_b.grad.abs().sum()) > 0.0, "LoRA B missing grad"

    out_dir.mkdir(parents=True, exist_ok=True)
    if torch.cuda.is_available():
        from transformers import AutoConfig

        for gname, gcfg in EMB_GROUPS.items():
            ac = AutoConfig.from_pretrained(gcfg["model_name"], trust_remote_code=False)
            print(f"[CFG OK] {gname}: {gcfg['model_name']} hidden={getattr(ac, 'hidden_size', '?')}", flush=True)
        _gpu_smoke_qwen_lora(out_dir, iclp_w=iclp_w, kr24_w=kr24_w)

    print("SELF-TEST PASS", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["self_test", "extract_emb", "worker", "assemble"])
    ap.add_argument("--emb-group", choices=sorted(EMB_GROUPS), default="qwen3_8b")
    ap.add_argument("--preset", choices=sorted(PRESETS), default="sem20_specter2")
    ap.add_argument("--data-dir", default="data/interim")
    ap.add_argument("--out-dir", default="/kaggle/working/exp020_outputs")
    ap.add_argument("--iclp-w", type=float, default=0.35)
    ap.add_argument("--kr24-w", type=float, default=0.50)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--test-seeds", type=int, nargs="*", default=[0, 1, 2])
    ap.add_argument("--deadline-epoch", type=float, default=0.0)
    a = ap.parse_args()

    if a.mode == "self_test":
        return self_test(Path(a.data_dir), Path(a.out_dir), iclp_w=a.iclp_w, kr24_w=a.kr24_w)
    if a.mode == "extract_emb":
        return extract_emb_group(a.emb_group, Path(a.data_dir), Path(a.out_dir))
    if a.mode == "worker":
        return run_worker(a)
    if a.mode == "assemble":
        assemble_preset(a.preset, Path(a.data_dir), Path(a.out_dir))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
