"""Stage 1 Dual-GPU FP16 LLM Embedding Extractor for EXP-008 (`Qwen3-Embedding-4B` & `BAAI/bge-m3`).

Extracts L2-normalized FP16 embeddings on pure-semantic `sem_text` across all 3,090 papers (Train + Test).
Guarantees native FP16 on Tesla T4 (SM 7.5), length-sorted batching for throughput, atomic NPZ writes, and
clean OOM batch-size fallback.

    python -m scripts.kaggle_extract_llm_emb --model qwen3_4b --data-dir data/interim --out-dir outputs/research
"""
from __future__ import annotations

import argparse
import gc
import os
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import pandas as pd

EMB_PRESETS = {
    "qwen3_4b": dict(
        model_name="Qwen/Qwen3-Embedding-4B",
        fallback="Qwen/Qwen3-Embedding-0.6B",
        pooling="last",
        max_len=512,
        bs=8,
        prefix="Instruct: Represent this computer science research paper for relevance classification and ranking.\nQuery: ",
        out_file="emb_exp008_qwen3_4b.npz",
    ),
    "bge_m3": dict(
        model_name="BAAI/bge-m3",
        fallback="BAAI/bge-large-en-v1.5",
        pooling="cls",
        max_len=512,
        bs=32,
        prefix="",
        out_file="emb_exp008_bge_m3.npz",
    ),
}


def free_gpu() -> None:
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _select_dtype():
    import torch

    if not torch.cuda.is_available():
        return "cpu", torch.float32, False
    major, _ = torch.cuda.get_device_capability(0)
    dtype = torch.bfloat16 if (major >= 8 and torch.cuda.is_bf16_supported()) else torch.float16
    return "cuda", dtype, True


def _load_model_with_fallback(primary: str, fallback: str, dtype):
    from transformers import AutoModel, AutoTokenizer

    for idx_try, name in enumerate((primary, fallback)):
        try:
            try:
                tok = AutoTokenizer.from_pretrained(name, trust_remote_code=False)
            except Exception:
                tok = AutoTokenizer.from_pretrained(name, use_fast=False, trust_remote_code=False)
            if tok.pad_token_id is None:
                tok.pad_token = tok.eos_token or tok.unk_token
            tok.padding_side = "right"
            try:
                model = AutoModel.from_pretrained(name, torch_dtype=dtype, attn_implementation="sdpa")
            except Exception:
                model = AutoModel.from_pretrained(name, torch_dtype=dtype)
            model.eval()
            return name, tok, model
        except Exception as exc:
            print(f"[WARN] Failed loading {name}: {exc}", flush=True)
            if idx_try == 1:
                raise
    raise RuntimeError("Unreachable")


def extract_once(model_name: str, fallback: str, texts: list[str], pooling: str, max_len: int, bs: int) -> tuple[str, np.ndarray]:
    import torch
    import torch.nn.functional as F

    device, amp_dtype, use_amp = _select_dtype()
    used_name, tok, model = _load_model_with_fallback(model_name, fallback, amp_dtype)
    model = model.to(device)
    print(f"[emb] loaded {used_name} on {device} dtype={amp_dtype} bs={bs} max_len={max_len}", flush=True)

    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    enc_ids = tok(texts, truncation=True, max_length=max_len, padding=False)["input_ids"]
    n = len(enc_ids)
    order = sorted(range(n), key=lambda i: len(enc_ids[i]))

    dim = int(getattr(model.config, "hidden_size", 0))
    out_emb = None
    with torch.inference_mode():
        for start in range(0, n, bs):
            batch_idx = order[start : start + bs]
            max_l = max(len(enc_ids[i]) for i in batch_idx)
            pad_len = max(8, ((max_l + 7) // 8) * 8)
            cur_b = len(batch_idx)
            input_ids = torch.full((cur_b, pad_len), pad_id, dtype=torch.long)
            attn_mask = torch.zeros((cur_b, pad_len), dtype=torch.long)
            for row_i, orig_i in enumerate(batch_idx):
                ids_row = enc_ids[orig_i]
                input_ids[row_i, : len(ids_row)] = torch.tensor(ids_row, dtype=torch.long)
                attn_mask[row_i, : len(ids_row)] = 1
            input_ids = input_ids.to(device, non_blocking=True)
            attn_mask = attn_mask.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                out = model(input_ids=input_ids, attention_mask=attn_mask)
                hs = out.last_hidden_state
                if pooling == "last":
                    last_pos = attn_mask.sum(dim=1).clamp(min=1) - 1
                    vec = hs[torch.arange(cur_b, device=device), last_pos]
                elif pooling == "cls":
                    vec = hs[:, 0]
                else:
                    m = attn_mask.unsqueeze(-1).type_as(hs)
                    vec = (hs * m).sum(dim=1) / m.sum(dim=1).clamp(min=1e-9)
                vec = F.normalize(vec.float(), p=2, dim=-1)
            arr = vec.cpu().to(torch.float16).numpy()
            if out_emb is None:
                dim = arr.shape[1]
                out_emb = np.zeros((n, dim), dtype=np.float16)
            for row_i, orig_i in enumerate(batch_idx):
                out_emb[orig_i] = arr[row_i]

    del model
    free_gpu()
    assert out_emb is not None and out_emb.shape[0] == n
    norms = np.linalg.norm(out_emb.astype(np.float32), axis=1)
    assert np.isfinite(out_emb).all(), "NaN/Inf detected in embeddings!"
    assert np.all((norms > 0.98) & (norms < 1.02)), f"Unexpected embedding norms: min={norms.min()}, max={norms.max()}"
    return used_name, out_emb


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(EMB_PRESETS))
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()

    cfg = dict(EMB_PRESETS[a.model])
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / cfg["out_file"]

    df = pd.read_csv(Path(a.data_dir) / "exp008_texts.csv")
    ids = df["id"].to_numpy(dtype=np.int64)
    if out_path.exists():
        try:
            cached = np.load(out_path)
            if np.array_equal(cached["id"], ids) and np.isfinite(cached["emb"]).all():
                print(f"[SKIP] {out_path.name} already complete: shape={cached['emb'].shape}", flush=True)
                return 0
        except Exception:
            pass

    prefix = cfg["prefix"]
    texts = [f"{prefix}{t}" if prefix else str(t) for t in df["sem_text"].astype(str)]
    t0 = time.time()
    bs = int(cfg["bs"])
    used_name = cfg["model_name"]
    emb = None
    while bs >= 1:
        oom = False
        try:
            used_name, emb = extract_once(
                cfg["model_name"], cfg["fallback"], texts, cfg["pooling"], int(cfg["max_len"]), bs
            )
            break
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower() and bs > 1:
                oom = True
                print(f"[OOM] {a.model} bs={bs} -> retrying bs={max(1, bs // 2)}", flush=True)
            else:
                raise
        if oom:
            free_gpu()
            bs = max(1, bs // 2)

    assert emb is not None
    tmp_path = out_path.with_suffix(".tmp.npz")
    np.savez(tmp_path, id=ids, emb=emb, model_name=np.array([used_name]))
    os.replace(tmp_path, out_path)
    print(f"[DONE] {a.model} ({used_name}) shape={emb.shape} -> {out_path.name} in {time.time() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
