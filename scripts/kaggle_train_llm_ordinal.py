"""Dynamic-Queue Dual-GPU LLM 4-Head Ordinal Fine-Tuner for EXP-008 (`Qwen2.5-3B FP16 LoRA` & `Qwen2.5-7B 4-bit QLoRA`).

Designed for unattended overnight execution on Kaggle `GPU T4 x2`:
  - Loads base model ONCE per GPU worker process (skips `lm_head` via `AutoModel` to save ~1.5-2.2 GB VRAM).
  - Atomic `os.O_EXCL` file-lock job queue across GPU0 & GPU1 (18 jobs/model: 15 CV folds + 3 test seeds -> 0% GPU idle).
  - Resets LoRA A/B weights in-place between jobs with strict assertion (`max(|lora_B|) == 0`).
  - Tesla T4 (SM 7.5) safe precision: `major >= 8` guard forces native FP16 + FP32 trainable adapters + `GradScaler`.
  - Clean post-except OOM fallback (`bs -> max(1, bs // 2)`, `accum` doubled) + soft wall-clock `--deadline-epoch`.
  - 100% CSV / NPZ / JSON exchange; Test NPZ strictly preserves `orig_pos` (`Test.csv` row order).

    python -m scripts.kaggle_train_llm_ordinal --preset qwen3b_joint --mode worker --data-dir data/interim --out-dir outputs/research --seeds 0 1 2 --test-seeds 0 1 2
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

LOSS_WEIGHTS = (1.5, 1.0, 1.0, 1.0)

LLM_PRESETS = {
    "qwen3b_joint": dict(
        model_name="Qwen/Qwen2.5-3B-Instruct",
        text_col="joint_text",
        load_in_4bit=False,
        max_len=448,
        epochs=3,
        bs=4,
        accum=4,
        lr=1.5e-4,
        head_lr=1e-3,
        lora_r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"),
    ),
    "qwen7b_sem": dict(
        model_name="Qwen/Qwen2.5-7B-Instruct",
        text_col="sem_text",
        load_in_4bit=True,
        max_len=384,
        epochs=3,
        bs=4,
        accum=4,
        lr=1.2e-4,
        head_lr=1e-3,
        lora_r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"),
    ),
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


def _load_tokenizer(model_name: str):
    from transformers import AutoTokenizer

    try:
        tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=False)
    except Exception:
        tok = AutoTokenizer.from_pretrained(model_name, use_fast=False, trust_remote_code=False)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token or tok.unk_token
    tok.padding_side = "right"
    return tok


def _load_peft_backbone(cfg: dict, device: str, amp_dtype):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModel

    load_kwargs: dict = {
        "trust_remote_code": False,
        "torch_dtype": amp_dtype,
    }
    try:
        load_kwargs["attn_implementation"] = "sdpa"
    except Exception:
        pass

    if cfg["load_in_4bit"] and device == "cuda":
        from transformers import BitsAndBytesConfig

        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=amp_dtype,
        )
        load_kwargs["device_map"] = {"": 0}
        load_kwargs["low_cpu_mem_usage"] = True

    try:
        base = AutoModel.from_pretrained(cfg["model_name"], **load_kwargs)
    except Exception:
        load_kwargs.pop("attn_implementation", None)
        base = AutoModel.from_pretrained(cfg["model_name"], **load_kwargs)

    if not (cfg["load_in_4bit"] and device == "cuda"):
        base = base.to(device)

    base.config.use_cache = False
    try:
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    except TypeError:
        base.gradient_checkpointing_enable()

    if hasattr(base, "enable_input_require_grads"):
        base.enable_input_require_grads()
    else:
        def _make_inputs_require_grad(module, inp, out):
            if hasattr(out, "requires_grad_"):
                out.requires_grad_(True)
        base.get_input_embeddings().register_forward_hook(_make_inputs_require_grad)

    lora_cfg = LoraConfig(
        r=int(cfg["lora_r"]),
        lora_alpha=int(cfg["lora_alpha"]),
        lora_dropout=float(cfg["lora_dropout"]),
        bias="none",
        target_modules=list(cfg["target_modules"]),
    )
    peft_model = get_peft_model(base, lora_cfg)

    for name, p in peft_model.named_parameters():
        if p.requires_grad:
            p.data = p.data.float()
    assert all(p.dtype == torch.float32 for p in peft_model.parameters() if p.requires_grad), (
        "All trainable LoRA parameters must be FP32 for GradScaler!"
    )
    return peft_model


def reset_lora_weights_(peft_model, seed: int) -> tuple[int, int]:
    """Reset LoRA A/B weights in-place between fold jobs (zero cross-fold leakage)."""
    import torch

    torch.manual_seed(seed)
    n_a, n_b = 0, 0
    max_abs_b = 0.0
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
                max_abs_b = max(max_abs_b, float(p.abs().max().item()))
    assert n_a > 0 and n_b > 0 and max_abs_b == 0.0, f"LoRA reset failed: n_a={n_a}, n_b={n_b}, max_b={max_abs_b}"
    return n_a, n_b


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


def _train_and_predict_job(
    peft_model,
    device: str,
    amp_dtype,
    use_amp: bool,
    use_scaler: bool,
    pad_id: int,
    tr_ids: list[list[int]],
    y: np.ndarray,
    pr_ids: list[list[int]],
    cfg: dict,
    seed: int,
    bs: int,
    accum: int,
) -> np.ndarray:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from transformers import get_cosine_schedule_with_warmup

    peft_model.zero_grad(set_to_none=True)
    reset_lora_weights_(peft_model, seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)

    hidden_size = int(peft_model.config.hidden_size)
    head = nn.Sequential(nn.Dropout(0.1), nn.Linear(hidden_size, 4)).float().to(device)
    nn.init.normal_(head[1].weight, std=0.02)
    nn.init.zeros_(head[1].bias)

    lora_params = [p for p in peft_model.parameters() if p.requires_grad]
    head_params = list(head.parameters())

    def _pool_last(last_hidden, attention_mask):
        idx = attention_mask.sum(dim=1).clamp(min=1) - 1
        b_idx = torch.arange(last_hidden.size(0), device=last_hidden.device)
        return last_hidden[b_idx, idx].float()

    tr_lens = np.array([len(x) for x in tr_ids], dtype=np.float32)
    epochs = int(cfg["epochs"])
    n_steps = max(1, math.ceil(len(tr_ids) / bs))
    total_opt_steps = max(1, math.ceil(epochs * n_steps / accum))

    opt = torch.optim.AdamW(
        [
            {"params": lora_params, "lr": float(cfg["lr"]), "weight_decay": 0.01},
            {"params": head_params, "lr": float(cfg["head_lr"]), "weight_decay": 0.0},
        ]
    )
    sched = get_cosine_schedule_with_warmup(opt, max(1, int(0.10 * total_opt_steps)), total_opt_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    yb = torch.tensor(np.stack([(y >= k).astype(np.float32) for k in (2, 3, 4, 5)], axis=1), device=device)
    w_loss = torch.tensor(LOSS_WEIGHTS, device=device)

    peft_model.train()
    head.train()
    opt.zero_grad(set_to_none=True)
    global_step = 0

    for _ep in range(epochs):
        noisy_lens = tr_lens + rng.uniform(-16.0, 16.0, size=len(tr_lens))
        order = np.argsort(noisy_lens)
        batches = [order[i : i + bs] for i in range(0, len(order), bs)]
        rng.shuffle(batches)
        for bi, b_idx in enumerate(batches):
            bt = _collate_batch([tr_ids[int(j)] for j in b_idx], pad_id, device)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                out = peft_model(input_ids=bt["input_ids"], attention_mask=bt["attention_mask"], use_cache=False)
                hs = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
                pooled = _pool_last(hs, bt["attention_mask"])
                logits = head(pooled)
                loss_mat = F.binary_cross_entropy_with_logits(logits, yb[b_idx], reduction="none")
                loss = ((loss_mat * w_loss).mean() / accum)

            if use_scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            if (bi + 1) % accum == 0 or bi == len(batches) - 1:
                if use_scaler:
                    scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(lora_params + head_params, 1.0)
                if use_scaler:
                    scaler.step(opt)
                    scaler.update()
                else:
                    opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                global_step += 1

    # Length-sorted inference, restore exact pred row order
    peft_model.eval()
    head.eval()
    pred_bs = max(bs * 2, 8)
    n_pr = len(pr_ids)
    pr_order = sorted(range(n_pr), key=lambda i: len(pr_ids[i]))
    q_probs = np.zeros((n_pr, 4), dtype=np.float64)
    with torch.inference_mode():
        for i in range(0, n_pr, pred_bs):
            b_pos = pr_order[i : i + pred_bs]
            bt = _collate_batch([pr_ids[j] for j in b_pos], pad_id, device)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                out = peft_model(input_ids=bt["input_ids"], attention_mask=bt["attention_mask"], use_cache=False)
                hs = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
                pooled = _pool_last(hs, bt["attention_mask"])
                probs = torch.sigmoid(head(pooled)).float().cpu().numpy()
            for r_i, orig_j in enumerate(b_pos):
                q_probs[orig_j] = probs[r_i]

    del head, opt, sched, scaler, yb, w_loss
    assert np.isfinite(q_probs).all(), "Non-finite ordinal predictions detected!"
    return q_probs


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


def run_worker(args) -> int:
    import torch

    cfg = dict(LLM_PRESETS[args.preset])
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    folds_dir = out_dir / "folds"
    locks_dir = out_dir / "locks"
    folds_dir.mkdir(parents=True, exist_ok=True)
    locks_dir.mkdir(parents=True, exist_ok=True)

    df_txt = pd.read_csv(data_dir / "exp008_texts.csv")
    df_folds = pd.read_csv(data_dir / "folds_15.csv")

    tr_df = df_txt[df_txt["split"] == "train"].copy().set_index("id")
    te_df = df_txt[df_txt["split"] == "test"].sort_values("orig_pos").reset_index(drop=True)
    all_tr_ids = sorted(tr_df.index.astype(int).tolist())

    # Build ordered job queue
    jobs: list[dict] = []
    for s in args.seeds:
        for k in range(5):
            jobs.append({"kind": "fold", "seed": int(s), "fold": int(k)})
    for ts in args.test_seeds:
        jobs.append({"kind": "test", "seed": int(ts)})

    def _job_done(j: dict) -> bool:
        if j["kind"] == "fold":
            p = folds_dir / f"exp008_{args.preset}_s{j['seed']}_f{j['fold']}.csv"
        else:
            p = folds_dir / f"exp008_{args.preset}_test_s{j['seed']}.npy"
        return p.is_file() and p.stat().st_size > 0

    if all(_job_done(j) for j in jobs):
        print(f"[{args.preset}] All {len(jobs)} jobs already complete; skipping model load.", flush=True)
        return 0

    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp_dtype, use_amp, use_scaler = _select_amp(device)
    tok = _load_tokenizer(cfg["model_name"])
    pad_id = int(tok.pad_token_id)
    max_len = int(cfg["max_len"])
    text_col = cfg["text_col"]

    # Pre-tokenize once per worker process
    tr_tok_map = {
        pid: tok(str(tr_df.loc[pid, text_col]), truncation=True, max_length=max_len, padding=False)["input_ids"]
        for pid in all_tr_ids
    }
    te_tok_list = tok(te_df[text_col].astype(str).tolist(), truncation=True, max_length=max_len, padding=False)["input_ids"]

    t_load = time.time()
    peft_model = _load_peft_backbone(cfg, device, amp_dtype)
    print(
        f"[{args.preset}] Backbone loaded ONCE in {time.time() - t_load:.1f}s | device={device} "
        f"4bit={cfg['load_in_4bit']} amp_dtype={amp_dtype} scaler={use_scaler} hidden={peft_model.config.hidden_size}",
        flush=True,
    )

    try:
        for j in jobs:
            if _job_done(j):
                continue
            if args.deadline_epoch > 0 and time.time() >= args.deadline_epoch:
                print(f"[{args.preset}] Reached soft deadline; exiting cleanly after completed jobs.", flush=True)
                break

            tag = f"s{j['seed']}_f{j['fold']}" if j["kind"] == "fold" else f"test_s{j['seed']}"
            lock_path = locks_dir / f"{args.preset}_{tag}.lock"
            if not _atomic_try_claim(lock_path):
                continue

            try:
                if _job_done(j):
                    continue
                tj = time.time()
                if j["kind"] == "fold":
                    s, k = j["seed"], j["fold"]
                    f_sub = df_folds[df_folds["seed"] == s]
                    va_all = set(f_sub.loc[f_sub["fold"] == k, "id"].to_numpy(int))
                    fit_ids = [pid for pid in all_tr_ids if pid not in va_all]
                    va_ids = [pid for pid in all_tr_ids if pid in va_all and str(tr_df.loc[pid, "venue"]) != "iclp"]
                    tr_x = [tr_tok_map[pid] for pid in fit_ids]
                    va_x = [tr_tok_map[pid] for pid in va_ids]
                    y_fit = tr_df.loc[fit_ids, "label"].to_numpy(int)
                    y_va = tr_df.loc[va_ids, "label"].to_numpy(int)
                    job_seed = 1000 * s + k
                else:
                    ts = j["seed"]
                    tr_x = [tr_tok_map[pid] for pid in all_tr_ids]
                    va_x = te_tok_list
                    y_fit = tr_df.loc[all_tr_ids, "label"].to_numpy(int)
                    job_seed = 5000 + ts

                bs_cur, accum_cur = int(cfg["bs"]), int(cfg["accum"])
                q_probs = None
                while bs_cur >= 1:
                    oom = False
                    try:
                        q_probs = _train_and_predict_job(
                            peft_model, device, amp_dtype, use_amp, use_scaler, pad_id,
                            tr_x, y_fit, va_x, cfg, job_seed, bs_cur, accum_cur,
                        )
                        break
                    except RuntimeError as exc:
                        if "out of memory" in str(exc).lower() and bs_cur > 1:
                            oom = True
                            print(f"[{args.preset}] OOM on {tag} at bs={bs_cur}; retrying bs={max(1, bs_cur // 2)}", flush=True)
                        else:
                            raise
                    if oom:
                        free_gpu()
                        bs_cur = max(1, bs_cur // 2)
                        accum_cur = max(1, (int(cfg["bs"]) * int(cfg["accum"])) // bs_cur)

                assert q_probs is not None
                if j["kind"] == "fold":
                    out_p = folds_dir / f"exp008_{args.preset}_s{s}_f{k}.csv"
                    tmp_p = out_p.with_suffix(".csv.tmp")
                    df_out = pd.DataFrame({
                        "seed": s,
                        "fold": k,
                        "id": va_ids,
                        "label": y_va,
                        "venue": tr_df.loc[va_ids, "venue"].to_numpy(),
                        "pb": q_probs[:, 0],
                        "eg": q_probs.mean(axis=1),
                        "q2": q_probs[:, 0],
                        "q3": q_probs[:, 1],
                        "q4": q_probs[:, 2],
                        "q5": q_probs[:, 3],
                    })
                    df_out.to_csv(tmp_p, index=False)
                    os.replace(tmp_p, out_p)
                    auc = roc_auc_score((y_va > 1).astype(int), q_probs[:, 0])
                    print(f"  [DONE] {args.preset} {tag} in {time.time() - tj:.1f}s (bs={bs_cur}) AUC={auc:.4f} -> {out_p.name}", flush=True)
                else:
                    out_p = folds_dir / f"exp008_{args.preset}_test_s{ts}.npy"
                    tmp_p = out_p.with_name(out_p.name + ".tmp.npy")
                    np.save(tmp_p, q_probs)
                    os.replace(tmp_p, out_p)
                    print(f"  [DONE] {args.preset} {tag} in {time.time() - tj:.1f}s (bs={bs_cur}) mean_pb={q_probs[:, 0].mean():.3f} -> {out_p.name}", flush=True)

                free_gpu()
            finally:
                lock_path.unlink(missing_ok=True)
    finally:
        del peft_model
        free_gpu()
    return 0


def _venue_aucs(df: pd.DataFrame) -> dict[str, float]:
    yb = (df["label"] > 1).to_numpy(int)
    pb = df["pb"].to_numpy(float)
    out = {"all": float(roc_auc_score(yb, pb))}
    for v in ("cav", "kr", "lics", "lpnmr"):
        m = (df["venue"] == v).to_numpy()
        if m.any() and len(np.unique(yb[m])) > 1:
            out[v] = float(roc_auc_score(yb[m], pb[m]))
    return out


def run_check_gate(args) -> int:
    out_dir = Path(args.out_dir)
    folds_dir = out_dir / "folds"
    parts = [folds_dir / f"exp008_{args.preset}_s0_f{k}.csv" for k in range(5)]
    missing = [p.name for p in parts if not p.is_file()]
    if missing:
        print(f"[GATE FAIL] Missing Seed 0 folds for {args.preset}: {missing}", flush=True)
        return 2
    df0 = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
    if len(df0) != 2038 or not np.isfinite(df0[["pb", "eg", "q2", "q3", "q4", "q5"]].to_numpy()).all():
        print(f"[GATE FAIL] Invalid Seed 0 OOF rows={len(df0)} or non-finite predictions!", flush=True)
        return 2
    aucs = _venue_aucs(df0)
    print(f"[GATE CHECK] {args.preset} Seed 0 (n={len(df0)}) AUCs: " + "  ".join(f"{k}={v:.4f}" for k, v in aucs.items()), flush=True)
    if aucs["all"] >= float(args.min_auc):
        print(f"[GATE PASS] {aucs['all']:.4f} >= {args.min_auc:.4f} -> proceeding to Seeds 1 & 2!", flush=True)
        return 0
    print(f"[GATE STOP] {aucs['all']:.4f} < {args.min_auc:.4f} -> skipping Seeds 1 & 2 to save GPU quota.", flush=True)
    return 2


def run_assemble(args) -> int:
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    folds_dir = out_dir / "folds"
    df_txt = pd.read_csv(data_dir / "exp008_texts.csv")
    te_df = df_txt[df_txt["split"] == "test"].sort_values("orig_pos").reset_index(drop=True)
    te_ids = te_df["id"].to_numpy(dtype=np.int64)

    summary: dict = {"preset": args.preset, "config": LLM_PRESETS[args.preset]}

    # Check completed folds per seed
    seed0_paths = [folds_dir / f"exp008_{args.preset}_s0_f{k}.csv" for k in range(5)]
    if all(p.is_file() for p in seed0_paths):
        df0 = pd.concat([pd.read_csv(p) for p in seed0_paths], ignore_index=True)
        summary["seed0_rows"] = int(len(df0))
        summary["seed0_aucs"] = _venue_aucs(df0)

    all_paths = [folds_dir / f"exp008_{args.preset}_s{s}_f{k}.csv" for s in args.seeds for k in range(5)]
    if all(p.is_file() for p in all_paths):
        oof = pd.concat([pd.read_csv(p) for p in all_paths], ignore_index=True)
        oof = oof.sort_values(["seed", "fold", "id"]).reset_index(drop=True)
        assert np.isfinite(oof[["pb", "eg", "q2", "q3", "q4", "q5"]].to_numpy()).all(), "NaN/Inf in assembled OOF!"
        oof_path = out_dir / f"exp008_{args.preset}_oof.csv"
        oof.to_csv(oof_path, index=False)
        summary["n_oof_rows"] = int(len(oof))
        summary["aucs"] = _venue_aucs(oof)
        print(f"[ASSEMBLE] {oof_path.name}: {len(oof)} rows | AUCs: {summary['aucs']}", flush=True)
    else:
        have = sum(p.is_file() for p in all_paths)
        print(f"[ASSEMBLE] {args.preset} OOF partial: {have}/{len(all_paths)} fold CSVs present.", flush=True)

    test_paths = [folds_dir / f"exp008_{args.preset}_test_s{ts}.npy" for ts in args.test_seeds]
    if all(p.is_file() for p in test_paths):
        q_seeds = np.stack([np.load(p) for p in test_paths], axis=0)
        assert q_seeds.shape == (len(args.test_seeds), len(te_ids), 4), f"Bad test q_seeds shape: {q_seeds.shape}"
        assert np.isfinite(q_seeds).all(), "NaN/Inf in test predictions!"
        q_mean = q_seeds.mean(axis=0)
        npz_path = out_dir / f"test_pred_exp008_{args.preset}.npz"
        np.savez(
            npz_path,
            id=te_ids,
            pb=q_mean[:, 0],
            eg=q_mean.mean(axis=1),
            q2=q_mean[:, 0],
            q3=q_mean[:, 1],
            q4=q_mean[:, 2],
            q5=q_mean[:, 3],
            q_seeds=q_seeds,
        )
        summary["test_seeds"] = list(args.test_seeds)
        summary["test_mean_pb"] = float(q_mean[:, 0].mean())
        print(f"[ASSEMBLE] {npz_path.name}: shape=({len(te_ids)},) mean_pb={summary['test_mean_pb']:.4f}", flush=True)
    else:
        have_t = sum(p.is_file() for p in test_paths)
        print(f"[ASSEMBLE] {args.preset} test partial: {have_t}/{len(test_paths)} test seeds present.", flush=True)

    sum_path = out_dir / f"exp008_{args.preset}_summary.json"
    sum_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return 0


def run_self_test(data_dir: Path) -> int:
    import torch
    import torch.nn as nn

    # 1. Verify exp008_texts.csv test orig_pos ordering & folds_15.csv coverage
    df_txt = pd.read_csv(data_dir / "exp008_texts.csv")
    df_folds = pd.read_csv(data_dir / "folds_15.csv")
    assert len(df_txt) == 3090 and len(df_folds) == 7482
    te_sub = df_txt[df_txt["split"] == "test"].sort_values("orig_pos")
    assert np.array_equal(te_sub["orig_pos"].to_numpy(int), np.arange(596))

    # 2. Verify atomic lock semantics + LoRA reset helper
    with tempfile.TemporaryDirectory() as td:
        lp = Path(td) / "test.lock"
        assert _atomic_try_claim(lp) is True
        assert _atomic_try_claim(lp) is False
        lp.unlink()
        assert _atomic_try_claim(lp) is True

    class _DummyLoRA(nn.Module):
        def __init__(self):
            super().__init__()
            self.lora_A = nn.Parameter(torch.randn(4, 8))
            self.lora_B = nn.Parameter(torch.randn(8, 4))

    m = _DummyLoRA()
    n_a, n_b = reset_lora_weights_(m, seed=123)
    assert n_a == 1 and n_b == 1 and float(m.lora_B.abs().max().item()) == 0.0
    print("SELF-TEST PASS (queue lock, LoRA reset, folds_15=7482, exp008_texts=3090, orig_pos=0..595)", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="qwen3b_joint", choices=list(LLM_PRESETS))
    ap.add_argument("--mode", required=True, choices=["worker", "assemble", "check_gate", "self_test"])
    ap.add_argument("--data-dir", default="data/interim")
    ap.add_argument("--out-dir", default="outputs/research")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--test-seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--deadline-epoch", type=float, default=0.0)
    ap.add_argument("--min-auc", type=float, default=0.785)
    a = ap.parse_args()

    if a.mode == "self_test":
        return run_self_test(Path(a.data_dir))
    if a.mode == "worker":
        return run_worker(a)
    if a.mode == "check_gate":
        return run_check_gate(a)
    return run_assemble(a)


if __name__ == "__main__":
    raise SystemExit(main())
