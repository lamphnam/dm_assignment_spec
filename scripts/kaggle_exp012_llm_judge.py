"""Kaggle T4 x2 Inference Pipeline for EXP-012:
  1. TAPE 8-Concept Unsupervised Logprobs (`Qwen/Qwen2.5-14B-Instruct` 4-bit NF4, 3,090 papers)
  2. AutoRubric + Zero-Leakage kNN-ICL Judge (`Qwen/Qwen2.5-14B-Instruct` 4-bit NF4, 6,710 fold-isolated prompts)
  3. Contrastive Positive-vs-Negative Reranker (`Qwen/Qwen3-Reranker-4B` FP16, 6,710 fold-isolated prompts)

CLI modes:
  --mode self_test [--skip-gpu]
  --mode tape_worker
  --mode assemble_tape
  --mode judge_worker --seeds -1 0 --shard-prefix judge_p1
  --mode gate_judge --min-auc 0.75
  --mode assemble_judge
  --mode reranker_worker --seeds -1 0 --shard-prefix rr_p1
  --mode gate_reranker --min-auc 0.75
  --mode assemble_reranker
  --mode finalize
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
JUDGE_MODEL_ID = "Qwen/Qwen2.5-14B-Instruct"
RERANKER_MODEL_ID = "Qwen/Qwen3-Reranker-4B"

TAPE_CONCEPTS: list[tuple[str, str]] = [
    ("c_ai_ml_llm", "Does this paper primarily involve Machine Learning, Neural Networks, Large Language Models (LLMs), or statistical AI?"),
    ("c_xai_interp", "Does this paper focus on Explainable AI (XAI), Interpretability, Feature Attribution, or Formal Explanations?"),
    ("c_asp_lp", "Does this paper focus on Answer Set Programming (ASP), Logic Programming, SAT, SMT, or Constraint Solving?"),
    ("c_tool_sys", "Does this paper present a practical software tool, benchmark, empirical evaluation, or real-world system?"),
    ("c_onto_kg", "Does this paper focus on Ontologies, Knowledge Graphs, Semantic Web, or Applied Description Logics?"),
    ("c_pure_theory", "Is this paper mainly pure abstract mathematical complexity theory, category theory, type theory, or proof-theoretic decidability without a practical system or ML focus?"),
    ("c_formal_verif", "Does this paper focus on formal verification, model checking, synthesis, or safety of software, hardware, cyber-physical systems, or neural networks?"),
    ("c_survey_front", "Is this paper a survey, editorial, preface, competition report, workshop summary, or non-technical front-matter?"),
]

JUDGE_SYSTEM_PROMPT = (
    "You are an expert academic paper evaluator predicting how strongly a Knowledge Representation, "
    "Automated Reasoning, Formal Verification, and AI Systems researcher wants to read a paper.\n"
    "Relevance Rubric (strictly follow observed preferences from the similar papers):\n"
    "  1 = Not relevant / reject (e.g., purely abstract proof/category/complexity theory, unmotivated niche algebra, survey/front-matter, or off-topic)\n"
    "  2 = Marginal interest\n"
    "  3 = Moderately relevant\n"
    "  4 = Highly relevant (strong logic/verification/KR methods, practical tools, applied ontologies, ML+logic, XAI, ASP)\n"
    "  5 = Core must-read paper\n"
    "Compare the Target Paper carefully against the 6 nearest already-rated papers from the same collection, "
    "then output ONLY a single digit rating: 1, 2, 3, 4, or 5."
)

RERANK_SYS_PREFIX = (
    '<|im_start|>system\n'
    'Judge whether the Document meets the requirements based on the Query and the Instruct provided. '
    'Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n'
)
RERANK_SUFFIX = '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'


def _atomic_try_claim(lock_path: Path) -> bool:
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, f"pid={os.getpid()} t={time.time():.1f}\n".encode())
        os.close(fd)
        return True
    except FileExistsError:
        return False


def _save_csv_atomic(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".csv.tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(path)


def _deadline_reached(deadline_epoch: float, margin_sec: float = 300.0) -> bool:
    return deadline_epoch > 0.0 and time.time() >= (deadline_epoch - margin_sec)


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def _softmax_np(x: np.ndarray, axis: int = -1) -> np.ndarray:
    xm = x - np.max(x, axis=axis, keepdims=True)
    ex = np.exp(xm)
    return ex / np.sum(ex, axis=axis, keepdims=True)


def _score_fixed_t55(df_oof: pd.DataFrame, score_mod) -> float:
    sc_list = []
    for (_, _), g in df_oof.groupby(["seed", "fold"], sort=True):
        pb = g["pb"].to_numpy(float)
        eg = g["eg"].to_numpy(float)
        ids = g["id"].to_numpy(int)
        lbls = g["label"].to_numpy(int)
        sel = pb >= 0.55
        pred = {}
        labels = {str(int(pid)): int(y) for pid, y in zip(ids, lbls)}
        if sel.any():
            vals = eg[sel]
            lo, hi = float(vals.min()), float(vals.max())
            for pid, is_sel, val in zip(ids, sel, eg):
                if is_sel:
                    pred[str(int(pid))] = 1.0 + 9.0 * (float(val) - lo) / max(hi - lo, 1e-12)
                else:
                    pred[str(int(pid))] = 0.0
        else:
            pred = {str(int(pid)): 0.0 for pid in ids}
        sc, _, _ = score_mod.score_split(pred, labels)
        sc_list.append(sc)
    return float(np.mean(sc_list)) if sc_list else 0.0


def _load_data(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict[int, dict]]:
    df_txt = pd.read_csv(data_dir / "exp012_texts_s2.csv")
    df_knn = pd.read_csv(data_dir / "exp012_knn_neighbors.csv")
    text_map = {}
    for r in df_txt.itertuples(index=False):
        text_map[int(r.id)] = {
            "sem_text_s2": str(r.sem_text_s2),
            "short_card": str(r.short_card),
            "venue": str(r.venue),
            "year": int(r.year),
            "split": str(r.split),
            "orig_pos": int(r.orig_pos),
        }
    return df_txt, df_knn, text_map


def _load_qwen14b_4bit(model_id: str = JUDGE_MODEL_ID):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_cfg,
        torch_dtype=torch.float16,
        device_map={"": 0},
        low_cpu_mem_usage=True,
    )
    model.eval()
    return tok, model


def _load_reranker_4b(model_id: str = RERANKER_MODEL_ID):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False, padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.float16,
        device_map={"": 0},
        low_cpu_mem_usage=True,
    )
    model.eval()
    return tok, model


def _last_token_logits(model, enc: dict, target_tids, use_cache: bool = False):
    """Compute logits strictly at the final token, avoiding (B, L, vocab_size) allocation on T4."""
    import torch

    with torch.inference_mode():
        if hasattr(model, "model") and hasattr(model, "lm_head"):
            out = model.model(**enc, use_cache=use_cache)
            last_h = out.last_hidden_state[:, -1, :]
            logits = model.lm_head(last_h)[:, target_tids]
        else:
            logits = model(**enc, use_cache=use_cache).logits[:, -1, target_tids]
    return logits


def _forward_last_logits(
    model,
    tokenizer,
    prompts: list[str],
    target_token_ids: list[int],
    max_length: int,
    init_bs: int = 4,
) -> np.ndarray:
    """Run batched prefill with OOM-safe microbatch backoff; returns (N, len(target_token_ids)) float32."""
    import torch

    n = len(prompts)
    out = np.zeros((n, len(target_token_ids)), dtype=np.float32)
    idx = 0
    bs = max(1, init_bs)
    tids = torch.tensor(target_token_ids, dtype=torch.long)

    while idx < n:
        cur_bs = min(bs, n - idx)
        chunk = prompts[idx : idx + cur_bs]
        enc = tokenizer(
            chunk,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
            add_special_tokens=False,
        )
        enc = {k: v.to(model.device) for k, v in enc.items()}
        try:
            logits = _last_token_logits(model, enc, tids.to(model.device), use_cache=False)
            out[idx : idx + cur_bs] = logits.float().cpu().numpy()
            idx += cur_bs
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower() and cur_bs > 1:
                del enc
                gc.collect()
                torch.cuda.empty_cache()
                bs = max(1, cur_bs // 2)
                print(f"  [OOM Backoff] reducing batch_size -> {bs}", flush=True)
                continue
            raise
    return out


# ---------------------------------------------------------------------------
# 1. TAPE 8-Concept Logprobs
# ---------------------------------------------------------------------------
def _tape_prefix(paper_text: str) -> str:
    return (
        "<|im_start|>system\n"
        "You are an expert computer science paper analyst. Answer each yes/no rubric question accurately.\n"
        "<|im_end|>\n"
        "<|im_start|>user\n"
        f"Paper Information:\n{paper_text}\n\n"
    )


def _tape_suffix(question: str) -> str:
    return (
        f"Rubric Question: {question}\n"
        "Answer strictly with Yes or No.<|im_end|>\n"
        "<|im_start|>assistant\nAnswer: "
    )


def _check_kv_cache_reuse(model, tokenizer, sample_text: str, yes_id: int, no_id: int) -> bool:
    """Verify DynamicCache deepcopy matches uncached logits before trusting prefix caching."""
    import torch

    pref = _tape_prefix(sample_text)
    suf = _tape_suffix(TAPE_CONCEPTS[0][1])
    full_ids = tokenizer(pref + suf, return_tensors="pt", truncation=True, max_length=1200, add_special_tokens=False)["input_ids"].to(model.device)
    with torch.inference_mode():
        uncached = model(input_ids=full_ids, use_cache=False).logits[0, -1, [no_id, yes_id]].float().cpu().numpy()

    try:
        pref_enc = tokenizer(pref, return_tensors="pt", truncation=True, max_length=1000, add_special_tokens=False)
        suf_enc = tokenizer(suf, return_tensors="pt", add_special_tokens=False)
        pref_len = pref_enc["input_ids"].shape[1]
        suf_len = suf_enc["input_ids"].shape[1]
        with torch.inference_mode():
            p_out = model(input_ids=pref_enc["input_ids"].to(model.device), use_cache=True)
            pkv_clone = copy.deepcopy(p_out.past_key_values)
            attn = torch.ones((1, pref_len + suf_len), dtype=torch.long, device=model.device)
            c_out = model(
                input_ids=suf_enc["input_ids"].to(model.device),
                attention_mask=attn,
                past_key_values=pkv_clone,
                use_cache=False,
            )
            cached = c_out.logits[0, -1, [no_id, yes_id]].float().cpu().numpy()
        diff = float(np.max(np.abs(uncached - cached)))
        print(f"  [TAPE KV-cache smoke] max_abs_diff={diff:.4f}", flush=True)
        return diff < 0.15
    except Exception as exc:
        print(f"  [TAPE KV-cache smoke] fallback to batched forward ({exc})", flush=True)
        return False


def run_tape_worker(data_dir: Path, out_dir: Path, shard_size: int, deadline_epoch: float) -> int:
    import torch

    df_txt, _, _ = _load_data(data_dir)
    df_txt = df_txt.sort_values("id").reset_index(drop=True)
    n_total = len(df_txt)
    n_shards = math.ceil(n_total / shard_size)

    shard_dir = out_dir / "shards_tape"
    lock_dir = out_dir / "locks"
    shard_dir.mkdir(parents=True, exist_ok=True)
    lock_dir.mkdir(parents=True, exist_ok=True)

    pending = [s for s in range(n_shards) if not (shard_dir / f"tape_{s:03d}.csv").exists()]
    if not pending:
        print("[TAPE] All shards already completed.", flush=True)
        return 0

    t0 = time.time()
    tok, model = _load_qwen14b_4bit()
    yes_ids = tok.encode("Yes", add_special_tokens=False)
    no_ids = tok.encode("No", add_special_tokens=False)
    assert len(yes_ids) == 1 and len(no_ids) == 1, f"Yes/No not single-token: {yes_ids}, {no_ids}"
    yes_id, no_id = int(yes_ids[0]), int(no_ids[0])
    print(f"[TAPE] Model ready in {time.time() - t0:.1f}s | Yes={yes_id}, No={no_id}", flush=True)

    use_kv = _check_kv_cache_reuse(model, tok, str(df_txt.iloc[0]["sem_text_s2"]), yes_id, no_id)
    suf_tokens = {
        cname: tok(_tape_suffix(q), return_tensors="pt", add_special_tokens=False)["input_ids"].to(model.device)
        for cname, q in TAPE_CONCEPTS
    }

    for shard_idx in range(n_shards):
        if _deadline_reached(deadline_epoch, 240.0):
            print("[TAPE DEADLINE] Stopping cleanly.", flush=True)
            break
        out_csv = shard_dir / f"tape_{shard_idx:03d}.csv"
        lock_p = lock_dir / f"tape_{shard_idx:03d}.lock"
        if out_csv.exists() or not _atomic_try_claim(lock_p):
            continue

        lo = shard_idx * shard_size
        hi = min(n_total, lo + shard_size)
        sub = df_txt.iloc[lo:hi]
        st = time.time()
        rows = []

        if use_kv:
            for r in sub.itertuples(index=False):
                pid = int(r.id)
                pref = _tape_prefix(str(r.sem_text_s2))
                pref_ids = tok(pref, return_tensors="pt", truncation=True, max_length=1000, add_special_tokens=False)["input_ids"].to(model.device)
                pref_len = pref_ids.shape[1]
                with torch.inference_mode():
                    p_out = model(input_ids=pref_ids, use_cache=True)
                rec = {"id": pid}
                for cname, _ in TAPE_CONCEPTS:
                    s_ids = suf_tokens[cname]
                    attn = torch.ones((1, pref_len + s_ids.shape[1]), dtype=torch.long, device=model.device)
                    with torch.inference_mode():
                        logits = model(
                            input_ids=s_ids,
                            attention_mask=attn,
                            past_key_values=copy.deepcopy(p_out.past_key_values),
                            use_cache=False,
                        ).logits[0, -1, [no_id, yes_id]].float().cpu().numpy()
                    probs = _softmax_np(logits)
                    rec[f"{cname}_prob"] = round(float(probs[1]), 6)
                    rec[f"{cname}_logit"] = round(float(logits[1] - logits[0]), 6)
                rows.append(rec)
        else:
            prompts = []
            for r in sub.itertuples(index=False):
                pref = _tape_prefix(str(r.sem_text_s2))
                for _, q in TAPE_CONCEPTS:
                    prompts.append(pref + _tape_suffix(q))
            raw_logits = _forward_last_logits(model, tok, prompts, [no_id, yes_id], max_length=1150, init_bs=8)
            k = len(TAPE_CONCEPTS)
            for idx_p, r in enumerate(sub.itertuples(index=False)):
                rec = {"id": int(r.id)}
                block = raw_logits[idx_p * k : (idx_p + 1) * k]
                probs = _softmax_np(block, axis=1)
                for c_idx, (cname, _) in enumerate(TAPE_CONCEPTS):
                    rec[f"{cname}_prob"] = round(float(probs[c_idx, 1]), 6)
                    rec[f"{cname}_logit"] = round(float(block[c_idx, 1] - block[c_idx, 0]), 6)
                rows.append(rec)

        _save_csv_atomic(pd.DataFrame(rows), out_csv)
        dt = time.time() - st
        done_cnt = len(list(shard_dir.glob("tape_*.csv")))
        rem_shards = n_shards - done_cnt
        eta_min = (rem_shards / max(1, 2)) * (dt / 60.0)  # approximate across 2 GPUs from measured shard dt
        print(
            f"[TAPE] shard {shard_idx:02d}/{n_shards - 1} ({len(rows)} papers, {dt:.1f}s = {dt/len(rows):.2f}s/paper) "
            f"| done {done_cnt}/{n_shards} | est_rem_2gpu~{eta_min:.1f}m",
            flush=True,
        )
    return 0


def assemble_tape(data_dir: Path, out_dir: Path) -> int:
    shard_dir = out_dir / "shards_tape"
    parts = sorted(shard_dir.glob("tape_*.csv"))
    assert parts, f"No TAPE shards found in {shard_dir}"
    df = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True).sort_values("id").reset_index(drop=True)
    assert len(df) == 3090 and df["id"].is_unique, f"TAPE rows {len(df)} != 3090"
    num_cols = [c for c in df.columns if c != "id"]
    assert np.isfinite(df[num_cols].to_numpy(float)).all(), "Non-finite values in TAPE!"
    out_path = out_dir / "exp012_tape_concepts.csv"
    df.to_csv(out_path, index=False)
    print(f"[ASSEMBLE TAPE] Saved {out_path.name} ({len(df)}x{len(df.columns)})", flush=True)
    for cname, _ in TAPE_CONCEPTS:
        print(f"  {cname:16s} mean_prob={df[f'{cname}_prob'].mean():.4f}", flush=True)
    return 0


# ---------------------------------------------------------------------------
# 2. Qwen2.5-14B-Instruct AutoRubric + kNN-ICL Judge
# ---------------------------------------------------------------------------
def _build_judge_prompt(row, text_map: dict[int, dict]) -> str:
    nbr_ids = [int(x) for x in str(row.top6_ids).split("|") if x]
    nbr_sims = [float(x) for x in str(row.top6_sims).split("|") if x]
    nbr_lbls = [int(x) for x in str(row.top6_labels).split("|") if x]
    ex_lines = []
    for k, (nid, sim, lbl) in enumerate(zip(nbr_ids, nbr_sims, nbr_lbls), start=1):
        ex_lines.append(f"Example {k} (cosine={sim:.3f}, True Rating={lbl}): {text_map[nid]['short_card']}")
    target_txt = text_map[int(row.id)]["sem_text_s2"]
    user_msg = (
        "Nearest Already-Rated Papers (ordered by semantic similarity):\n"
        + "\n".join(ex_lines)
        + "\n\nTarget Paper to Evaluate:\n"
        + target_txt
        + "\n\nOutput only a single digit rating from 1, 2, 3, 4, or 5."
    )
    return (
        f"<|im_start|>system\n{JUDGE_SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{user_msg}<|im_end|>\n"
        "<|im_start|>assistant\nRating: "
    )


def run_judge_worker(
    data_dir: Path,
    out_dir: Path,
    seeds: list[int],
    shard_prefix: str,
    shard_size: int,
    deadline_epoch: float,
) -> int:
    _, df_knn, text_map = _load_data(data_dir)
    sub_all = df_knn[df_knn["seed"].isin(seeds)].reset_index(drop=True)
    n_total = len(sub_all)
    n_shards = math.ceil(n_total / shard_size)

    shard_dir = out_dir / "shards_judge"
    lock_dir = out_dir / "locks"
    shard_dir.mkdir(parents=True, exist_ok=True)
    lock_dir.mkdir(parents=True, exist_ok=True)

    pending = [s for s in range(n_shards) if not (shard_dir / f"{shard_prefix}_{s:03d}.csv").exists()]
    if not pending:
        print(f"[JUDGE {shard_prefix}] All {n_shards} shards already completed.", flush=True)
        return 0

    t0 = time.time()
    tok, model = _load_qwen14b_4bit()
    digit_ids = []
    for d in ("1", "2", "3", "4", "5"):
        enc = tok.encode(d, add_special_tokens=False)
        assert len(enc) == 1, f"Digit {d!r} tokenized to {enc}"
        digit_ids.append(int(enc[0]))
    print(f"[JUDGE {shard_prefix}] Model loaded in {time.time() - t0:.1f}s | digits={digit_ids}", flush=True)

    w_eg = np.array([0.0, 0.25, 0.5, 0.75, 1.0], dtype=np.float64)
    for shard_idx in range(n_shards):
        if _deadline_reached(deadline_epoch, 240.0):
            print("[JUDGE DEADLINE] Stopping cleanly.", flush=True)
            break
        out_csv = shard_dir / f"{shard_prefix}_{shard_idx:03d}.csv"
        lock_p = lock_dir / f"{shard_prefix}_{shard_idx:03d}.lock"
        if out_csv.exists() or not _atomic_try_claim(lock_p):
            continue

        lo = shard_idx * shard_size
        hi = min(n_total, lo + shard_size)
        sub = sub_all.iloc[lo:hi]
        st = time.time()
        prompts = [_build_judge_prompt(r, text_map) for r in sub.itertuples(index=False)]
        logits = _forward_last_logits(model, tok, prompts, digit_ids, max_length=1600, init_bs=4)
        probs = _softmax_np(logits.astype(np.float64), axis=1)

        out_df = pd.DataFrame(
            {
                "seed": sub["seed"].to_numpy(int),
                "fold": sub["fold"].to_numpy(int),
                "id": sub["id"].to_numpy(int),
                "label": sub["label"].to_numpy(int),
                "pb": np.round(1.0 - probs[:, 0], 6),
                "q2": np.round(probs[:, 1:].sum(axis=1), 6),
                "q3": np.round(probs[:, 2:].sum(axis=1), 6),
                "q4": np.round(probs[:, 3:].sum(axis=1), 6),
                "q5": np.round(probs[:, 4], 6),
                "eg": np.round(probs @ w_eg, 6),
                "logit_1": np.round(logits[:, 0], 5),
                "logit_2": np.round(logits[:, 1], 5),
                "logit_3": np.round(logits[:, 2], 5),
                "logit_4": np.round(logits[:, 3], 5),
                "logit_5": np.round(logits[:, 4], 5),
            }
        )
        _save_csv_atomic(out_df, out_csv)
        dt = time.time() - st
        done_cnt = len(list(shard_dir.glob(f"{shard_prefix}_*.csv")))
        rem_shards = n_shards - done_cnt
        eta_min = (rem_shards / 2.0) * (dt / 60.0)
        print(
            f"[JUDGE {shard_prefix}] shard {shard_idx:02d}/{n_shards - 1} ({len(out_df)} prompts, {dt:.1f}s = {dt/len(out_df):.2f}s/prompt) "
            f"| done {done_cnt}/{n_shards} | est_rem_2gpu~{eta_min:.1f}m",
            flush=True,
        )
    return 0


def _collect_judge_df(out_dir: Path) -> pd.DataFrame:
    shard_dir = out_dir / "shards_judge"
    parts = sorted(shard_dir.glob("*.csv"))
    assert parts, f"No Judge shards in {shard_dir}"
    df = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
    df = df.drop_duplicates(subset=["seed", "fold", "id"], keep="last").reset_index(drop=True)
    return df


def gate_judge(data_dir: Path, out_dir: Path, min_auc: float) -> int:
    sys.path.insert(0, str(ROOT / "tools"))
    import score as score_mod

    df = _collect_judge_df(out_dir)
    s0 = df[df["seed"] == 0].copy()
    if len(s0) < 2038:
        res = {"model": "exp012_qwen14b_knn_icl", "seed0_rows": int(len(s0)), "passed": False}
        (out_dir / "gate_judge.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(f"[GATE JUDGE WARN] Seed-0 incomplete ({len(s0)}/2038); skipping Phase 2.", flush=True)
        return 0
    yb = (s0["label"].to_numpy(int) > 1).astype(int)
    auc = float(roc_auc_score(yb, s0["pb"].to_numpy(float)))
    t55 = _score_fixed_t55(s0, score_mod)
    passed = auc >= min_auc
    res = {"model": "exp012_qwen14b_knn_icl", "seed0_auc": round(auc, 5), "seed0_fixed_t55": round(t55, 5), "min_auc": min_auc, "passed": bool(passed)}
    (out_dir / "gate_judge.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[GATE JUDGE] Seed-0 AUC={auc:.4f} | FixedT55={t55:.5f} | threshold={min_auc:.3f} -> {'PASS' if passed else 'FAIL'}", flush=True)
    return 0


def assemble_judge(data_dir: Path, out_dir: Path) -> int:
    sys.path.insert(0, str(ROOT / "tools"))
    import score as score_mod

    df_txt, _, _ = _load_data(data_dir)
    te_ids = df_txt.loc[df_txt["split"] == "test"].sort_values("orig_pos")["id"].to_numpy(np.int64)
    df = _collect_judge_df(out_dir)

    df_te_raw = df[df["seed"] == -1]
    if len(df_te_raw) == 596:
        df_te = df_te_raw.set_index("id").loc[te_ids].reset_index()
        logits_te = df_te[["logit_1", "logit_2", "logit_3", "logit_4", "logit_5"]].to_numpy(np.float32)
        assert np.isfinite(logits_te).all() and np.isfinite(df_te["pb"].to_numpy(float)).all()
        np.savez(
            out_dir / "test_pred_exp012_qwen14b_knn_icl.npz",
            id=te_ids,
            pb=df_te["pb"].to_numpy(np.float64),
            q2=df_te["q2"].to_numpy(np.float64),
            q3=df_te["q3"].to_numpy(np.float64),
            q4=df_te["q4"].to_numpy(np.float64),
            q5=df_te["q5"].to_numpy(np.float64),
            eg=df_te["eg"].to_numpy(np.float64),
            logits=logits_te,
        )
    else:
        print(f"[ASSEMBLE JUDGE WARN] Test rows incomplete ({len(df_te_raw)}/596)", flush=True)

    df_oof = df[df["seed"] >= 0].sort_values(["seed", "fold", "id"]).reset_index(drop=True)
    seeds_done = sorted(s for s in df_oof["seed"].unique().tolist() if len(df_oof[df_oof["seed"] == s]) == 2038)
    oof_path = out_dir / "oof_exp012_qwen14b_knn_icl.csv"
    df_oof.to_csv(oof_path, index=False)

    yb = (df_oof["label"].to_numpy(int) > 1).astype(int)
    auc = float(roc_auc_score(yb, df_oof["pb"].to_numpy(float)))
    t55 = _score_fixed_t55(df_oof, score_mod)
    print(f"[ASSEMBLE JUDGE] complete_seeds={seeds_done} ({len(df_oof)} OOF + {len(df_te_raw)} Test) | AUC={auc:.4f} | FixedT55={t55:.5f}", flush=True)
    return 0


# ---------------------------------------------------------------------------
# 3. Contrastive Qwen3-Reranker-4B
# ---------------------------------------------------------------------------
def _build_rerank_prompt(instruct: str, query: str, doc: str) -> str:
    return f"{RERANK_SYS_PREFIX}<Instruct>: {instruct}\n<Query>: {query}\n<Document>: {doc}{RERANK_SUFFIX}"


def run_reranker_worker(
    data_dir: Path,
    out_dir: Path,
    seeds: list[int],
    shard_prefix: str,
    shard_size: int,
    deadline_epoch: float,
) -> int:
    _, df_knn, text_map = _load_data(data_dir)
    sub_all = df_knn[df_knn["seed"].isin(seeds)].reset_index(drop=True)
    n_total = len(sub_all)
    n_shards = math.ceil(n_total / shard_size)

    shard_dir = out_dir / "shards_reranker"
    lock_dir = out_dir / "locks"
    shard_dir.mkdir(parents=True, exist_ok=True)
    lock_dir.mkdir(parents=True, exist_ok=True)

    pending = [s for s in range(n_shards) if not (shard_dir / f"{shard_prefix}_{s:03d}.csv").exists()]
    if not pending:
        print(f"[RERANKER {shard_prefix}] All {n_shards} shards already completed.", flush=True)
        return 0

    t0 = time.time()
    tok, model = _load_reranker_4b()
    yes_id = tok.convert_tokens_to_ids("yes")
    no_id = tok.convert_tokens_to_ids("no")
    assert yes_id is not None and no_id is not None and yes_id != tok.unk_token_id and no_id != tok.unk_token_id
    print(f"[RERANKER {shard_prefix}] Loaded in {time.time() - t0:.1f}s | yes={yes_id}, no={no_id}", flush=True)

    inst_pos = "Given highly relevant anchor papers (Rating 4-5) liked by this researcher, judge whether the Document shares strong research relevance and methodological appeal."
    inst_neg = "Given rejected/irrelevant anchor papers (Rating 1) disliked by this researcher, judge whether the Document resembles those irrelevant or unmotivated papers."

    for shard_idx in range(n_shards):
        if _deadline_reached(deadline_epoch, 240.0):
            print("[RERANKER DEADLINE] Stopping cleanly.", flush=True)
            break
        out_csv = shard_dir / f"{shard_prefix}_{shard_idx:03d}.csv"
        lock_p = lock_dir / f"{shard_prefix}_{shard_idx:03d}.lock"
        if out_csv.exists() or not _atomic_try_claim(lock_p):
            continue

        lo = shard_idx * shard_size
        hi = min(n_total, lo + shard_size)
        sub = sub_all.iloc[lo:hi]
        st = time.time()

        pos_prompts, neg_prompts = [], []
        for r in sub.itertuples(index=False):
            doc = text_map[int(r.id)]["sem_text_s2"]
            pos_cards = [text_map[int(x)]["short_card"] for x in str(r.pos4_ids).split("|") if x]
            neg_cards = [text_map[int(x)]["short_card"] for x in str(r.neg4_ids).split("|") if x]
            q_pos = "Highly Relevant Papers (Rating 4-5):\n" + "\n".join(f"- {c}" for c in pos_cards)
            q_neg = "Irrelevant/Rejected Papers (Rating 1):\n" + "\n".join(f"- {c}" for c in neg_cards)
            pos_prompts.append(_build_rerank_prompt(inst_pos, q_pos, doc))
            neg_prompts.append(_build_rerank_prompt(inst_neg, q_neg, doc))

        pos_yn = _forward_last_logits(model, tok, pos_prompts, [no_id, yes_id], max_length=1400, init_bs=4)
        neg_yn = _forward_last_logits(model, tok, neg_prompts, [no_id, yes_id], max_length=1400, init_bs=4)

        l_pos = (pos_yn[:, 1] - pos_yn[:, 0]).astype(np.float64)
        l_neg = (neg_yn[:, 1] - neg_yn[:, 0]).astype(np.float64)
        l_diff = l_pos - l_neg
        p_pos = _sigmoid_np(l_pos)
        p_neg = _sigmoid_np(l_neg)
        pb = _sigmoid_np(l_diff)

        out_df = pd.DataFrame(
            {
                "seed": sub["seed"].to_numpy(int),
                "fold": sub["fold"].to_numpy(int),
                "id": sub["id"].to_numpy(int),
                "label": sub["label"].to_numpy(int),
                "pb": np.round(pb, 6),
                "eg": np.round(pb, 6),
                "logit_pos": np.round(l_pos, 5),
                "logit_neg": np.round(l_neg, 5),
                "logit_diff": np.round(l_diff, 5),
                "p_pos": np.round(p_pos, 6),
                "p_neg": np.round(p_neg, 6),
            }
        )
        _save_csv_atomic(out_df, out_csv)
        dt = time.time() - st
        done_cnt = len(list(shard_dir.glob(f"{shard_prefix}_*.csv")))
        rem_shards = n_shards - done_cnt
        eta_min = (rem_shards / 2.0) * (dt / 60.0)
        print(
            f"[RERANKER {shard_prefix}] shard {shard_idx:02d}/{n_shards - 1} ({len(out_df)} pairs, {dt:.1f}s = {dt/len(out_df):.2f}s/pair) "
            f"| done {done_cnt}/{n_shards} | est_rem_2gpu~{eta_min:.1f}m",
            flush=True,
        )
    return 0


def _collect_reranker_df(out_dir: Path) -> pd.DataFrame:
    shard_dir = out_dir / "shards_reranker"
    parts = sorted(shard_dir.glob("*.csv"))
    assert parts, f"No Reranker shards in {shard_dir}"
    df = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
    df = df.drop_duplicates(subset=["seed", "fold", "id"], keep="last").reset_index(drop=True)
    return df


def gate_reranker(data_dir: Path, out_dir: Path, min_auc: float) -> int:
    sys.path.insert(0, str(ROOT / "tools"))
    import score as score_mod

    df = _collect_reranker_df(out_dir)
    s0 = df[df["seed"] == 0].copy()
    if len(s0) < 2038:
        res = {"model": "exp012_qwen3_reranker", "seed0_rows": int(len(s0)), "passed": False}
        (out_dir / "gate_reranker.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(f"[GATE RERANKER WARN] Seed-0 incomplete ({len(s0)}/2038); skipping Phase 2.", flush=True)
        return 0
    yb = (s0["label"].to_numpy(int) > 1).astype(int)
    auc_diff = float(roc_auc_score(yb, s0["pb"].to_numpy(float)))
    auc_pos = float(roc_auc_score(yb, s0["p_pos"].to_numpy(float)))
    t55 = _score_fixed_t55(s0, score_mod)
    passed = max(auc_diff, auc_pos) >= min_auc
    res = {
        "model": "exp012_qwen3_reranker",
        "seed0_auc_diff": round(auc_diff, 5),
        "seed0_auc_pos": round(auc_pos, 5),
        "seed0_fixed_t55": round(t55, 5),
        "min_auc": min_auc,
        "passed": bool(passed),
    }
    (out_dir / "gate_reranker.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[GATE RERANKER] Seed-0 AUC_diff={auc_diff:.4f}, AUC_pos={auc_pos:.4f} | FixedT55={t55:.5f} -> {'PASS' if passed else 'FAIL'}", flush=True)
    return 0


def assemble_reranker(data_dir: Path, out_dir: Path) -> int:
    sys.path.insert(0, str(ROOT / "tools"))
    import score as score_mod

    df_txt, _, _ = _load_data(data_dir)
    te_ids = df_txt.loc[df_txt["split"] == "test"].sort_values("orig_pos")["id"].to_numpy(np.int64)
    df = _collect_reranker_df(out_dir)

    df_te_raw = df[df["seed"] == -1]
    if len(df_te_raw) == 596:
        df_te = df_te_raw.set_index("id").loc[te_ids].reset_index()
        for col in ("pb", "logit_pos", "logit_neg", "logit_diff", "p_pos", "p_neg"):
            assert np.isfinite(df_te[col].to_numpy(float)).all()
        np.savez(
            out_dir / "test_pred_exp012_qwen3_reranker.npz",
            id=te_ids,
            pb=df_te["pb"].to_numpy(np.float64),
            eg=df_te["eg"].to_numpy(np.float64),
            logit_pos=df_te["logit_pos"].to_numpy(np.float64),
            logit_neg=df_te["logit_neg"].to_numpy(np.float64),
            logit_diff=df_te["logit_diff"].to_numpy(np.float64),
            p_pos=df_te["p_pos"].to_numpy(np.float64),
            p_neg=df_te["p_neg"].to_numpy(np.float64),
        )
    else:
        print(f"[ASSEMBLE RERANKER WARN] Test rows incomplete ({len(df_te_raw)}/596)", flush=True)

    df_oof = df[df["seed"] >= 0].sort_values(["seed", "fold", "id"]).reset_index(drop=True)
    seeds_done = sorted(s for s in df_oof["seed"].unique().tolist() if len(df_oof[df_oof["seed"] == s]) == 2038)
    oof_path = out_dir / "oof_exp012_qwen3_reranker.csv"
    df_oof.to_csv(oof_path, index=False)

    yb = (df_oof["label"].to_numpy(int) > 1).astype(int)
    auc = float(roc_auc_score(yb, df_oof["pb"].to_numpy(float)))
    t55 = _score_fixed_t55(df_oof, score_mod)
    print(f"[ASSEMBLE RERANKER] complete_seeds={seeds_done} ({len(df_oof)} OOF + {len(df_te_raw)} Test) | AUC={auc:.4f} | FixedT55={t55:.5f}", flush=True)
    return 0


# ---------------------------------------------------------------------------
# 4. Self-Test & Finalize
# ---------------------------------------------------------------------------
def self_test(data_dir: Path, out_dir: Path, skip_gpu: bool) -> int:
    import tempfile

    sys.path.insert(0, str(ROOT / "tools"))
    import score as score_mod

    assert score_mod.selftest() == 0
    df_txt, df_knn, text_map = _load_data(data_dir)
    df_folds = pd.read_csv(data_dir / "folds_15.csv")
    assert len(df_txt) == 3090 and df_txt["id"].is_unique
    assert len(df_knn) == 6710 and len(df_folds) == 7482
    te_ids = df_txt.loc[df_txt["split"] == "test"].sort_values("orig_pos")["id"].to_numpy(int)
    assert np.array_equal(df_knn.loc[df_knn["seed"] == -1, "id"].to_numpy(int), te_ids)

    # Zero-leakage spot check on 50 rows
    fold_sets = {(int(s), int(f)): set(g["id"].astype(int)) for (s, f), g in df_folds.groupby(["seed", "fold"])}
    for r in df_knn[df_knn["seed"] >= 0].iloc[:50].itertuples(index=False):
        iv = fold_sets[(int(r.seed), int(r.fold))]
        for col in ("top6_ids", "pos4_ids", "neg4_ids"):
            nids = [int(x) for x in str(getattr(r, col)).split("|")]
            assert int(r.id) not in nids and set(nids).isdisjoint(iv), f"Leakage on {col} row id={r.id}"

    # Prompt build smoke check
    sample_j = _build_judge_prompt(df_knn.iloc[0], text_map)
    assert "Target Paper to Evaluate:" in sample_j and len(sample_j) > 200

    with tempfile.TemporaryDirectory() as td:
        lp = Path(td) / "t.lock"
        assert _atomic_try_claim(lp) and not _atomic_try_claim(lp)
        lp.unlink()

    if not skip_gpu:
        import bitsandbytes  # noqa: F401
        import torch
        import transformers

        assert torch.cuda.is_available(), "CUDA GPU not available!"
        print(f"GPU OK: count={torch.cuda.device_count()} | torch={torch.__version__} | transformers={transformers.__version__}", flush=True)
    else:
        print("[SKIP-GPU] Local CPU self-test check only.", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    print("EXP-012 SELF-TEST PASS", flush=True)
    return 0


def finalize(data_dir: Path, out_dir: Path) -> int:
    sys.path.insert(0, str(ROOT / "tools"))
    import score as score_mod

    df_txt, _, _ = _load_data(data_dir)
    te_ids = df_txt.loc[df_txt["split"] == "test"].sort_values("orig_pos")["id"].to_numpy(np.int64)
    summary: dict = {"outputs": {}}

    tape_p = out_dir / "exp012_tape_concepts.csv"
    if tape_p.exists():
        dt = pd.read_csv(tape_p)
        assert len(dt) == 3090 and dt["id"].is_unique
        num_c = [c for c in dt.columns if c != "id"]
        assert np.isfinite(dt[num_c].to_numpy(float)).all()
        summary["outputs"]["tape"] = {"rows": len(dt), "cols": len(dt.columns)}

    for name, oof_name, npz_name in [
        ("qwen14b_knn_icl", "oof_exp012_qwen14b_knn_icl.csv", "test_pred_exp012_qwen14b_knn_icl.npz"),
        ("qwen3_reranker", "oof_exp012_qwen3_reranker.csv", "test_pred_exp012_qwen3_reranker.npz"),
    ]:
        op, np_p = out_dir / oof_name, out_dir / npz_name
        if op.exists() and np_p.exists():
            dof = pd.read_csv(op)
            dte = np.load(np_p)
            assert np.array_equal(dte["id"].astype(np.int64), te_ids)
            assert np.isfinite(dte["pb"]).all()
            yb = (dof["label"].to_numpy(int) > 1).astype(int)
            auc = float(roc_auc_score(yb, dof["pb"].to_numpy(float)))
            t55 = _score_fixed_t55(dof, score_mod)
            summary["outputs"][name] = {
                "oof_rows": int(len(dof)),
                "seeds": sorted(dof["seed"].unique().tolist()),
                "auc_all": round(auc, 5),
                "fixed_t55": round(t55, 5),
                "test_pb_mean": round(float(dte["pb"].mean()), 5),
            }

    (out_dir / "exp012_kaggle_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[FINALIZE] Summary:\n" + json.dumps(summary, indent=2), flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--mode",
        required=True,
        choices=[
            "self_test",
            "tape_worker",
            "assemble_tape",
            "judge_worker",
            "gate_judge",
            "assemble_judge",
            "reranker_worker",
            "gate_reranker",
            "assemble_reranker",
            "finalize",
        ],
    )
    ap.add_argument("--data-dir", default="data/interim")
    ap.add_argument("--out-dir", default="/kaggle/working/exp012_outputs")
    ap.add_argument("--seeds", type=int, nargs="+", default=[-1, 0])
    ap.add_argument("--shard-prefix", default="p1")
    ap.add_argument("--shard-size", type=int, default=100)
    ap.add_argument("--min-auc", type=float, default=0.75)
    ap.add_argument("--deadline-epoch", type=float, default=0.0)
    ap.add_argument("--skip-gpu", action="store_true")
    a = ap.parse_args()

    dd, od = Path(a.data_dir), Path(a.out_dir)
    if a.mode == "self_test":
        return self_test(dd, od, skip_gpu=a.skip_gpu)
    if a.mode == "tape_worker":
        return run_tape_worker(dd, od, shard_size=a.shard_size, deadline_epoch=a.deadline_epoch)
    if a.mode == "assemble_tape":
        return assemble_tape(dd, od)
    if a.mode == "judge_worker":
        return run_judge_worker(dd, od, seeds=a.seeds, shard_prefix=a.shard_prefix, shard_size=a.shard_size, deadline_epoch=a.deadline_epoch)
    if a.mode == "gate_judge":
        return gate_judge(dd, od, min_auc=a.min_auc)
    if a.mode == "assemble_judge":
        return assemble_judge(dd, od)
    if a.mode == "reranker_worker":
        return run_reranker_worker(dd, od, seeds=a.seeds, shard_prefix=a.shard_prefix, shard_size=a.shard_size, deadline_epoch=a.deadline_epoch)
    if a.mode == "gate_reranker":
        return gate_reranker(dd, od, min_auc=a.min_auc)
    if a.mode == "assemble_reranker":
        return assemble_reranker(dd, od)
    if a.mode == "finalize":
        return finalize(dd, od)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
