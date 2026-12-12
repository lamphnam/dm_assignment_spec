"""EXP-021a: Zero-Leakage Same-Venue Few-Shot LLM Log-Prob Judge (Kaggle T4 x2, FP16).

Uses pretrained 4B-8B LLMs strictly via next-token log-probabilities over digits {'1'..'5'}
with 6 fold-isolated same-venue nearest neighbors as in-context examples (0% fine-tuning,
0% fold leakage, 0% test labels, 0% S2-TLDR).

CLI modes:
  --mode self_test  --data-dir <dir> --out-dir <dir>
  --mode run_preset --preset <name> --data-dir <dir> --out-dir <dir> [--deadline-epoch <ts>]
"""
from __future__ import annotations

import argparse
import gc
import json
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
SEEDS = (0, 1, 2)
K_SHOT = 6

LLM_PRESETS: dict[str, dict] = {
    "llmj21_qwen25_7b_toc": {
        "model_name": "Qwen/Qwen2.5-7B-Instruct",
        "text_col": "prompt_toc",
        "max_len": 1536,
        "bs": 8,
        "min_seed0_auc": 0.70,
        "min_rem_sec": 2100,
    },
    "llmj21_qwen3_8b_toc": {
        "model_name": "Qwen/Qwen3-8B",
        "text_col": "prompt_toc",
        "max_len": 1536,
        "bs": 8,
        "min_seed0_auc": 0.70,
        "min_rem_sec": 2400,
    },
    "llmj21_qwen25_7b_abs": {
        "model_name": "Qwen/Qwen2.5-7B-Instruct",
        "text_col": "prompt_abs",
        "max_len": 2304,
        "bs": 4,
        "min_seed0_auc": 0.70,
        "min_rem_sec": 3000,
    },
    "llmj21_qwen3_8b_abs": {
        "model_name": "Qwen/Qwen3-8B",
        "text_col": "prompt_abs",
        "max_len": 2304,
        "bs": 4,
        "min_seed0_auc": 0.70,
        "min_rem_sec": 3300,
    },
    "llmj21_olmo2_7b_toc": {
        "model_name": "allenai/OLMo-2-1124-7B-Instruct",
        "text_col": "prompt_toc",
        "max_len": 1536,
        "bs": 8,
        "min_seed0_auc": 0.70,
        "min_rem_sec": 2100,
    },
    "llmj21_phi4mini_toc": {
        "model_name": "microsoft/Phi-4-mini-instruct",
        "text_col": "prompt_toc",
        "max_len": 1536,
        "bs": 8,
        "min_seed0_auc": 0.70,
        "min_rem_sec": 1500,
    },
}

RUBRIC_HEADER = (
    "You are an expert AI, Logic, Knowledge Representation, and Formal Verification reviewer.\n"
    "Predict how strongly the target researcher wants to read the Target Paper (1 to 5):\n"
    "  1 = Not relevant / skip (pure abstract category/proof theory, niche algebra, preface/editorial/survey, off-topic)\n"
    "  2 = Marginal relevance\n"
    "  3 = Moderately relevant\n"
    "  4 = Highly relevant (practical KR/ASP/SAT/SMT/verification methods, tools, benchmarks, XAI, ML+logic)\n"
    "  5 = Core must-read paper\n"
    "Calibration must match the labeled same-venue similar papers below. "
    "Answer with ONLY a single digit (1, 2, 3, 4, or 5)."
)


def _free_gpu() -> None:
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _softmax_rows(logits: np.ndarray) -> np.ndarray:
    m = np.max(logits, axis=1, keepdims=True)
    e = np.exp(logits - m)
    return e / np.sum(e, axis=1, keepdims=True)


def _atomic_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.csv")
    df.to_csv(tmp, index=False, lineterminator="\n")
    os.replace(tmp, path)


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


def _score_fixed_t55(oof_df: pd.DataFrame) -> float:
    sc_list = []
    for (_, _), g in oof_df.groupby(["seed", "fold"], sort=True):
        pb = g["pb"].to_numpy(float)
        eg = g["eg"].to_numpy(float)
        sel = pb >= 0.55
        prio = np.zeros(len(g), dtype=np.float64)
        if sel.any():
            vals = eg[sel]
            lo, hi = float(vals.min()), float(vals.max())
            prio[sel] = 1.0 + 9.0 * (vals - lo) / max(hi - lo, 1e-12)
        sc_list.append(_score_arrays_vec(g["id"].to_numpy(int), prio, g["label"].to_numpy(int)))
    return float(np.mean(sc_list)) if sc_list else 0.0


class PromptContext:
    """Fast lookup container enforcing zero label/fold leakage in kNN prompt generation."""

    def __init__(self, data_dir: Path) -> None:
        self.df_txt = pd.read_csv(data_dir / "exp021_texts.csv")
        self.df_folds = pd.read_csv(data_dir / "folds_15.csv")
        knn = np.load(data_dir / "exp021_knn_sim.npz")

        self.knn_ids = knn["ids"].astype(np.int64)
        self.top_idx = knn["top_idx"].astype(np.int32)
        self.top_sim = knn["top_sim"].astype(np.float32)
        self.id_to_knn_pos = {int(pid): i for i, pid in enumerate(self.knn_ids)}

        self.id_to_row = {}
        for r in self.df_txt.itertuples(index=False):
            self.id_to_row[int(r.id)] = {
                "id": int(r.id),
                "split": str(r.split),
                "orig_pos": int(r.orig_pos),
                "venue": str(r.venue),
                "year": int(r.year),
                "label": int(r.label),
                "has_abs": int(r.has_abs),
                "prompt_toc": str(r.prompt_toc),
                "prompt_abs": str(r.prompt_abs),
            }

    def select_neighbors(self, target_id: int, forbidden_ids: set[int], k: int = K_SHOT) -> list[tuple[int, float]]:
        pos = self.id_to_knn_pos[int(target_id)]
        target_venue = self.id_to_row[int(target_id)]["venue"]
        chosen: list[tuple[int, float]] = []
        for j, sim in zip(self.top_idx[pos], self.top_sim[pos]):
            nid = int(self.knn_ids[int(j)])
            if nid == target_id or nid in forbidden_ids:
                continue
            nrow = self.id_to_row[nid]
            assert nrow["split"] == "train", f"Leakage: test id {nid} in neighbors!"
            assert nrow["venue"] == target_venue, f"Cross-venue neighbor {nid} ({nrow['venue']}) != {target_venue}"
            assert 1 <= nrow["label"] <= 5, f"Invalid label {nrow['label']} for neighbor {nid}"
            chosen.append((nid, float(sim)))
            if len(chosen) >= k:
                break
        assert len(chosen) == k, f"Expected {k} neighbors for id={target_id}, got {len(chosen)}"
        return chosen

    def build_prompt(self, target_id: int, text_col: str, forbidden_ids: set[int], trailing_space: bool) -> str:
        nbs = self.select_neighbors(target_id, forbidden_ids=forbidden_ids, k=K_SHOT)
        # Put closest neighbor closest to target paper (ascending similarity)
        nbs_ordered = list(reversed(nbs))
        parts = [RUBRIC_HEADER, ""]
        for rank_idx, (nid, sim) in enumerate(nbs_ordered, start=1):
            nr = self.id_to_row[nid]
            parts.append(f"Example {rank_idx} (sim={sim:.2f}):\n{nr[text_col]}\nRating: {nr['label']}\n")
        tr = self.id_to_row[int(target_id)]
        suffix = "Rating: " if trailing_space else "Rating:"
        parts.append(f"Target Paper:\n{tr[text_col]}\n{suffix}")
        return "\n".join(parts)


def resolve_digit_token_strategy(tok) -> tuple[list[int], bool]:
    """Detect whether tokenizer expects 'Rating: ' + '1' or 'Rating:' + ' 1' as exact 1-token boundary."""
    probe_body = "Example 1:\nTitle: Test\nRating: 4\n\nTarget Paper:\nTitle: Next\n"
    for trailing_space, digit_prefix in ((True, ""), (False, " ")):
        suffix = "Rating: " if trailing_space else "Rating:"
        p_ids = tok.encode(probe_body + suffix, add_special_tokens=False)
        tids: list[int] = []
        exact = True
        for d in range(1, 6):
            f_ids = tok.encode(probe_body + suffix + digit_prefix + str(d), add_special_tokens=False)
            if len(f_ids) != len(p_ids) + 1 or f_ids[:-1] != p_ids:
                exact = False
                break
            tids.append(int(f_ids[-1]))
        if exact and len(set(tids)) == 5:
            return tids, trailing_space

    # Fallback: direct single-token encoding of '1'..'5'
    tids = [int(tok.encode(str(d), add_special_tokens=False)[-1]) for d in range(1, 6)]
    if len(set(tids)) != 5:
        raise RuntimeError(f"Tokenizer could not resolve 5 distinct digit tokens: {tids}")
    return tids, True


def _logits_to_df(meta_rows: list[dict], raw_logits: np.ndarray) -> pd.DataFrame:
    probs = _softmax_rows(raw_logits.astype(np.float64))
    p2 = np.clip(1.0 - probs[:, 0], 1e-7, 1.0 - 1e-7)
    p3 = np.clip(probs[:, 2:].sum(axis=1), 1e-7, 1.0 - 1e-7)
    p4 = np.clip(probs[:, 3:].sum(axis=1), 1e-7, 1.0 - 1e-7)
    p5 = np.clip(probs[:, 4], 1e-7, 1.0 - 1e-7)
    weights = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float64)
    exp_r = probs @ weights
    eg = np.clip((exp_r - 1.0) / 4.0, 0.0, 1.0)
    logp_pos = np.log(np.clip(probs[:, 1:].sum(axis=1), 1e-9, 1.0))
    logp_neg = np.log(np.clip(probs[:, 0], 1e-9, 1.0))

    df_out = pd.DataFrame(meta_rows)
    df_out["pb"] = p2
    df_out["eg"] = eg
    df_out["q2"] = p2
    df_out["q3"] = p3
    df_out["q4"] = p4
    df_out["q5"] = p5
    df_out["exp_rating"] = exp_r
    df_out["logp_gap"] = logp_pos - logp_neg
    return df_out


def _score_prompts(
    model,
    tok,
    prompts: list[str],
    target_tids: list[int],
    max_len: int,
    init_bs: int,
    label_tag: str,
) -> np.ndarray:
    import torch

    n = len(prompts)
    tok_ids = tok(prompts, truncation=True, max_length=max_len, padding=False)["input_ids"]
    lengths = np.array([len(x) for x in tok_ids], dtype=np.int32)
    order = np.argsort(lengths, kind="mergesort")
    out_logits = np.zeros((n, len(target_tids)), dtype=np.float32)

    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    emb_dev = next(model.parameters()).device
    use_split_head = hasattr(model, "model") and hasattr(model, "lm_head")
    head_dev = model.lm_head.weight.device if use_split_head else emb_dev
    tid_t = torch.tensor(target_tids, dtype=torch.long)

    bs = max(1, int(init_bs))
    pos = 0
    t0 = time.time()
    next_log = 25
    while pos < n:
        bi = order[pos : pos + bs]
        cur_lists = [tok_ids[int(i)] for i in bi]
        max_l = max(len(x) for x in cur_lists)
        pad_l = max(8, ((max_l + 7) // 8) * 8)
        inp = torch.full((len(bi), pad_l), pad_id, dtype=torch.long)
        att = torch.zeros((len(bi), pad_l), dtype=torch.long)
        # Left-padding so final token is always column -1
        for r_i, ids in enumerate(cur_lists):
            l = len(ids)
            inp[r_i, pad_l - l :] = torch.tensor(ids, dtype=torch.long)
            att[r_i, pad_l - l :] = 1
        try:
            with torch.inference_mode():
                enc = {"input_ids": inp.to(emb_dev, non_blocking=True), "attention_mask": att.to(emb_dev, non_blocking=True)}
                if use_split_head:
                    last_h = model.model(**enc, use_cache=False).last_hidden_state[:, -1, :]
                    logits_b = model.lm_head(last_h.to(head_dev))[:, tid_t.to(head_dev)]
                else:
                    logits_b = model(**enc, use_cache=False).logits[:, -1, tid_t.to(head_dev)]
                out_logits[bi] = logits_b.float().cpu().numpy()
            pos += len(bi)
            pct = int(100.0 * pos / n)
            if pct >= next_log:
                print(f"  [{label_tag}] {pos}/{n} ({pct}%) in {time.time() - t0:.1f}s (bs={bs})", flush=True)
                next_log += 25
        except torch.cuda.OutOfMemoryError:
            _free_gpu()
            if bs <= 1:
                raise
            bs = max(1, bs // 2)
            print(f"  [OOM backoff] {label_tag} reducing bs -> {bs}", flush=True)
    return out_logits


def _load_llm_fp16(model_name: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=False)
    tok.padding_side = "left"
    tok.truncation_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    n_gpus = torch.cuda.device_count()
    dm = "auto" if n_gpus >= 2 else ({"": 0} if n_gpus == 1 else None)
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=dtype,
        device_map=dm,
        low_cpu_mem_usage=True,
        trust_remote_code=False,
    )
    model.eval()
    return tok, model


def _build_seed_oof_jobs(ctx: PromptContext, seed: int, text_col: str, trailing_space: bool) -> tuple[list[dict], list[str]]:
    df_s = ctx.df_folds[ctx.df_folds["seed"] == seed]
    meta_rows, prompts = [], []
    for k in range(5):
        va_ids = set(df_s.loc[df_s["fold"] == k, "id"].astype(int).tolist())
        va_sorted = sorted(va_ids)
        for pid in va_sorted:
            r = ctx.id_to_row[pid]
            if r["venue"] == "iclp":
                continue
            prompts.append(ctx.build_prompt(pid, text_col=text_col, forbidden_ids=va_ids, trailing_space=trailing_space))
            meta_rows.append({
                "seed": seed,
                "fold": k,
                "id": pid,
                "label": r["label"],
                "venue": r["venue"],
                "has_abs": r["has_abs"],
            })
    return meta_rows, prompts


def _build_test_jobs(ctx: PromptContext, text_col: str, trailing_space: bool) -> tuple[list[dict], list[str]]:
    te_df = ctx.df_txt[ctx.df_txt["split"] == "test"].sort_values("orig_pos")
    meta_rows, prompts = [], []
    for r in te_df.itertuples(index=False):
        pid = int(r.id)
        prompts.append(ctx.build_prompt(pid, text_col=text_col, forbidden_ids=set(), trailing_space=trailing_space))
        meta_rows.append({
            "orig_pos": int(r.orig_pos),
            "id": pid,
            "venue": str(r.venue),
            "has_abs": int(r.has_abs),
        })
    return meta_rows, prompts


def _assemble_preset(preset: str, data_dir: Path, out_dir: Path) -> dict | None:
    folds_dir = out_dir / "folds"
    oof_parts = []
    completed_seeds = []
    for s in SEEDS:
        p = folds_dir / f"{preset}_s{s}.csv"
        if p.is_file():
            oof_parts.append(pd.read_csv(p))
            completed_seeds.append(s)
    if not oof_parts:
        print(f"[ASSEMBLE] No seed OOF parts found for {preset}", flush=True)
        return None
    oof_df = pd.concat(oof_parts, ignore_index=True).sort_values(["seed", "fold", "id"]).reset_index(drop=True)
    _atomic_csv(oof_df, out_dir / f"oof_{preset}.csv")

    te_p = folds_dir / f"{preset}_test.csv"
    has_test = te_p.is_file()
    te_pb_abs1, te_pb_abs0 = float("nan"), float("nan")
    if has_test:
        te_df = pd.read_csv(te_p).sort_values("orig_pos").reset_index(drop=True)
        assert np.array_equal(te_df["orig_pos"].to_numpy(int), np.arange(596))
        _atomic_csv(te_df, out_dir / f"test_{preset}.csv")
        te_ha = te_df["has_abs"].to_numpy(int) == 1
        te_pb_abs1 = float(te_df.loc[te_ha, "pb"].mean())
        te_pb_abs0 = float(te_df.loc[~te_ha, "pb"].mean())

    yb = (oof_df["label"].to_numpy(int) > 1).astype(int)
    pb = oof_df["pb"].to_numpy(float)
    ha = oof_df["has_abs"].to_numpy(int) == 1
    aucs = {
        "all": float(roc_auc_score(yb, pb)),
        "has_abs_1": float(roc_auc_score(yb[ha], pb[ha])),
        "has_abs_0": float(roc_auc_score(yb[~ha], pb[~ha])),
    }
    for v in ("cav", "kr", "lics", "lpnmr"):
        mv = (oof_df["venue"] == v).to_numpy()
        aucs[v] = float(roc_auc_score(yb[mv], pb[mv]))
    cv_t55 = _score_fixed_t55(oof_df)

    summ = {
        "preset": preset,
        "model_name": LLM_PRESETS[preset]["model_name"],
        "text_col": LLM_PRESETS[preset]["text_col"],
        "completed_seeds": completed_seeds,
        "has_test": has_test,
        "aucs": {k: round(v, 4) for k, v in aucs.items()},
        "fixed_t55": round(cv_t55, 5),
        "oof_pb_abs1": round(float(pb[ha].mean()), 4),
        "oof_pb_abs0": round(float(pb[~ha].mean()), 4),
        "te_pb_abs1": round(te_pb_abs1, 4) if np.isfinite(te_pb_abs1) else None,
        "te_pb_abs0": round(te_pb_abs0, 4) if np.isfinite(te_pb_abs0) else None,
    }
    (out_dir / f"{preset}_summary.json").write_text(json.dumps(summ, indent=2), encoding="utf-8", newline="\n")
    print(
        f"[ASSEMBLE] {preset:22s} | seeds={completed_seeds} test={has_test} | "
        f"AUC={aucs['all']:.4f} (abs1={aucs['has_abs_1']:.4f}, abs0={aucs['has_abs_0']:.4f}, "
        f"lics={aucs['lics']:.4f}, cav={aucs['cav']:.4f}, kr={aucs['kr']:.4f}, lpnmr={aucs['lpnmr']:.4f}) | T55={cv_t55:.5f}",
        flush=True,
    )
    return summ


def run_preset(preset: str, data_dir: Path, out_dir: Path, deadline_epoch: float = 0.0) -> int:
    cfg = LLM_PRESETS[preset]
    folds_dir = out_dir / "folds"
    folds_dir.mkdir(parents=True, exist_ok=True)
    ctx = PromptContext(data_dir)
    t_start = time.time()

    print(f"\n=== EXP-021a LLM JUDGE: {preset} ({cfg['model_name']}, col={cfg['text_col']}) ===", flush=True)
    tok, model = _load_llm_fp16(cfg["model_name"])
    target_tids, trailing_space = resolve_digit_token_strategy(tok)
    print(f"Resolved digit token ids (1..5): {target_tids} (trailing_space={trailing_space})", flush=True)

    # Phase 1: Seed 0 OOF -> Gate check
    s0_path = folds_dir / f"{preset}_s0.csv"
    if not s0_path.is_file():
        meta0, prompts0 = _build_seed_oof_jobs(ctx, seed=0, text_col=cfg["text_col"], trailing_space=trailing_space)
        logits0 = _score_prompts(model, tok, prompts0, target_tids, cfg["max_len"], cfg["bs"], f"{preset}|s0")
        df0 = _logits_to_df(meta0, logits0)
        _atomic_csv(df0, s0_path)
    else:
        df0 = pd.read_csv(s0_path)

    yb0 = (df0["label"].to_numpy(int) > 1).astype(int)
    auc0 = float(roc_auc_score(yb0, df0["pb"].to_numpy(float)))
    print(f"[SEED0 GATE] {preset}: seed0_AUC={auc0:.4f} vs min={cfg['min_seed0_auc']:.4f}", flush=True)
    if auc0 < float(cfg["min_seed0_auc"]):
        print(f"[SEED0 GATE FAIL] Stopping {preset} early; saving partial summary.", flush=True)
        _assemble_preset(preset, data_dir, out_dir)
        del model, tok
        _free_gpu()
        return 0

    # Phase 2: Test set inference immediately after passing Seed-0 gate
    te_path = folds_dir / f"{preset}_test.csv"
    if not te_path.is_file() and (deadline_epoch <= 0 or time.time() < deadline_epoch):
        meta_te, prompts_te = _build_test_jobs(ctx, text_col=cfg["text_col"], trailing_space=trailing_space)
        logits_te = _score_prompts(model, tok, prompts_te, target_tids, cfg["max_len"], cfg["bs"], f"{preset}|test")
        _atomic_csv(_logits_to_df(meta_te, logits_te), te_path)

    # Phase 3: Remaining Seeds 1 & 2 (exact neighbor fold isolation under each seed)
    for s in (1, 2):
        sp = folds_dir / f"{preset}_s{s}.csv"
        if sp.is_file():
            continue
        if deadline_epoch > 0 and time.time() >= deadline_epoch - 300:
            print(f"[DEADLINE] Stopping before {preset} seed {s}.", flush=True)
            break
        ms, ps = _build_seed_oof_jobs(ctx, seed=s, text_col=cfg["text_col"], trailing_space=trailing_space)
        ls = _score_prompts(model, tok, ps, target_tids, cfg["max_len"], cfg["bs"], f"{preset}|s{s}")
        _atomic_csv(_logits_to_df(ms, ls), sp)

    del model, tok
    _free_gpu()
    _assemble_preset(preset, data_dir, out_dir)
    print(f"Finished {preset} in {(time.time() - t_start)/60.0:.1f} min.", flush=True)
    return 0


def self_test(data_dir: Path, out_dir: Path) -> int:
    sys.path.insert(0, str(ROOT / "tools"))
    import score as score_mod

    assert score_mod.selftest() == 0
    ctx = PromptContext(data_dir)
    assert len(ctx.df_txt) == 3090 and len(ctx.df_folds) == 7482
    assert ctx.top_idx.shape == (3090, 48) and ctx.top_sim.shape == (3090, 48)

    # Verify zero fold leakage, zero self-leakage, zero test-label leakage, zero TLDR across all prompts
    rng = np.random.default_rng(42)
    for s in SEEDS:
        df_s = ctx.df_folds[ctx.df_folds["seed"] == s]
        for k in range(5):
            va_ids = set(df_s.loc[df_s["fold"] == k, "id"].astype(int).tolist())
            sample_va = [pid for pid in sorted(va_ids) if ctx.id_to_row[pid]["venue"] != "iclp"]
            for pid in rng.choice(sample_va, size=min(10, len(sample_va)), replace=False):
                nbs = ctx.select_neighbors(int(pid), forbidden_ids=va_ids, k=K_SHOT)
                nb_ids = {nid for nid, _ in nbs}
                assert int(pid) not in nb_ids
                assert nb_ids.isdisjoint(va_ids), "Validation fold leaked into kNN prompt!"
                prm = ctx.build_prompt(int(pid), "prompt_toc", forbidden_ids=va_ids, trailing_space=True)
                assert "TLDR:" not in prm and "Target Paper:\n[" in prm

    te_meta, te_prompts = _build_test_jobs(ctx, "prompt_abs", trailing_space=True)
    assert len(te_meta) == 596 and len(te_prompts) == 596
    assert [m["orig_pos"] for m in te_meta] == list(range(596))
    for p in te_prompts[:25]:
        assert "TLDR:" not in p

    # Synthetic logits -> ordinal output calibration test
    raw = np.array([[4.0, 1.0, 0.0, -2.0, -3.0], [-3.0, -1.0, 0.5, 2.5, 3.0]], dtype=np.float32)
    df_syn = _logits_to_df([{"id": 1, "label": 1}, {"id": 2, "label": 5}], raw)
    assert df_syn.loc[1, "pb"] > df_syn.loc[0, "pb"]
    assert df_syn.loc[1, "eg"] > df_syn.loc[0, "eg"]
    assert np.all((df_syn[["q2", "q3", "q4", "q5"]].to_numpy() > 0) & (df_syn[["q2", "q3", "q4", "q5"]].to_numpy() < 1))
    print("SELF-TEST PASS", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["self_test", "run_preset"], required=True)
    ap.add_argument("--preset", choices=sorted(LLM_PRESETS.keys()))
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--deadline-epoch", type=float, default=0.0)
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "self_test":
        return self_test(data_dir, out_dir)
    if args.mode == "run_preset":
        assert args.preset, "--preset required for run_preset"
        return run_preset(args.preset, data_dir, out_dir, deadline_epoch=args.deadline_epoch)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
