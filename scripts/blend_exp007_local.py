"""CPU-only 2nd-stage Meta-Stacker (StackQ-v2), Decision Policy Selection, Tie-Free Scaling & Submission Export for EXP-007.

    # Dry-run CV comparison (no submission written):
    .venv-gpu\\Scripts\\python.exe -m scripts.blend_exp007_local --dry-run

    # Generate final validated submission (+ optional SemGraph No-Q10 hedge):
    .venv-gpu\\Scripts\\python.exe -m scripts.blend_exp007_local --name exp007_v1 --write-hedge
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score

from research.ens_compare import compare, exp004
from research.exp005_ensemble import _prob, build_compact_q10, nested_q10_residual
from research.exp005_tabular_cv import fit_predict_hgb, fit_predict_lgbm, fit_predict_xgb
from research.exp006_policy_audit import P0_GRID, _calibrate_fold, plugin_select
from research.finetune_cv import OUT, logit
from scripts.blend_exp006_local import discover_ctx_models, fit_full_embed_q10
from scripts.finalize_from_oof import as_cv, best_threshold
from src.data import ROOT, load_all, sha256
from src.features_q10 import Q10FeatureExtractor, StaticMetaIndex
from src.metric import score_arrays, to_priority
from src.models import CompactQ10Residual, _compact_q10_matrix, _compact_q10_meta
from src.validation import SEEDS, folds, scored_mask


def to_priority_notie(order_score: np.ndarray, selected: np.ndarray, check_notie: bool = False) -> np.ndarray:
    """Monotonically map selected papers' ordering score into [1.0, 10.0] without upper clipping."""
    prio = np.zeros(len(order_score), dtype=np.float64)
    sel = np.asarray(selected, dtype=bool)
    if not sel.any():
        return prio
    vals = np.asarray(order_score[sel], dtype=np.float64)
    lo, hi = float(vals.min()), float(vals.max())
    span = max(hi - lo, 1e-12)
    prio[sel] = 1.0 + 9.0 * (vals - lo) / span
    if check_notie:
        # Ensure zero rounding collisions at 6 decimals while strictly preserving rank order
        n_sel = int(sel.sum())
        if len(np.unique([f"{v:.6f}" for v in prio[sel]])) < n_sel:
            ranks = np.argsort(np.argsort(vals, kind="mergesort"))
            # Add >= 2e-6 per rank step (still <= 0.0012 total span) so rounded 6-dec strings are strictly unique
            eps_vec = 2e-6 * ranks
            shifted = prio[sel] + eps_vec
            lo2, hi2 = float(shifted.min()), float(shifted.max())
            prio[sel] = 1.0 + 9.0 * (shifted - lo2) / max(hi2 - lo2, 1e-12)
        assert len(np.unique([f"{v:.6f}" for v in prio[sel]])) == n_sel, "Tie detected after notie scaling!"
    return prio


def discover_kaggle_abs_models(
    index: pd.Index,
    require_test: bool,
    min_auc: float = 0.75,
) -> dict[str, tuple[pd.DataFrame, dict | None]]:
    """Load Kaggle 15-fold `exp007_abs_*_oof.csv` (+ `test_pred_exp007_abs_*.npz`)."""
    found: dict[str, tuple[pd.DataFrame, dict | None]] = {}
    for p in sorted(OUT.glob("exp007_abs_*_oof.csv")):
        stem = p.stem[:-4]  # strip _oof
        if stem.endswith("_minilm"):
            continue
        df = pd.read_csv(p)
        if not {"seed", "fold", "id", "label", "venue", "pb", "eg", "q2", "q3", "q4", "q5"}.issubset(df.columns):
            print(f"[SKIP] {p.name}: missing expected columns", flush=True)
            continue
        df = df.set_index(["seed", "fold", "id"]).sort_index()
        if len(index.difference(df.index)) > 0:
            print(f"[SKIP] {p.name}: incomplete 15-fold coverage ({len(index.difference(df.index))} missing)", flush=True)
            continue
        aligned = df.loc[index]
        yb = (aligned["label"] > 1).to_numpy(int)
        auc = float(roc_auc_score(yb, aligned["pb"]))
        if auc < min_auc:
            print(f"[DROP] {stem}: OOF AUC {auc:.4f} < {min_auc:.2f}", flush=True)
            continue
        tp = OUT / f"test_pred_{stem}.npz"
        if require_test and not tp.exists():
            raise FileNotFoundError(f"Missing {tp} required for test inference of {stem}")
        test_d = dict(np.load(tp)) if tp.exists() else None
        found[stem] = (aligned, test_d)
    return found


def load_local_exp007_models(
    index: pd.Index,
    require_test: bool,
) -> dict[str, tuple[pd.DataFrame, dict | None]]:
    """Load local Step 2 and Branch 3A 15-fold OOF pickles + full-train test NPZs."""
    stems = (
        "exp007_oa_ref_knn",
        "exp007_oa_sparse_linear",
        "exp007_oa_gbdt_noq10",
        "exp007_oa_gbdt",
        "exp007_abs_emb",
    )
    out: dict[str, tuple[pd.DataFrame, dict | None]] = {}
    for stem in stems:
        op = OUT / f"{stem}_oof.pkl"
        tp = OUT / f"test_pred_{stem}.npz"
        if not op.exists():
            continue
        df = pd.read_pickle(op).loc[index]
        if require_test and not tp.exists():
            raise FileNotFoundError(f"Missing {tp}")
        test_d = dict(np.load(tp)) if tp.exists() else None
        out[stem] = (df, test_d)
    return out


def _q_logits(df_or_npz, cols=("q2", "q3", "q4", "q5")) -> list[np.ndarray]:
    return [logit(np.clip(np.asarray(df_or_npz[c], dtype=np.float64), 1e-6, 1.0 - 1e-6)) for c in cols]


def print_venue_aucs(name: str, df_oof: pd.DataFrame) -> dict[str, float]:
    yb = (df_oof["label"] > 1).to_numpy(int)
    pb = df_oof["pb"].to_numpy(float)
    out = {"all": float(roc_auc_score(yb, pb))}
    parts = [f"all={out['all']:.4f}"]
    for v in ("cav", "kr", "lics", "lpnmr"):
        m = (df_oof["venue"] == v).to_numpy()
        out[v] = float(roc_auc_score(yb[m], pb[m]))
        parts.append(f"{v}={out[v]:.4f}")
    print(f"  [Venue AUC] {name:34s}: " + "  ".join(parts), flush=True)
    return out


def eval_policies_15f(df_cand: pd.DataFrame) -> dict[str, dict]:
    """Evaluate nested P0_baseline and P3_plugin_scaled across all 15 folds."""
    idx_df = df_cand.index.to_frame(index=False)
    seeds_a = idx_df["seed"].to_numpy(int)
    folds_a = idx_df["fold"].to_numpy(int)
    ids_a = idx_df["id"].to_numpy(int)
    y_a = df_cand["label"].to_numpy(int)
    ven_a = df_cand["venue"].to_numpy()
    pb_a = df_cand["pb"].to_numpy(float)
    eg_a = df_cand["eg"].to_numpy(float)

    res: dict[str, dict] = {}
    for pname in ("P0_baseline", "FixedT55", "P3_plugin_g1", "P3_plugin_scaled"):
        fold_rows = []
        chosen_params = []
        for s in SEEDS:
            ms = seeds_a == s
            for k in range(5):
                mv = ms & (folds_a == k)
                mt = ms & (~mv)
                id_tr, y_tr, pb_tr, eg_tr = ids_a[mt], y_a[mt], pb_a[mt], eg_a[mt]
                id_va, y_va, pb_va, eg_va, ven_va = ids_a[mv], y_a[mv], pb_a[mv], eg_a[mv], ven_a[mv]

                if pname == "P0_baseline":
                    t_opt = float(max(P0_GRID, key=lambda t: score_arrays(id_tr, to_priority(eg_tr, pb_tr, float(t)), y_tr)[0]))
                    sel_va = pb_va >= t_opt
                    ord_va = eg_va
                    chosen_params.append(t_opt)
                elif pname == "FixedT55":
                    sel_va = pb_va >= 0.55
                    ord_va = eg_va
                    chosen_params.append(0.55)
                elif pname == "P3_plugin_g1":
                    _, p_cal_va, _, e_cal_va, _ = _calibrate_fold(pb_tr, eg_tr, y_tr, pb_va, eg_va)
                    sel_va = plugin_select(p_cal_va, e_cal_va, gamma=1.0)
                    ord_va = e_cal_va
                    chosen_params.append(1.0)
                else:
                    p_cal_tr, p_cal_va, e_cal_tr, e_cal_va, _ = _calibrate_fold(pb_tr, eg_tr, y_tr, pb_va, eg_va)
                    g_opt = float(
                        max(
                            (0.75, 0.85, 0.925, 1.0, 1.075, 1.15, 1.25),
                            key=lambda g: score_arrays(
                                id_tr, np.where(plugin_select(p_cal_tr, e_cal_tr, gamma=g), 1.0 + 9.0 * e_cal_tr, 0.0), y_tr
                            )[0],
                        )
                    )
                    sel_va = plugin_select(p_cal_va, e_cal_va, gamma=g_opt)
                    ord_va = e_cal_va
                    chosen_params.append(g_opt)

                prio_va = to_priority_notie(ord_va, sel_va)
                sc, qv, rv = score_arrays(id_va, prio_va, y_va)
                v_rec = {}
                for v in ("cav", "kr", "lics", "lpnmr"):
                    mv_v = (ven_va == v) & (y_va > 1)
                    v_rec[v] = float(sel_va[mv_v].mean()) if mv_v.any() else 0.0
                fold_rows.append(
                    {"seed": s, "fold": k, "score": sc, "Q": qv, "R": rv, "share": float(sel_va.mean()), "v_rec": v_rec}
                )
        scores = np.array([r["score"] for r in fold_rows])
        by_seed = {str(s): round(float(scores[s * 5 : (s + 1) * 5].mean()), 5) for s in SEEDS}
        v_rec_avg = {v: round(float(np.mean([r["v_rec"][v] for r in fold_rows])), 4) for v in ("cav", "kr", "lics", "lpnmr")}
        res[pname] = {
            "honest": float(scores.mean()),
            "std": float(scores.std(ddof=1)),
            "Q": float(np.mean([r["Q"] for r in fold_rows])),
            "R": float(np.mean([r["R"] for r in fold_rows])),
            "share": float(np.mean([r["share"] for r in fold_rows])),
            "by_seed_abs": by_seed,
            "fold_scores": scores,
            "med_param": float(np.median(chosen_params)),
            "venue_recall": v_rec_avg,
        }
    return res


def nested_stack(
    X_mat: np.ndarray,
    idx_df: pd.DataFrame,
    y: np.ndarray,
    C: float = 0.05,
    alpha: float = 200.0,
) -> tuple[np.ndarray, np.ndarray]:
    yb = (y > 1).astype(int)
    yg = (y - 1) / 4.0
    seeds_a = idx_df["seed"].to_numpy(int)
    folds_a = idx_df["fold"].to_numpy(int)
    pb_s = np.zeros(len(y), dtype=np.float64)
    eg_s = np.zeros(len(y), dtype=np.float64)
    for s in SEEDS:
        ms = seeds_a == s
        for f in range(5):
            mv = ms & (folds_a == f)
            mt = ms & (~mv)
            mu, sd = X_mat[mt].mean(0), X_mat[mt].std(0) + 1e-9
            Xtr, Xva = (X_mat[mt] - mu) / sd, (X_mat[mv] - mu) / sd
            pb_s[mv] = LogisticRegression(C=C, max_iter=1000).fit(Xtr, yb[mt]).predict_proba(Xva)[:, 1]
            eg_s[mv] = Ridge(alpha=alpha).fit(Xtr, yg[mt]).predict(Xva)
    return pb_s, eg_s


def nested_prior_stack(
    X_base: np.ndarray,
    groups: list[tuple[np.ndarray, float]],
    idx_df: pd.DataFrame,
    y: np.ndarray,
    C: float = 0.05,
    alpha: float = 200.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Nested 15-fold L2 stacker with per-group Bayesian prior scaling."""
    yb = (y > 1).astype(int)
    yg = (y - 1) / 4.0
    seeds_a = idx_df["seed"].to_numpy(int)
    folds_a = idx_df["fold"].to_numpy(int)
    pb_s = np.zeros(len(y), dtype=np.float64)
    eg_s = np.zeros(len(y), dtype=np.float64)
    for s in SEEDS:
        ms = seeds_a == s
        for f in range(5):
            mv = ms & (folds_a == f)
            mt = ms & (~mv)
            mu, sd = X_base[mt].mean(0), X_base[mt].std(0) + 1e-9
            tr_parts = [(X_base[mt] - mu) / sd]
            va_parts = [(X_base[mv] - mu) / sd]
            for Xg, sc in groups:
                if sc <= 0.0:
                    continue
                mg, sg = Xg[mt].mean(0), Xg[mt].std(0) + 1e-9
                tr_parts.append(sc * (Xg[mt] - mg) / sg)
                va_parts.append(sc * (Xg[mv] - mg) / sg)
            Xtr, Xva = np.hstack(tr_parts), np.hstack(va_parts)
            pb_s[mv] = LogisticRegression(C=C, max_iter=1000).fit(Xtr, yb[mt]).predict_proba(Xva)[:, 1]
            eg_s[mv] = Ridge(alpha=alpha).fit(Xtr, yg[mt]).predict(Xva)
    return pb_s, eg_s


def predict_prior_stack_test(
    X_base_fit: np.ndarray,
    groups_fit: list[tuple[np.ndarray, float]],
    X_base_te: np.ndarray,
    groups_te: list[tuple[np.ndarray, float]],
    y: np.ndarray,
    C: float = 0.05,
    alpha: float = 200.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit full-train L2 stacker with identical per-group prior scaling for Test inference."""
    yb = (y > 1).astype(int)
    yg = (y - 1) / 4.0
    mu, sd = X_base_fit.mean(0), X_base_fit.std(0) + 1e-9
    fit_parts = [(X_base_fit - mu) / sd]
    te_parts = [(X_base_te - mu) / sd]
    for (Xg_f, sc), (Xg_t, sc_t) in zip(groups_fit, groups_te):
        assert abs(sc - sc_t) < 1e-12
        if sc <= 0.0:
            continue
        mg, sg = Xg_f.mean(0), Xg_f.std(0) + 1e-9
        fit_parts.append(sc * (Xg_f - mg) / sg)
        te_parts.append(sc * (Xg_t - mg) / sg)
    Xtr, Xte = np.hstack(fit_parts), np.hstack(te_parts)
    clf = LogisticRegression(C=C, max_iter=1000).fit(Xtr, yb)
    reg = Ridge(alpha=alpha).fit(Xtr, yg)
    return clf.predict_proba(Xte)[:, 1], reg.predict(Xte)


def _abs_block(df_or_npz) -> np.ndarray:
    """Extract 5-column ordinal block [logit(q2..q5), eg] from OOF DataFrame or Test NPZ."""
    return np.column_stack(_q_logits(df_or_npz) + [np.asarray(df_or_npz["eg"], dtype=np.float64)])


def strict_nested_q10_residual(
    tr: pd.DataFrame,
    all_meta: pd.DataFrame,
    idx_df: pd.DataFrame,
    y: np.ndarray,
    C: float = 0.05,
    alpha: float = 100.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Zero-leakage nested Q-10 residual: inner 4-fold Q-10 inside outer-train only (never touches val fold)."""
    id_meta = _compact_q10_meta(all_meta)
    yb = (y > 1).astype(int)
    yg = (y - 1) / 4.0
    seeds_a = idx_df["seed"].to_numpy(int)
    folds_a = idx_df["fold"].to_numpy(int)
    ids_a = idx_df["id"].to_numpy(int)
    z_cl = np.zeros(len(y), dtype=np.float64)
    g_cl = np.zeros(len(y), dtype=np.float64)
    for s in SEEDS:
        s_folds = list(folds(tr, s))
        ms = seeds_a == s
        for k, (ia, iv) in enumerate(s_folds):
            mv = ms & (folds_a == k)
            mt = ms & (~mv)
            tr_mt_all = tr.iloc[ia]
            q10_mt_map: dict[int, np.ndarray] = {}
            for k2, (_, iv2) in enumerate(s_folds):
                if k2 == k:
                    continue
                iv2_set = set(tr.iloc[iv2]["id"].to_numpy(int))
                ref_in = tr_mt_all[~tr_mt_all["id"].isin(iv2_set)]
                q_in = tr.iloc[iv2]
                q_in = q_in[scored_mask(q_in)]
                mat_in = _compact_q10_matrix(id_meta, ref_in, q_in)
                for pid, row in zip(q_in["id"].to_numpy(int), mat_in):
                    q10_mt_map[int(pid)] = row
            Xtr = np.vstack([q10_mt_map[int(pid)] for pid in ids_a[mt]])
            v_df = tr.iloc[iv]
            v_df = v_df[scored_mask(v_df)]
            mat_va = _compact_q10_matrix(id_meta, tr_mt_all, v_df)
            va_map = {int(pid): row for pid, row in zip(v_df["id"].to_numpy(int), mat_va)}
            Xva = np.vstack([va_map[int(pid)] for pid in ids_a[mv]])
            mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
            clf = LogisticRegression(C=C, max_iter=500).fit((Xtr - mu) / sd, yb[mt])
            reg = Ridge(alpha=alpha).fit((Xtr - mu) / sd, yg[mt])
            p_v = clf.predict_proba((Xva - mu) / sd)[:, 1]
            z_cl[mv] = logit(np.clip(p_v, 1e-6, 1.0 - 1e-6)) - logit(float(yb[mt].mean()))
            g_cl[mv] = reg.predict((Xva - mu) / sd) - float(yg[mt].mean())
    return z_cl, g_cl


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="exp007_v1")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--cand", default="", help="explicit candidate key (default: best honest across candidates & policies)")
    ap.add_argument("--policy", default="", choices=["", "P0_baseline", "FixedT55", "P3_plugin_g1", "P3_plugin_scaled"])
    ap.add_argument("--min-abs-auc", type=float, default=0.75)
    ap.add_argument("--write-hedge", action="store_true", help="also write SemGraph_NoQ10 hedge CSV if CV >= 0.634")
    ap.add_argument("--sub-dir", default="submissions")
    a = ap.parse_args()

    tr, te = load_all(check=True)
    all_meta = pd.concat(
        [tr[["id", "venue", "year", "title", "authors", "doi"]], te[["id", "venue", "year", "title", "authors", "doi"]]],
        ignore_index=True,
    )
    _, E4 = exp004()
    idx = E4.index
    idx_df = idx.to_frame(index=False)
    y = E4.label.to_numpy(int)
    yb = (y > 1).astype(int)
    yg = (y - 1) / 4.0

    # Discover all models
    ctx_models = discover_ctx_models(idx, E4, require_test=not a.dry_run, min_oof_auc=0.78)
    local_007 = load_local_exp007_models(idx, require_test=not a.dry_run)
    kaggle_abs = discover_kaggle_abs_models(idx, require_test=not a.dry_run, min_auc=a.min_abs_auc)

    print(f"EXP-006 ctx models   ({len(ctx_models)}): {list(ctx_models)}", flush=True)
    print(f"Local EXP-007 models ({len(local_007)}): {list(local_007)}", flush=True)
    print(f"Kaggle abs_ft models ({len(kaggle_abs)}): {list(kaggle_abs)}", flush=True)

    if kaggle_abs:
        print("\n=== KAGGLE ABSTRACT+TOPICS STANDALONE 15-FOLD RESULTS ===")
        for k, (df_k, _) in kaggle_abs.items():
            compare(k, df_k, E4)
            print_venue_aucs(k, df_k)

    # Load EXP-005 tabular components
    eq10 = pd.read_pickle(OUT / "exp005_embed_q10_oof.pkl").loc[idx]
    lgb_o = pd.read_pickle(OUT / "exp005_tab_lgbm_oof.pkl").loc[idx]
    xgb_o = pd.read_pickle(OUT / "exp005_tab_xgb_oof.pkl").loc[idx]
    hgb_o = pd.read_pickle(OUT / "exp005_tab_hgb_oof.pkl").loc[idx]
    q10_df = build_compact_q10(idx)
    z_q10, g_q10 = nested_q10_residual(q10_df, y, idx_df)

    z_e4, g_e4 = logit(E4.pb.to_numpy()), E4.eg.to_numpy()
    z_eq10, g_eq10 = logit(np.clip(eq10.pb.to_numpy(), 1e-6, 1.0 - 1e-6)), eq10.eg.to_numpy()
    z_gbdt = np.mean([logit(np.clip(x.pb.to_numpy(), 1e-6, 1.0 - 1e-6)) for x in (lgb_o, xgb_o, hgb_o)], axis=0)
    g_gbdt = np.mean([x.eg.to_numpy() for x in (lgb_o, xgb_o, hgb_o)], axis=0)
    z_ctx_all = np.mean([logit(np.clip(df.pb.to_numpy(), 1e-6, 1.0 - 1e-6)) for df, _ in ctx_models.values()], axis=0)
    g_ctx_all = np.mean([df.eg.to_numpy() for df, _ in ctx_models.values()], axis=0)

    X_exp006 = np.column_stack(
        [z_e4]
        + [col for k in sorted(ctx_models) for col in _q_logits(ctx_models[k][0])]
        + [z_eq10, z_gbdt, g_e4, g_ctx_all, g_eq10, g_gbdt, q10_df.to_numpy(float)]
    )

    abs_ft_cols = [col for k in sorted(kaggle_abs) for col in _q_logits(kaggle_abs[k][0])]
    abs_ft_eg = [kaggle_abs[k][0]["eg"].to_numpy() for k in sorted(kaggle_abs)]
    abs_emb_cols = _q_logits(local_007["exp007_abs_emb"][0]) if "exp007_abs_emb" in local_007 else []
    graph_all_cols = [
        col
        for k in ("exp007_oa_ref_knn", "exp007_oa_gbdt")
        if k in local_007
        for col in _q_logits(local_007[k][0])
    ]
    graph_noq10_cols = [
        col
        for k in ("exp007_oa_ref_knn", "exp007_oa_sparse_linear", "exp007_oa_gbdt_noq10")
        if k in local_007
        for col in _q_logits(local_007[k][0])
    ]

    def make_df(pb: np.ndarray, eg: np.ndarray) -> pd.DataFrame:
        d = E4.copy()
        d["pb"] = np.asarray(pb, dtype=np.float64)
        d["eg"] = np.asarray(eg, dtype=np.float64)
        return d

    candidates: dict[str, dict] = {}

    # 1. Exact EXP-006 baselines
    pb_06s, eg_06s = nested_stack(X_exp006, idx_df, y, C=0.05, alpha=200.0)
    z_mix_06 = 0.5 * z_e4 + 0.5 * z_ctx_all + 0.35 * z_q10
    g_mix_06 = 0.5 * g_e4 + 0.5 * g_ctx_all + 0.40 * g_q10
    pb_06h = _prob(0.425 * z_mix_06 + 0.425 * logit(np.clip(pb_06s, 1e-6, 1.0 - 1e-6)) + 0.15 * z_eq10)
    eg_06h = 0.425 * g_mix_06 + 0.425 * eg_06s + 0.15 * g_eq10
    candidates["EXP006_HybQ"] = {"df": make_df(pb_06h, eg_06h), "X": None, "C": None, "alpha": None, "kind": "exp006_hybq"}
    candidates["EXP006_StackQ"] = {"df": make_df(pb_06s, eg_06s), "X": X_exp006, "C": 0.05, "alpha": 200.0, "kind": "stack"}

    # 2. Zero-leakage strictly non-negative EXP-007 additive blends (NO leaky StackQ / NO negative collinear weights)
    z_q10_cl, g_q10_cl = strict_nested_q10_residual(tr, all_meta, idx_df, y)
    has_abs3 = all(k in kaggle_abs for k in ("exp007_abs_specter2", "exp007_abs_scincl", "exp007_abs_roberta_large"))
    if has_abs3 and "exp007_oa_ref_knn" in local_007:
        z_sp_oof = logit(np.clip(kaggle_abs["exp007_abs_specter2"][0]["pb"].to_numpy(float), 1e-6, 1.0 - 1e-6))
        g_sp_oof = kaggle_abs["exp007_abs_specter2"][0]["eg"].to_numpy(float)
        z_sc_oof = logit(np.clip(kaggle_abs["exp007_abs_scincl"][0]["pb"].to_numpy(float), 1e-6, 1.0 - 1e-6))
        g_sc_oof = kaggle_abs["exp007_abs_scincl"][0]["eg"].to_numpy(float)
        z_rl_oof = logit(np.clip(kaggle_abs["exp007_abs_roberta_large"][0]["pb"].to_numpy(float), 1e-6, 1.0 - 1e-6))
        g_rl_oof = kaggle_abs["exp007_abs_roberta_large"][0]["eg"].to_numpy(float)
        z_knn_oof = logit(np.clip(local_007["exp007_oa_ref_knn"][0]["pb"].to_numpy(float), 1e-6, 1.0 - 1e-6))
        g_knn_oof = local_007["exp007_oa_ref_knn"][0]["eg"].to_numpy(float)

        pb_ch_sp = _prob(0.30 * z_e4 + 0.32 * z_ctx_all + 0.18 * z_sp_oof + 0.15 * z_eq10 + 0.05 * z_knn_oof + 0.20 * z_q10_cl)
        eg_ch_sp = 0.30 * g_e4 + 0.32 * g_ctx_all + 0.18 * g_sp_oof + 0.15 * g_eq10 + 0.05 * g_knn_oof + 0.23 * g_q10_cl
        candidates["CleanHyb_v2_Sp"] = {"df": make_df(pb_ch_sp, eg_ch_sp), "kind": "clean_hyb_v2_sp"}

        z_mx_oof = 0.65 * z_sp_oof + 0.25 * z_sc_oof + 0.10 * z_rl_oof
        g_mx_oof = 0.65 * g_sp_oof + 0.25 * g_sc_oof + 0.10 * g_rl_oof
        pb_ch_mx = _prob(0.30 * z_e4 + 0.32 * z_ctx_all + 0.18 * z_mx_oof + 0.15 * z_eq10 + 0.05 * z_knn_oof + 0.20 * z_q10_cl)
        eg_ch_mx = 0.30 * g_e4 + 0.32 * g_ctx_all + 0.18 * g_mx_oof + 0.15 * g_eq10 + 0.05 * g_knn_oof + 0.23 * g_q10_cl
        candidates["CleanHyb_v2_Mix"] = {"df": make_df(pb_ch_mx, eg_ch_mx), "kind": "clean_hyb_v2_mix"}

    # 3. Prior-scaled EXP-007 candidates (logged for comparison; uses StackQ)
    if has_abs3:
        X_sp_oof = _abs_block(kaggle_abs["exp007_abs_specter2"][0])
        X_sc_oof = _abs_block(kaggle_abs["exp007_abs_scincl"][0])
        X_rl_oof = _abs_block(kaggle_abs["exp007_abs_roberta_large"][0])
        grp_sp = [(X_sp_oof, 0.20)]
        pb_psp, eg_psp = nested_prior_stack(X_exp006, grp_sp, idx_df, y, C=0.05, alpha=200.0)
        candidates["PriorStackQ_v2_SpOnly"] = {
            "df": make_df(pb_psp, eg_psp),
            "groups": grp_sp,
            "C": 0.05,
            "alpha": 200.0,
            "kind": "prior_sp",
        }
        grp_abs3 = [(X_sp_oof, 0.20), (X_sc_oof, 0.08), (X_rl_oof, 0.05)]
        pb_pa3, eg_pa3 = nested_prior_stack(X_exp006, grp_abs3, idx_df, y, C=0.05, alpha=200.0)
        candidates["PriorStackQ_v2_Abs3"] = {
            "df": make_df(pb_pa3, eg_pa3),
            "groups": grp_abs3,
            "C": 0.05,
            "alpha": 200.0,
            "kind": "prior_abs3",
        }
        gr_keys = ("exp007_oa_ref_knn", "exp007_oa_sparse_linear", "exp007_oa_gbdt_noq10")
        if all(k in local_007 for k in gr_keys):
            X_gr_oof = np.column_stack([
                col
                for k in gr_keys
                for col in (
                    logit(np.clip(local_007[k][0]["pb"].to_numpy(float), 1e-6, 1.0 - 1e-6)),
                    local_007[k][0]["eg"].to_numpy(float),
                )
            ])
            grp_abs3_gr = [(X_sp_oof, 0.18), (X_sc_oof, 0.10), (X_rl_oof, 0.06), (X_gr_oof, 0.08)]
            pb_pag, eg_pag = nested_prior_stack(X_exp006, grp_abs3_gr, idx_df, y, C=0.05, alpha=200.0)
            candidates["PriorStackQ_v2_Abs3Gr"] = {
                "df": make_df(pb_pag, eg_pag),
                "groups": grp_abs3_gr,
                "C": 0.05,
                "alpha": 200.0,
                "kind": "prior_abs3_gr",
            }

    # 3. Representative flat-stack ablations (shown to overfit/dilute EXP-006 L2 budget in prior diagnostics)
    if abs_ft_cols or abs_emb_cols:
        X_abs = np.column_stack([X_exp006] + abs_ft_cols + abs_emb_cols)
        pb_c, eg_c = nested_stack(X_abs, idx_df, y, C=0.05, alpha=200.0)
        candidates["StackQ_v2_AbsOnly(C=0.05)"] = {
            "df": make_df(pb_c, eg_c),
            "X": X_abs,
            "C": 0.05,
            "alpha": 200.0,
            "kind": "stack_abs",
        }

    X_all = np.column_stack([X_exp006] + abs_ft_cols + abs_emb_cols + graph_all_cols)
    pb_a, eg_a = nested_stack(X_all, idx_df, y, C=0.02, alpha=200.0)
    candidates["StackQ_v2_All(C=0.02)"] = {
        "df": make_df(pb_a, eg_a),
        "X": X_all,
        "C": 0.02,
        "alpha": 200.0,
        "kind": "stack_all",
    }

    # 4. SemGraph_NoQ10 (Pure Semantic + OpenAlex Graph Hedge, ZERO Q-10/id features)
    if abs_ft_cols or abs_emb_cols or graph_noq10_cols:
        X_sem = np.column_stack([z_e4, g_e4] + abs_ft_cols + abs_emb_cols + graph_noq10_cols)
        pb_s, eg_s = nested_stack(X_sem, idx_df, y, C=0.05, alpha=200.0)
        candidates["SemGraph_NoQ10(C=0.05)"] = {
            "df": make_df(pb_s, eg_s),
            "X": X_sem,
            "C": 0.05,
            "alpha": 200.0,
            "kind": "sem_noq10",
        }

    # 5. Evaluate all candidates & policies against EXP006_HybQ P0 and EXP006_StackQ P3_plugin_g1
    base_pol = eval_policies_15f(candidates["EXP006_HybQ"]["df"])["P0_baseline"]
    base_scores = base_pol["fold_scores"]
    pols_06s = eval_policies_15f(candidates["EXP006_StackQ"]["df"])
    pol_06s_g1 = pols_06s["P3_plugin_g1"]

    print("\n=== ALL EXP-007 CANDIDATES & POLICIES (15-FOLD NESTED CV vs EXP006_HybQ P0 & StackQ P3_g1) ===")
    eval_table: list[dict] = []
    for cname, cinfo in candidates.items():
        df_c = cinfo["df"]
        auc_c = float(roc_auc_score(yb, df_c["pb"]))
        pols = eval_policies_15f(df_c)
        cinfo["policies"] = pols
        cinfo["auc"] = auc_c
        for pname, pr in pols.items():
            d = pr["fold_scores"] - base_scores
            d_g1 = pr["fold_scores"] - pol_06s_g1["fold_scores"]
            by_seed_d = {str(s): round(float(d[s * 5 : (s + 1) * 5].mean()), 5) for s in SEEDS}
            by_seed_g1 = {str(s): round(float(d_g1[s * 5 : (s + 1) * 5].mean()), 5) for s in SEEDS}
            eval_table.append({
                "cand": cname,
                "policy": pname,
                "auc": auc_c,
                "honest": pr["honest"],
                "delta_vs_06hybq": float(d.mean()),
                "delta_vs_06stq_g1": float(d_g1.mean()),
                "se": float(d.std(ddof=1) / math.sqrt(len(d))),
                "wins": int((d > 0).sum()),
                "wins_vs_g1": int((d_g1 > 0).sum()),
                "by_seed_d": by_seed_d,
                "by_seed_g1": by_seed_g1,
                "Q": pr["Q"],
                "R": pr["R"],
                "share": pr["share"],
                "med_param": pr["med_param"],
                "venue_recall": pr["venue_recall"],
            })
            print(
                f"{cname:26s} + {pname:16s} | AUC={auc_c:.4f} | honest={pr['honest']:.5f} "
                f"d06={d.mean():+.5f} ({int((d>0).sum()):2d}/15) dG1={d_g1.mean():+.5f} ({int((d_g1>0).sum()):2d}/15) | "
                f"Q={pr['Q']:.4f} R={pr['R']:.4f} sel={pr['share']:.3f}",
                flush=True,
            )

    # Pick winner among EXP-007 candidates (excluding EXP006 baselines unless --cand overrides)
    pool = [r for r in eval_table if not r["cand"].startswith("EXP006_")] or eval_table
    if a.cand:
        pool = [r for r in eval_table if r["cand"] == a.cand]
    if a.policy:
        pool = [r for r in pool if r["policy"] == a.policy]
    winner = max(pool, key=lambda r: r["honest"])

    print("\n=== WINNER & VENUE BREAKDOWN ===")
    print(
        f"Winner: {winner['cand']} + {winner['policy']} | AUC={winner['auc']:.4f} | honest={winner['honest']:.5f} "
        f"| d06={winner['delta_vs_06hybq']:+.5f} {winner['by_seed_d']} | dG1={winner['delta_vs_06stq_g1']:+.5f} ({winner['wins_vs_g1']}/15) {winner['by_seed_g1']}"
    )
    print_venue_aucs("EXP006_StackQ", candidates["EXP006_StackQ"]["df"])
    print_venue_aucs(winner["cand"], candidates[winner["cand"]]["df"])
    print("  [Venue Recall EXP006_StackQ+P3_g1]:", pol_06s_g1["venue_recall"])
    print(f"  [Venue Recall {winner['cand']}]:", winner["venue_recall"])

    if a.dry_run:
        print("\nDry run complete (no submission written).")
        return 0

    # Fit full-train test predictions & write validated submission(s)
    print("\nFitting full-train models for Test.csv inference...", flush=True)
    e4_te = np.load(ROOT / "outputs" / "exp004_ft_ens_v1" / "test_predictions.npz")
    te_ids = te["id"].to_numpy(dtype=np.int64)

    def _align_test_npz(td: dict) -> dict:
        src_ids = np.asarray(td["id"], dtype=np.int64)
        if np.array_equal(src_ids, te_ids):
            return td
        assert set(src_ids.tolist()) == set(te_ids.tolist()), "Test ID set mismatch!"
        pos = {int(pid): i for i, pid in enumerate(src_ids)}
        perm = np.array([pos[int(pid)] for pid in te_ids], dtype=np.int64)
        aligned = {}
        for key, val in td.items():
            arr = np.asarray(val)
            if arr.ndim == 1 and len(arr) == len(src_ids):
                aligned[key] = arr[perm]
            elif arr.ndim >= 2 and arr.shape[1] == len(src_ids):
                aligned[key] = arr[:, perm, ...]
            else:
                aligned[key] = arr
        return aligned

    assert np.array_equal(e4_te["id"], te_ids)
    for k in list(ctx_models):
        df_k, td = ctx_models[k]
        td = _align_test_npz(td)
        assert np.array_equal(td["id"], te_ids), f"ID mismatch in ctx model {k}"
        ctx_models[k] = (df_k, td)
    for k in list(kaggle_abs):
        df_k, td = kaggle_abs[k]
        td = _align_test_npz(td)
        assert np.array_equal(td["id"], te_ids), f"ID mismatch in kaggle_abs {k}"
        kaggle_abs[k] = (df_k, td)
    for k in list(local_007):
        df_k, td = local_007[k]
        if td is not None and "id" in td:
            td = _align_test_npz(td)
            assert np.array_equal(td["id"], te_ids), f"ID mismatch in local_007 {k}"
            local_007[k] = (df_k, td)

    z_e4_te = logit(np.clip(e4_te["pb"], 1e-6, 1.0 - 1e-6))
    g_e4_te = e4_te["eg"]

    z_ctx_te_all = np.mean([logit(np.clip(td["pb"], 1e-6, 1.0 - 1e-6)) for _, td in ctx_models.values()], axis=0)
    g_ctx_te_all = np.mean([td["eg"] for _, td in ctx_models.values()], axis=0)

    g_eq10_te, pb_eq10_te = fit_full_embed_q10(tr, te)
    z_eq10_te = logit(np.clip(pb_eq10_te, 1e-6, 1.0 - 1e-6))

    s_idx = StaticMetaIndex.build(
        pd.concat([tr[["id", "venue", "year", "title", "authors", "doi"]], te[["id", "venue", "year", "title", "authors", "doi"]]], ignore_index=True)
    )
    ext = Q10FeatureExtractor(s_idx).fit(tr)
    Xtr_df = ext.transform(tr, loo=True)
    Xte_df = ext.transform(te, loo=False)
    tcols = [c for c in Xtr_df.columns if not c.startswith("svd_")]
    ytr = tr["label"].to_numpy(int)
    g_lgb, p_lgb = fit_predict_lgbm(Xtr_df[tcols].to_numpy(np.float32), ytr, Xte_df[tcols].to_numpy(np.float32), seed=0)
    g_xgb, p_xgb = fit_predict_xgb(Xtr_df[tcols].to_numpy(np.float32), ytr, Xte_df[tcols].to_numpy(np.float32), seed=0)
    g_hgb, p_hgb = fit_predict_hgb(Xtr_df[tcols].to_numpy(np.float32), ytr, Xte_df[tcols].to_numpy(np.float32), seed=0)
    z_gbdt_te = np.mean([logit(np.clip(p, 1e-6, 1.0 - 1e-6)) for p in (p_lgb, p_xgb, p_hgb)], axis=0)
    g_gbdt_te = np.mean([g_lgb, g_xgb, g_hgb], axis=0)

    q10_te_mat = _compact_q10_matrix(_compact_q10_meta(all_meta), tr, te)
    X_exp006_te = np.column_stack(
        [z_e4_te]
        + [col for k in sorted(ctx_models) for col in _q_logits(ctx_models[k][1])]
        + [z_eq10_te, z_gbdt_te, g_e4_te, g_ctx_te_all, g_eq10_te, g_gbdt_te, q10_te_mat]
    )

    abs_ft_te_cols = [col for k in sorted(kaggle_abs) for col in _q_logits(kaggle_abs[k][1])]
    abs_ft_te_eg = [kaggle_abs[k][1]["eg"] for k in sorted(kaggle_abs)]
    abs_emb_te_cols = _q_logits(local_007["exp007_abs_emb"][1]) if "exp007_abs_emb" in local_007 else []
    graph_all_te_cols = [
        col
        for k in ("exp007_oa_ref_knn", "exp007_oa_gbdt")
        if k in local_007
        for col in _q_logits(local_007[k][1])
    ]
    graph_noq10_te_cols = [
        col
        for k in ("exp007_oa_ref_knn", "exp007_oa_sparse_linear", "exp007_oa_gbdt_noq10")
        if k in local_007
        for col in _q_logits(local_007[k][1])
    ]

    def predict_stack_test(X_fit: np.ndarray, X_te: np.ndarray, C: float, alpha: float) -> tuple[np.ndarray, np.ndarray]:
        mu, sd = X_fit.mean(0), X_fit.std(0) + 1e-9
        clf = LogisticRegression(C=C, max_iter=1000).fit((X_fit - mu) / sd, yb)
        reg = Ridge(alpha=alpha).fit((X_fit - mu) / sd, yg)
        return clf.predict_proba((X_te - mu) / sd)[:, 1], reg.predict((X_te - mu) / sd)

    def finalize_one(cand_key: str, pol_key: str, sub_name: str, med_param: float) -> int:
        cinfo = candidates[cand_key]
        kind = cinfo["kind"]
        if kind == "stack":
            pb_te, eg_te = predict_stack_test(cinfo["X"], X_exp006_te, cinfo["C"], cinfo["alpha"])
        elif kind == "prior_sp":
            groups_te = [(_abs_block(kaggle_abs["exp007_abs_specter2"][1]), 0.20)]
            pb_te, eg_te = predict_prior_stack_test(X_exp006, cinfo["groups"], X_exp006_te, groups_te, y, cinfo["C"], cinfo["alpha"])
        elif kind == "prior_abs3":
            groups_te = [
                (_abs_block(kaggle_abs["exp007_abs_specter2"][1]), 0.20),
                (_abs_block(kaggle_abs["exp007_abs_scincl"][1]), 0.08),
                (_abs_block(kaggle_abs["exp007_abs_roberta_large"][1]), 0.05),
            ]
            pb_te, eg_te = predict_prior_stack_test(X_exp006, cinfo["groups"], X_exp006_te, groups_te, y, cinfo["C"], cinfo["alpha"])
        elif kind == "prior_abs3_gr":
            X_gr_te = np.column_stack([
                col
                for k in ("exp007_oa_ref_knn", "exp007_oa_sparse_linear", "exp007_oa_gbdt_noq10")
                for col in (
                    logit(np.clip(np.asarray(local_007[k][1]["pb"], dtype=np.float64), 1e-6, 1.0 - 1e-6)),
                    np.asarray(local_007[k][1]["eg"], dtype=np.float64),
                )
            ])
            groups_te = [
                (_abs_block(kaggle_abs["exp007_abs_specter2"][1]), 0.18),
                (_abs_block(kaggle_abs["exp007_abs_scincl"][1]), 0.10),
                (_abs_block(kaggle_abs["exp007_abs_roberta_large"][1]), 0.06),
                (X_gr_te, 0.08),
            ]
            pb_te, eg_te = predict_prior_stack_test(X_exp006, cinfo["groups"], X_exp006_te, groups_te, y, cinfo["C"], cinfo["alpha"])
        elif kind == "stack_abs":
            X_te_m = np.column_stack([X_exp006_te] + abs_ft_te_cols + abs_emb_te_cols)
            pb_te, eg_te = predict_stack_test(cinfo["X"], X_te_m, cinfo["C"], cinfo["alpha"])
        elif kind == "stack_all":
            X_te_m = np.column_stack([X_exp006_te] + abs_ft_te_cols + abs_emb_te_cols + graph_all_te_cols)
            pb_te, eg_te = predict_stack_test(cinfo["X"], X_te_m, cinfo["C"], cinfo["alpha"])
        elif kind == "sem_noq10":
            X_te_m = np.column_stack([z_e4_te, g_e4_te] + abs_ft_te_cols + abs_emb_te_cols + graph_noq10_te_cols)
            pb_te, eg_te = predict_stack_test(cinfo["X"], X_te_m, cinfo["C"], cinfo["alpha"])
        elif kind in ("clean_hyb_v2_sp", "clean_hyb_v2_mix"):
            q10_mod = CompactQ10Residual(all_meta).fit(tr)
            g_q10_te, z_q10_te = q10_mod.predict(te)
            z_sp_te = logit(np.clip(np.asarray(kaggle_abs["exp007_abs_specter2"][1]["pb"], dtype=np.float64), 1e-6, 1.0 - 1e-6))
            g_sp_te = np.asarray(kaggle_abs["exp007_abs_specter2"][1]["eg"], dtype=np.float64)
            z_knn_te = logit(np.clip(np.asarray(local_007["exp007_oa_ref_knn"][1]["pb"], dtype=np.float64), 1e-6, 1.0 - 1e-6))
            g_knn_te = np.asarray(local_007["exp007_oa_ref_knn"][1]["eg"], dtype=np.float64)
            if kind == "clean_hyb_v2_sp":
                za_te, ga_te = z_sp_te, g_sp_te
            else:
                z_sc_te = logit(np.clip(np.asarray(kaggle_abs["exp007_abs_scincl"][1]["pb"], dtype=np.float64), 1e-6, 1.0 - 1e-6))
                g_sc_te = np.asarray(kaggle_abs["exp007_abs_scincl"][1]["eg"], dtype=np.float64)
                z_rl_te = logit(np.clip(np.asarray(kaggle_abs["exp007_abs_roberta_large"][1]["pb"], dtype=np.float64), 1e-6, 1.0 - 1e-6))
                g_rl_te = np.asarray(kaggle_abs["exp007_abs_roberta_large"][1]["eg"], dtype=np.float64)
                za_te = 0.65 * z_sp_te + 0.25 * z_sc_te + 0.10 * z_rl_te
                ga_te = 0.65 * g_sp_te + 0.25 * g_sc_te + 0.10 * g_rl_te
            pb_te = _prob(0.30 * z_e4_te + 0.32 * z_ctx_te_all + 0.18 * za_te + 0.15 * z_eq10_te + 0.05 * z_knn_te + 0.20 * z_q10_te)
            eg_te = 0.30 * g_e4_te + 0.32 * g_ctx_te_all + 0.18 * ga_te + 0.15 * g_eq10_te + 0.05 * g_knn_te + 0.23 * g_q10_te
        else:
            raise ValueError(f"Unsupported finalize kind: {kind}")

        df_oof = cinfo["df"]
        if pol_key in ("P3_plugin_g1", "P3_plugin_scaled"):
            gam = 1.0 if pol_key == "P3_plugin_g1" else med_param
            _, p_cal_te, _, e_cal_te, _ = _calibrate_fold(df_oof["pb"].to_numpy(), df_oof["eg"].to_numpy(), y, pb_te, eg_te)
            sel_te = plugin_select(p_cal_te, e_cal_te, gamma=gam)
            ord_te = e_cal_te
        elif pol_key == "FixedT55":
            sel_te = pb_te >= 0.55
            ord_te = eg_te
        else:
            sel_te = pb_te >= med_param
            ord_te = eg_te

        priority = to_priority_notie(ord_te, sel_te, check_notie=True)
        sub_path = ROOT / a.sub_dir / f"{sub_name}.csv"
        sub_path.parent.mkdir(parents=True, exist_ok=True)
        with open(sub_path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write("id,priority\n")
            for pid, pval in zip(te["id"], priority):
                fh.write(f"{pid},{pval:.6f}\n")

        out_dir = ROOT / "outputs" / sub_name
        out_dir.mkdir(parents=True, exist_ok=True)
        np.savez(out_dir / "test_predictions.npz", id=te["id"].to_numpy(), eg=ord_te, pb=pb_te, sel=sel_te.astype(np.int8))

        # Smoking-gun & Top-15 diagnostics
        watch_ids = (885, 1013, 1208, 2296, 2501, 1723, 1908, 2854, 2265, 1032, 1931, 2052, 2900)
        te_idx_map = {int(pid): i for i, pid in enumerate(te["id"].to_numpy(int))}
        print(f"\n[{sub_name}] Smoking-gun papers check:")
        for wid in watch_ids:
            j = te_idx_map[wid]
            print(f"  id={wid:4d} {te.iloc[j]['venue']:5s} sel={bool(sel_te[j])} pb={pb_te[j]:.3f} prio={priority[j]:.4f} | {te.iloc[j]['title'][:58]}")

        print(f"[{sub_name}] Top-10 highest priority papers:")
        top10 = np.argsort(-priority)[:10]
        for rk, j in enumerate(top10, 1):
            print(f"  #{rk:2d} id={te.iloc[j]['id']:4d} {te.iloc[j]['venue']:5s} prio={priority[j]:.6f} pb={pb_te[j]:.3f} | {te.iloc[j]['title'][:55]}")

        row_eval = next(r for r in eval_table if r["cand"] == cand_key and r["policy"] == pol_key)
        rep = {
            "name": sub_name,
            "cand": cand_key,
            "policy": pol_key,
            "med_param": med_param,
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "auc": row_eval["auc"],
            "cv_summary": row_eval["honest"],
            "Q": row_eval["Q"],
            "R": row_eval["R"],
            "share": row_eval["share"],
            "delta_vs_06hybq": row_eval["delta_vs_06hybq"],
            "by_seed_d": row_eval["by_seed_d"],
            "delta_vs_06stq_g1": row_eval["delta_vs_06stq_g1"],
            "wins_vs_g1": row_eval["wins_vs_g1"],
            "by_seed_g1": row_eval["by_seed_g1"],
            "venue_recall": row_eval["venue_recall"],
            "venue_aucs": print_venue_aucs(sub_name, df_oof),
            "test": {
                "n_selected": int(sel_te.sum()),
                "n_total": len(sel_te),
                "mean_pb": float(pb_te.mean()),
                "selected_by_venue": te.loc[sel_te, "venue"].value_counts().to_dict(),
            },
            "submission": {"path": str(sub_path.relative_to(ROOT)).replace("\\", "/"), "sha256": sha256(sub_path)},
            "env": {"python": platform.python_version(), "numpy": np.__version__, "sklearn": sklearn.__version__},
        }
        (out_dir / "report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print(f"wrote {rep['submission']['path']} sha256={rep['submission']['sha256'][:16]}... selected={rep['test']['n_selected']}/596")
        return subprocess.call([
            sys.executable, "-I", str(ROOT / "tools" / "validate_submission.py"),
            str(sub_path), "--test", str(ROOT / "data" / "raw" / "Test.csv"),
        ])

    rc = finalize_one(winner["cand"], winner["policy"], a.name, winner["med_param"])
    if rc != 0:
        return rc

    if a.write_hedge:
        sem_rows = [r for r in eval_table if r["cand"].startswith("SemGraph_NoQ10")]
        if sem_rows:
            best_sem = max(sem_rows, key=lambda r: r["honest"])
            if best_sem["honest"] >= 0.634:
                rc2 = finalize_one(best_sem["cand"], best_sem["policy"], f"{a.name}_sem_hedge", best_sem["med_param"])
                if rc2 != 0:
                    return rc2
            else:
                print(f"[INFO] SemGraph_NoQ10 honest={best_sem['honest']:.4f} < 0.634; skipping hedge CSV.")
    return 0


if __name__ == "__main__":
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=1):
        raise SystemExit(main())
