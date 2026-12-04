"""Fast Zero-Leakage Local 15-Fold CV & Ensemble Audit for EXP-011 (`joint_*` & `joint_pl_*`).

    .venv-gpu\\Scripts\\python.exe -m research.exp011_audit_local
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from research.ens_compare import exp004
from research.exp005_ensemble import _prob
from research.exp008_llm_emb_cv import INTERIM, _eval_split_auc, subsample_298_win_rate
from research.exp010_audit_local import eval_top_policies, fast_t55_eval
from research.exp012a_s2_tabular_cv import _venue_reweighted_t55
from research.finetune_cv import OUT, logit
from scripts.blend_exp006_local import discover_ctx_models
from scripts.blend_exp007_local import discover_kaggle_abs_models, load_local_exp007_models, strict_nested_q10_residual
from src.data import load_all
from src.validation import SEEDS


def _discover_exp011_models(idx: pd.MultiIndex, te_ids: np.ndarray) -> dict[str, tuple[pd.DataFrame, np.ndarray, np.ndarray]]:
    """Discover verified 15-fold OOF CSVs and aligned Test NPZs for joint_* / joint_pl_* presets."""
    out: dict[str, tuple[pd.DataFrame, np.ndarray, np.ndarray]] = {}
    for oof_p in sorted(OUT.glob("joint*_oof.csv")):
        stem = oof_p.name[: -len("_oof.csv")]
        npz_p = OUT / f"test_pred_{stem}.npz"
        if not npz_p.is_file():
            print(f"[SKIP] {stem}: missing {npz_p.name}", flush=True)
            continue
        df = pd.read_csv(oof_p).set_index(["seed", "fold", "id"]).sort_index()
        if not idx.isin(df.index).all():
            print(f"[SKIP] {stem}: OOF index missing canonical rows", flush=True)
            continue
        df = df.loc[idx]
        if not np.isfinite(df[["pb", "eg"]].to_numpy(float)).all():
            print(f"[SKIP] {stem}: non-finite OOF", flush=True)
            continue
        z = np.load(npz_p)
        if not np.array_equal(z["id"].astype(np.int64), te_ids) or not (np.isfinite(z["pb"]).all() and np.isfinite(z["eg"]).all()):
            print(f"[SKIP] {stem}: Test NPZ mismatch or non-finite", flush=True)
            continue
        pb_m = np.clip(df["pb"].to_numpy(np.float64), 1e-6, 1.0 - 1e-6)
        eg_m = df["eg"].to_numpy(np.float64)
        out[stem] = (df, logit(pb_m), eg_m)
    return out


def _fold_platt_calibrate(z_raw: np.ndarray, yb: np.ndarray, seeds_a: np.ndarray, folds_a: np.ndarray) -> np.ndarray:
    z_cal = np.zeros_like(z_raw, dtype=np.float64)
    for s in SEEDS:
        ms = seeds_a == s
        for f in range(5):
            mv = ms & (folds_a == f)
            mt = ms & (~mv)
            lr = LogisticRegression(C=10.0, max_iter=500).fit(z_raw[mt, None], yb[mt])
            z_cal[mv] = float(lr.coef_[0, 0]) * z_raw[mv] + float(lr.intercept_[0])
    return _prob(z_cal)


def main() -> int:
    t0 = time.time()
    tr, te = load_all(check=True)
    te_ids = te["id"].to_numpy(np.int64)
    all_meta = pd.concat(
        [tr[["id", "venue", "year", "title", "authors", "doi"]], te[["id", "venue", "year", "title", "authors", "doi"]]],
        ignore_index=True,
    )
    _, E4 = exp004()
    idx = E4.index
    idx_df = idx.to_frame(index=False)
    seeds_a = idx_df["seed"].to_numpy(int)
    folds_a = idx_df["fold"].to_numpy(int)
    ids_a = idx_df["id"].to_numpy(int)
    y_a = E4["label"].to_numpy(int)
    yb = (y_a > 1).astype(int)

    txt_df = pd.read_csv(INTERIM / "exp008_texts.csv")
    ha_map = dict(zip(txt_df["id"].to_numpy(int), txt_df["has_abs"].to_numpy(int)))
    ha = np.array([ha_map[int(i)] for i in ids_a], dtype=int) == 1

    # Discover EXP-011 models
    m11 = _discover_exp011_models(idx, te_ids)
    assert m11, "No verified EXP-011 joint_*_oof.csv + test_pred_*.npz found in outputs/research/!"

    # Load verified existing pillars
    ctx_models = discover_ctx_models(idx, E4, require_test=False, min_oof_auc=0.78)
    kaggle_abs = discover_kaggle_abs_models(idx, require_test=False, min_auc=0.75)
    local_007 = load_local_exp007_models(idx, require_test=False)
    eq10 = pd.read_pickle(OUT / "exp005_embed_q10_oof.pkl").loc[idx]
    eq_v2 = pd.read_pickle(OUT / "exp008_embed_q10_v2_oof.pkl").loc[idx]
    s2_lin_p = OUT / "exp012a_s2_text_lin_oof.pkl"
    eq_s2_p = OUT / "exp012a_embed_q10_s2_oof.pkl"
    s2_lin = pd.read_pickle(s2_lin_p).loc[idx] if s2_lin_p.is_file() else None
    eq_s2 = pd.read_pickle(eq_s2_p).loc[idx] if eq_s2_p.is_file() else None

    def _lz(m: pd.DataFrame) -> np.ndarray:
        return logit(np.clip(m.loc[idx, "pb"].to_numpy(float), 1e-6, 1.0 - 1e-6))

    def _eg(m: pd.DataFrame) -> np.ndarray:
        return m.loc[idx, "eg"].to_numpy(float)

    def _make_df(pb_v: np.ndarray, eg_v: np.ndarray) -> pd.DataFrame:
        d = E4.copy()
        d["pb"] = np.clip(np.asarray(pb_v, dtype=np.float64), 1e-6, 1.0 - 1e-6)
        d["eg"] = np.asarray(eg_v, dtype=np.float64)
        return d

    z_e4, g_e4 = _lz(E4), _eg(E4)
    z_ctx = np.mean([_lz(df) for df, _ in ctx_models.values()], axis=0)
    g_ctx = np.mean([_eg(df) for df, _ in ctx_models.values()], axis=0)
    z_sp, g_sp = _lz(kaggle_abs["exp007_abs_specter2"][0]), _eg(kaggle_abs["exp007_abs_specter2"][0])
    z_knn, g_knn = _lz(local_007["exp007_oa_ref_knn"][0]), _eg(local_007["exp007_oa_ref_knn"][0])
    z_eq10, g_eq10 = _lz(eq10), _eg(eq10)
    z_eq2, g_eq2 = _lz(eq_v2), _eg(eq_v2)
    z_q10_cl, g_q10_cl = strict_nested_q10_residual(tr, all_meta, idx_df, y_a)

    z_v2 = 0.30 * z_e4 + 0.32 * z_ctx + 0.18 * z_sp + 0.15 * z_eq10 + 0.05 * z_knn + 0.20 * z_q10_cl
    g_v2 = 0.30 * g_e4 + 0.32 * g_ctx + 0.18 * g_sp + 0.15 * g_eq10 + 0.05 * g_knn + 0.23 * g_q10_cl
    pb_v2 = _prob(z_v2)
    _, arr_v2 = fast_t55_eval(pb_v2, g_v2, seeds_a, folds_a, ids_a, y_a)

    base_z = 0.30 * z_e4 + 0.32 * z_ctx + 0.18 * z_sp + 0.15 * (0.5 * z_eq2 + 0.5 * (_lz(eq_s2) if eq_s2 is not None else z_eq2)) + 0.05 * z_knn + 0.20 * z_q10_cl
    base_g = 0.30 * g_e4 + 0.32 * g_ctx + 0.18 * g_sp + 0.15 * (0.5 * g_eq2 + 0.5 * (_eg(eq_s2) if eq_s2 is not None else g_eq2)) + 0.05 * g_knn + 0.23 * g_q10_cl
    if s2_lin is not None:
        base_z = 0.95 * base_z + 0.05 * _lz(s2_lin)
        base_g = 0.95 * base_g + 0.05 * _eg(s2_lin)

    print("=== TABLE 1: EXP-011 STANDALONE 15-FOLD MODELS ===")
    standalone_rows = []
    for stem, (df_m, zm, gm) in m11.items():
        aucs = _eval_split_auc(df_m, ha_map)
        cv_m, _ = fast_t55_eval(df_m["pb"].to_numpy(float), gm, seeds_a, folds_a, ids_a, y_a)
        tw_m = _venue_reweighted_t55(df_m)
        corr = float(np.corrcoef(zm, z_v2)[0, 1])
        row = {"model": stem, "aucs": {k: round(v, 4) for k, v in aucs.items()}, "T55": round(cv_m, 5), "TestW_T55": round(tw_m, 5), "corr_v2": round(corr, 4)}
        standalone_rows.append(row)
        print(
            f"  {stem:26s} | AUC={aucs['all']:.4f} (abs1={aucs['has_abs_1']:.4f} abs0={aucs['has_abs_0']:.4f}) | "
            f"cav={aucs['cav']:.4f} kr={aucs['kr']:.4f} lics={aucs['lics']:.4f} lpnmr={aucs['lpnmr']:.4f} | "
            f"T55={cv_m:.5f} TestW={tw_m:.5f} corr={corr:.3f}"
        )

    s1_keys = [k for k in m11 if not k.startswith("joint_pl_")]
    s2_keys = [k for k in m11 if k.startswith("joint_pl_")]

    composites: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    if s1_keys:
        composites["joint_s1_avg"] = (np.mean([m11[k][1] for k in s1_keys], axis=0), np.mean([m11[k][2] for k in s1_keys], axis=0))
    if s2_keys:
        composites["joint_pl_avg"] = (np.mean([m11[k][1] for k in s2_keys], axis=0), np.mean([m11[k][2] for k in s2_keys], axis=0))
    if s1_keys and s2_keys:
        z_both = 0.5 * composites["joint_s1_avg"][0] + 0.5 * composites["joint_pl_avg"][0]
        g_both = 0.5 * composites["joint_s1_avg"][1] + 0.5 * composites["joint_pl_avg"][1]
        composites["joint_s1_pl_eq"] = (z_both, g_both)

    cands: dict[str, tuple[np.ndarray, np.ndarray]] = {
        "EXP007_v2": (pb_v2, g_v2),
        "V4_S2Base": (_prob(base_z), base_g),
    }
    for cname, (zc, gc) in composites.items():
        for w in (0.15, 0.25, 0.35, 0.45, 0.55):
            zb = (1.0 - w) * base_z + w * zc
            gb = (1.0 - w) * base_g + w * gc
            cands[f"Base+{w:.2f}*{cname}"] = (_prob(zb), gb)
            cands[f"V2+{w:.2f}*{cname}"] = (_prob((1.0 - w) * z_v2 + w * zc), (1.0 - w) * g_v2 + w * gc)

    print("\n=== TABLE 2: FAST FixedT55 SCREEN ===")
    screen_rows = []
    for cname, (pbc, egc) in cands.items():
        cv_c, arr_c = fast_t55_eval(pbc, egc, seeds_a, folds_a, ids_a, y_a)
        d = arr_c - arr_v2
        sd = {str(s): round(float(d[s * 5 : (s + 1) * 5].mean()), 5) for s in SEEDS}
        tw_c = _venue_reweighted_t55(_make_df(pbc, egc))
        auc_c = float(roc_auc_score(yb, pbc))
        auc_1 = float(roc_auc_score(yb[ha], pbc[ha]))
        row = {"cand": cname, "T55": round(cv_c, 5), "TestW_T55": round(tw_c, 5), "delta_v2": round(float(d.mean()), 5), "wins_15": int((d > 0).sum()), "seed_d": sd, "auc": round(auc_c, 4), "auc_abs1": round(auc_1, 4)}
        screen_rows.append(row)
        print(f"  {cname:30s} | T55={cv_c:.5f} ({d.mean():+.5f}, {int((d>0).sum()):2d}/15) {sd} | TestW={tw_c:.5f} | AUC={auc_c:.4f}")

    # Test fold-isolated Platt pb calibration on best screened candidate + EXP007_v2
    best_row = max([r for r in screen_rows if r["cand"] != "EXP007_v2"], key=lambda r: r["T55"])
    best_pb, best_eg = cands[best_row["cand"]]
    cands[f"{best_row['cand']}+Platt"] = (_fold_platt_calibrate(logit(best_pb), yb, seeds_a, folds_a), best_eg)

    ranked = sorted([r for r in screen_rows if r["cand"] != "EXP007_v2"], key=lambda r: -r["T55"])
    top_names = ["EXP007_v2"] + [r["cand"] for r in ranked[:4]] + [f"{best_row['cand']}+Platt"]
    base_df = _make_df(pb_v2, g_v2)

    print("\n=== TABLE 3: TOP CANDIDATES FULL POLICY & 298-PAPER AUDIT ===")
    top_audit = []
    for cname in top_names:
        cdf = _make_df(*cands[cname])
        aucs = _eval_split_auc(cdf, ha_map)
        tw_c = _venue_reweighted_t55(cdf)
        pols = eval_top_policies(cdf)
        for pname in ("FixedT55", "P0_baseline", "P3_plugin_g1"):
            pr = pols[pname]
            d = pr["fold_scores"] - arr_v2
            sd = {str(s): round(float(d[s * 5 : (s + 1) * 5].mean()), 5) for s in SEEDS}
            win298, _ = subsample_298_win_rate(cdf, base_df, policy=pname, n_draws=210)
            row3 = {
                "cand": cname,
                "policy": pname,
                "honest": round(pr["honest"], 5),
                "TestW_T55": round(tw_c, 5),
                "delta_v2": round(float(d.mean()), 5),
                "wins_15": int((d > 0).sum()),
                "seed_d": sd,
                "win_298": round(win298, 4),
                "auc": round(aucs["all"], 4),
                "auc_abs1": round(aucs["has_abs_1"], 4),
            }
            top_audit.append(row3)
            print(
                f"  {cname:34s} + {pname:12s} | CV={pr['honest']:.5f} d={d.mean():+.5f} ({int((d>0).sum()):2d}/15) {sd} | "
                f"w298={win298*100:5.1f}% | AUC={aucs['all']:.4f}"
            )

    out_json = OUT / "exp011_local_audit.json"
    out_json.write_text(json.dumps({"standalone": standalone_rows, "screen": screen_rows, "top_audit": top_audit}, indent=2), encoding="utf-8")
    print(f"\nSaved {out_json} in {time.time() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        raise SystemExit(main())
