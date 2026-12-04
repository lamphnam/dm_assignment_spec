"""Zero-Leakage CPU Ablation (EXP-012b):
  1. Importance Weighting (`iclp=0.35`, `kr>=2024=0.50`) on `exp012a_embed_q10_s2`
  2. Fold-Isolated `pb` Calibration (`Platt`, `PureShift`, and `FixedShift -0.14`) + Decile ECE Audit

    .venv-gpu\\Scripts\\python.exe -m research.exp012b_iw_calib_ablation
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from threadpoolctl import threadpool_limits

from research.ens_compare import exp004
from research.exp005_ensemble import _prob
from research.exp008_llm_emb_cv import INTERIM, _eval_split_auc, load_aligned_emb, save_oof_and_test, subsample_298_win_rate
from research.exp010_audit_local import eval_top_policies, fast_t55_eval
from research.exp012a_s2_tabular_cv import _venue_reweighted_t55, fit_predict_embed_q10_s2
from research.finetune_cv import OUT, logit
from scripts.blend_exp006_local import discover_ctx_models
from scripts.blend_exp007_local import discover_kaggle_abs_models, load_local_exp007_models, strict_nested_q10_residual
from src.data import load_all
from src.features_q10 import Q10FeatureExtractor, StaticMetaIndex
from src.validation import SEEDS, folds, scored_mask


def _importance_weights(df: pd.DataFrame) -> np.ndarray:
    w = np.ones(len(df), dtype=np.float32)
    v = df["venue"].astype(str).to_numpy()
    y = df["year"].to_numpy(int)
    w[v == "iclp"] = 0.35
    w[(v == "kr") & (y >= 2024)] = 0.50
    return w


def _decile_ece(yb: np.ndarray, pb: np.ndarray) -> float:
    qs = np.quantile(pb, np.linspace(0.0, 1.0, 11))
    qs[0] -= 1e-6
    qs[-1] += 1e-6
    ece = 0.0
    n = len(yb)
    for lo, hi in zip(qs[:-1], qs[1:]):
        m = (pb > lo) & (pb <= hi)
        if m.any():
            ece += (m.sum() / n) * abs(float(pb[m].mean()) - float(yb[m].mean()))
    return float(ece)


def _best_shift_on_train(z_tr: np.ndarray, yb_tr: np.ndarray) -> float:
    grid = np.linspace(-0.6, 0.6, 121)
    best_b, best_ll = 0.0, 1e9
    for b in grid:
        p = np.clip(_prob(z_tr + b), 1e-6, 1.0 - 1e-6)
        ll = float(log_loss(yb_tr, p))
        if ll < best_ll:
            best_ll, best_b = ll, float(b)
    return best_b


def main() -> int:
    t0 = time.time()
    tr, te = load_all(check=True)
    all_meta = pd.concat(
        [tr[["id", "venue", "year", "title", "authors", "doi"]], te[["id", "venue", "year", "title", "authors", "doi"]]],
        ignore_index=True,
    )
    all_ids = all_meta["id"].to_numpy(np.int64)
    id_to_pos = {int(pid): i for i, pid in enumerate(all_ids)}
    s2_df = pd.read_csv(INTERIM / "exp012_texts_s2.csv").set_index("id")
    txt08_df = pd.read_csv(INTERIM / "exp008_texts.csv")
    ha_map = dict(zip(txt08_df["id"].to_numpy(int), txt08_df["has_abs"].to_numpy(int)))

    E_q4b = load_aligned_emb(INTERIM / "emb_exp008_qwen3_4b.npz", all_ids)
    E_bge = load_aligned_emb(INTERIM / "emb_exp008_bge_m3.npz", all_ids)
    llm_dense_all = np.hstack([0.8 * E_q4b, 0.6 * E_bge]).astype(np.float32)

    s_idx = StaticMetaIndex.build(all_meta)
    buckets_iw = []
    for seed in SEEDS:
        for k, (ia, iv) in enumerate(folds(tr, seed)):
            f_df = tr.iloc[ia]
            v_df = tr.iloc[iv]
            v_df = v_df[scored_mask(v_df)]

            ext = Q10FeatureExtractor(s_idx).fit(f_df)
            Xtr_q10 = ext.transform(f_df, loo=True).to_numpy(np.float32)
            Xva_q10 = ext.transform(v_df, loo=False).to_numpy(np.float32)
            tr_pos = np.array([id_to_pos[int(i)] for i in f_df["id"]], dtype=np.int32)
            va_pos = np.array([id_to_pos[int(i)] for i in v_df["id"]], dtype=np.int32)

            eg_iw, pb_iw = fit_predict_embed_q10_s2(
                f_df, v_df, Xtr_q10, Xva_q10, llm_dense_all[tr_pos], llm_dense_all[va_pos],
                s2_df.loc[f_df["id"].to_numpy(int)], s2_df.loc[v_df["id"].to_numpy(int)],
                seed=seed, C=0.35, sample_weight=_importance_weights(f_df),
            )
            buckets_iw.append(pd.DataFrame({
                "seed": seed, "fold": k, "id": v_df["id"].to_numpy(int),
                "label": v_df["label"].to_numpy(int), "venue": v_df["venue"].to_numpy(),
                "pb": pb_iw, "eg": eg_iw,
            }))

    df_iw = pd.concat(buckets_iw, ignore_index=True).set_index(["seed", "fold", "id"]).sort_index()

    _, E4 = exp004()
    idx = E4.index
    idx_df = idx.to_frame(index=False)
    seeds_a, folds_a, ids_a = idx_df["seed"].to_numpy(int), idx_df["fold"].to_numpy(int), idx_df["id"].to_numpy(int)
    y_a = E4["label"].to_numpy(int)
    yb = (y_a > 1).astype(int)

    df_eq_s2 = pd.read_pickle(OUT / "exp012a_embed_q10_s2_oof.pkl").loc[idx]
    df_iw = df_iw.loc[idx]

    cv_unw, _ = fast_t55_eval(df_eq_s2["pb"].to_numpy(float), df_eq_s2["eg"].to_numpy(float), seeds_a, folds_a, ids_a, y_a)
    cv_iw, _ = fast_t55_eval(df_iw["pb"].to_numpy(float), df_iw["eg"].to_numpy(float), seeds_a, folds_a, ids_a, y_a)
    tw_unw, tw_iw = _venue_reweighted_t55(df_eq_s2), _venue_reweighted_t55(df_iw)
    auc_unw = _eval_split_auc(df_eq_s2, ha_map)
    auc_iw = _eval_split_auc(df_iw, ha_map)

    print("=== PART 1: IMPORTANCE WEIGHTING ABLATION ===")
    print(f"  exp012a_embed_q10_s2 (unw) | AUC={auc_unw['all']:.4f} cav={auc_unw['cav']:.4f} lics={auc_unw['lics']:.4f} | T55={cv_unw:.5f} | TestW={tw_unw:.5f}")
    print(f"  exp012b_embed_q10_s2_iw    | AUC={auc_iw['all']:.4f} cav={auc_iw['cav']:.4f} lics={auc_iw['lics']:.4f} | T55={cv_iw:.5f} | TestW={tw_iw:.5f}")

    # Only save IW OOF + Test NPZ if it strictly beats unweighted on T55 or TestW_T55
    saved_iw = False
    if cv_iw > cv_unw or tw_iw > tw_unw:
        ext_full = Q10FeatureExtractor(s_idx).fit(tr)
        Xfull_tr = ext_full.transform(tr, loo=True).to_numpy(np.float32)
        Xfull_te = ext_full.transform(te, loo=False).to_numpy(np.float32)
        tr_fp = np.array([id_to_pos[int(i)] for i in tr["id"]], dtype=np.int32)
        te_fp = np.array([id_to_pos[int(i)] for i in te["id"]], dtype=np.int32)
        eg_iw_te, pb_iw_te = fit_predict_embed_q10_s2(
            tr, te, Xfull_tr, Xfull_te, llm_dense_all[tr_fp], llm_dense_all[te_fp],
            s2_df.loc[tr["id"].to_numpy(int)], s2_df.loc[te["id"].to_numpy(int)],
            seed=0, C=0.35, sample_weight=_importance_weights(tr),
        )
        save_oof_and_test("exp012b_embed_q10_s2_iw", buckets_iw, te, pb_iw_te, eg_iw_te, None)
        saved_iw = True
        print("  -> Saved exp012b_embed_q10_s2_iw OOF + Test NPZ (improved CV/TestW).", flush=True)

    # Reconstruct EXP007_v2 and CleanHyb_v3_EqV2 for calibration audit
    ctx_models = discover_ctx_models(idx, E4, require_test=False, min_oof_auc=0.78)
    kaggle_abs = discover_kaggle_abs_models(idx, require_test=False, min_auc=0.75)
    local_007 = load_local_exp007_models(idx, require_test=False)
    eq10 = pd.read_pickle(OUT / "exp005_embed_q10_oof.pkl").loc[idx]
    eq_v2 = pd.read_pickle(OUT / "exp008_embed_q10_v2_oof.pkl").loc[idx]

    def _lz(m): return logit(np.clip(m.loc[idx, "pb"].to_numpy(float), 1e-6, 1.0 - 1e-6))
    def _eg(m): return m.loc[idx, "eg"].to_numpy(float)
    z_e4, g_e4 = _lz(E4), _eg(E4)
    z_ctx = np.mean([_lz(df) for df, _ in ctx_models.values()], axis=0)
    g_ctx = np.mean([_eg(df) for df, _ in ctx_models.values()], axis=0)
    z_sp, g_sp = _lz(kaggle_abs["exp007_abs_specter2"][0]), _eg(kaggle_abs["exp007_abs_specter2"][0])
    z_knn, g_knn = _lz(local_007["exp007_oa_ref_knn"][0]), _eg(local_007["exp007_oa_ref_knn"][0])
    z_q10_cl, g_q10_cl = strict_nested_q10_residual(tr, all_meta, idx_df, y_a)

    z_007 = 0.30 * z_e4 + 0.32 * z_ctx + 0.18 * z_sp + 0.15 * _lz(eq10) + 0.05 * z_knn + 0.20 * z_q10_cl
    g_007 = 0.30 * g_e4 + 0.32 * g_ctx + 0.18 * g_sp + 0.15 * _eg(eq10) + 0.05 * g_knn + 0.23 * g_q10_cl
    z_v3 = 0.30 * z_e4 + 0.32 * z_ctx + 0.18 * z_sp + 0.15 * _lz(eq_v2) + 0.05 * z_knn + 0.20 * z_q10_cl
    g_v3 = 0.30 * g_e4 + 0.32 * g_ctx + 0.18 * g_sp + 0.15 * _eg(eq_v2) + 0.05 * g_knn + 0.23 * g_q10_cl

    print("\n=== PART 2: FOLD-ISOLATED CALIBRATION & ECE AUDIT ===")
    calib_rows = []
    for base_name, z_raw, g_raw in [("EXP007_v2", z_007, g_007), ("CleanHyb_v3_EqV2", z_v3, g_v3)]:
        pb_raw = _prob(z_raw)
        pb_platt = np.zeros_like(pb_raw)
        pb_shift = np.zeros_like(pb_raw)
        for s in SEEDS:
            ms = seeds_a == s
            for f in range(5):
                mv = ms & (folds_a == f)
                mt = ms & (~mv)
                lr = LogisticRegression(C=10.0, max_iter=500).fit(z_raw[mt, None], yb[mt])
                pb_platt[mv] = _prob(float(lr.coef_[0, 0]) * z_raw[mv] + float(lr.intercept_[0]))
                b_opt = _best_shift_on_train(z_raw[mt], yb[mt])
                pb_shift[mv] = _prob(z_raw[mv] + b_opt)
        pb_prior = _prob(z_raw - 0.14)

        df_base = E4.copy()
        df_base["pb"] = pb_raw
        df_base["eg"] = g_raw

        for cal_name, pbc in [("Raw", pb_raw), ("Platt_az_b", pb_platt), ("PureShift_b", pb_shift), ("FixedPrior_-0.14", pb_prior)]:
            cdf = E4.copy()
            cdf["pb"] = pbc
            cdf["eg"] = g_raw
            pols = eval_top_policies(cdf)
            tw = _venue_reweighted_t55(cdf)
            ece = _decile_ece(yb, pbc)
            brier = float(brier_score_loss(yb, pbc))
            wr, _ = subsample_298_win_rate(cdf, df_base, policy="FixedT55", n_draws=210)
            row = {
                "base": base_name,
                "cal": cal_name,
                "T55": round(pols["FixedT55"]["honest"], 5),
                "P0": round(pols["P0_baseline"]["honest"], 5),
                "P3": round(pols["P3_plugin_g1"]["honest"], 5),
                "TestW_T55": round(tw, 5),
                "ECE": round(ece, 4),
                "Brier": round(brier, 4),
                "wr298_vs_raw": round(wr, 4),
            }
            calib_rows.append(row)
            print(
                f"  {base_name:16s} [{cal_name:16s}] | T55={row['T55']:.5f} P0={row['P0']:.5f} P3={row['P3']:.5f} "
                f"TestW={row['TestW_T55']:.5f} | ECE={ece:.4f} Brier={brier:.4f} wr298={wr:.1%}"
            )

    summ = {
        "iw_ablation": {
            "unweighted": {"auc": round(auc_unw["all"], 4), "T55": round(cv_unw, 5), "TestW_T55": round(tw_unw, 5)},
            "importance_weighted": {"auc": round(auc_iw["all"], 4), "T55": round(cv_iw, 5), "TestW_T55": round(tw_iw, 5)},
            "saved_iw": saved_iw,
        },
        "calibration_audit": calib_rows,
    }
    out_json = OUT / "exp012b_iw_calib_summary.json"
    out_json.write_text(json.dumps(summ, indent=2), encoding="utf-8")
    print(f"\nSaved {out_json} in {time.time() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        raise SystemExit(main())
