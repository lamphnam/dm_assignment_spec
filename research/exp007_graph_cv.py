"""Step 2 (EXP-007): 15-fold CV & full-train test inference for OpenAlex Citation/Graph/Taxonomy models.

    .venv-gpu\\Scripts\\python.exe -m research.exp007_graph_cv

Trains 4 strictly leak-free models across all 15 folds of src/validation.py (seeds 0, 1, 2):
  1. exp007_oa_ref_knn       (Bibliographic coupling + Direct citation + Topics + Co-Author propagation -> 4-head LogReg)
  2. exp007_oa_sparse_linear (Sparse TF-IDF over referenced_works + topics/concepts/keywords + authors + insts -> 4-head LogReg)
  3. exp007_oa_gbdt_noq10    (Pure OpenAlex Graph + Metadata -> 4-head Ordinal LightGBM, NO Q-10/id)
  4. exp007_oa_gbdt          (OpenAlex Graph + Metadata + Q-10 non-SVD features -> 4-head Ordinal LightGBM)

Saves 15-fold OOFs (`outputs/research/<name>_oof.pkl`) and full-train test predictions
(`outputs/research/test_pred_<name>.npz`, with `id, pb, eg, q2, q3, q4, q5`).
"""
from __future__ import annotations

import json
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from research.ens_compare import compare, exp004
from research.exp005_ensemble import _prob, build_compact_q10, nested_q10_residual
from research.finetune_cv import OUT, logit
from scripts.blend_exp006_local import discover_ctx_models
from src.data import VENUES, load_all
from src.features_openalex import (
    OpenAlexIndex,
    build_fold_graph_matrices,
    compute_graph_features_split,
    fit_predict_ordinal_logreg,
)
from src.features_q10 import Q10FeatureExtractor, StaticMetaIndex
from src.validation import SEEDS, folds, scored_mask


def fit_predict_ordinal_lgbm(Xtr: np.ndarray, ytr: np.ndarray, Xva: np.ndarray, seed: int) -> np.ndarray:
    params = dict(
        max_depth=4,
        num_leaves=15,
        min_child_samples=30,
        learning_rate=0.03,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.7,
        reg_alpha=2.0,
        reg_lambda=15.0,
        n_estimators=220,
        n_jobs=4,
        verbose=-1,
    )
    qs = np.zeros((Xva.shape[0], 4), dtype=np.float64)
    for j, thr in enumerate((2, 3, 4, 5)):
        clf = lgb.LGBMClassifier(**params, random_state=seed + 10 * j)
        clf.fit(Xtr, (ytr >= thr).astype(int))
        qs[:, j] = clf.predict_proba(Xva)[:, 1]
    return qs


def _make_oof_rows(seed: int, fold: int, v_df: pd.DataFrame, qs: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame({
        "seed": int(seed),
        "fold": int(fold),
        "id": v_df["id"].to_numpy(int),
        "label": v_df["label"].to_numpy(int),
        "venue": v_df["venue"].astype(object).to_numpy(),
        "pb": qs[:, 0],
        "eg": qs.mean(axis=1),
        "q2": qs[:, 0],
        "q3": qs[:, 1],
        "q4": qs[:, 2],
        "q5": qs[:, 3],
    })


def _save_test_npz(stem: str, te_ids: np.ndarray, qs: np.ndarray) -> None:
    np.savez(
        OUT / f"test_pred_{stem}.npz",
        id=te_ids.astype(np.int64),
        pb=qs[:, 0].astype(np.float64),
        eg=qs.mean(axis=1).astype(np.float64),
        q2=qs[:, 0].astype(np.float64),
        q3=qs[:, 1].astype(np.float64),
        q4=qs[:, 2].astype(np.float64),
        q5=qs[:, 3].astype(np.float64),
    )


def print_venue_aucs(name: str, df_oof: pd.DataFrame) -> dict[str, float]:
    yb = (df_oof["label"] > 1).to_numpy(int)
    pb = df_oof["pb"].to_numpy(float)
    aucs = {"all": float(roc_auc_score(yb, pb))}
    parts = [f"all={aucs['all']:.4f}"]
    for v in ("cav", "kr", "lics", "lpnmr"):
        m = (df_oof["venue"] == v).to_numpy()
        aucs[v] = float(roc_auc_score(yb[m], pb[m]))
        parts.append(f"{v}={aucs[v]:.4f}")
    print(f"  [AUC by venue] {name:24s}: " + "  ".join(parts), flush=True)
    return aucs


def pick_best_sparse_C(oa_idx: OpenAlexIndex, tr: pd.DataFrame) -> float:
    """Tune C in {0.3, 1.0, 3.0} on Seed 0 OOF AUC (overall + lics/cav)."""
    best_c, best_auc = 1.0, -1.0
    print("Tuning sparse_linear C on Seed 0...", flush=True)
    for c_val in (0.3, 1.0, 3.0):
        parts = []
        for k, (ia, iv) in enumerate(folds(tr, 0)):
            f_df = tr.iloc[ia]
            v_df = tr.iloc[iv]
            v_df = v_df[scored_mask(v_df)]
            Xtr_s = oa_idx.sparse_rows(f_df["id"])
            Xva_s = oa_idx.sparse_rows(v_df["id"])
            qs = fit_predict_ordinal_logreg(Xtr_s, f_df["label"].to_numpy(int), Xva_s, C=c_val, standardize=False, max_iter=1500, seed=0)
            parts.append(_make_oof_rows(0, k, v_df, qs))
        df_s0 = pd.concat(parts, ignore_index=True)
        yb = (df_s0["label"] > 1).to_numpy()
        auc_all = float(roc_auc_score(yb, df_s0["pb"]))
        m_lc = df_s0["venue"].isin(["lics", "cav"]).to_numpy()
        auc_lc = float(roc_auc_score(yb[m_lc], df_s0.loc[m_lc, "pb"]))
        print(f"  C={c_val:<4.1f} -> Seed0 AUC={auc_all:.4f} (lics+cav={auc_lc:.4f})", flush=True)
        if auc_all > best_auc:
            best_auc = auc_all
            best_c = c_val
    print(f"Selected C={best_c:.1f} for 15-fold oa_sparse_linear.\n", flush=True)
    return best_c


def main() -> int:
    t0 = time.time()
    tr, te = load_all(check=True)
    all_meta = pd.concat(
        [tr[["id", "venue", "year", "title", "authors", "doi"]], te[["id", "venue", "year", "title", "authors", "doi"]]],
        ignore_index=True,
    )

    oa_idx = OpenAlexIndex.build(all_meta)
    s_idx = StaticMetaIndex.build(all_meta)
    print(f"Indices built in {time.time() - t0:.1f}s (X_sparse shape={oa_idx.X_sparse_all.shape})", flush=True)

    best_sparse_c = pick_best_sparse_C(oa_idx, tr)

    knn_static_cols = ["oa_matched", "oa_has_refs", "oa_has_abs"] + [f"oa_venue_{v}" for v in VENUES]
    knn_static_mat = oa_idx.static_df[knn_static_cols].to_numpy(np.float32)

    stems = ("exp007_oa_ref_knn", "exp007_oa_sparse_linear", "exp007_oa_gbdt_noq10", "exp007_oa_gbdt")
    buckets: dict[str, list[pd.DataFrame]] = {k: [] for k in stems}

    for seed in SEEDS:
        for k, (ia, iv) in enumerate(folds(tr, seed)):
            tf = time.time()
            f_df = tr.iloc[ia]
            v_df = tr.iloc[iv]
            v_df = v_df[scored_mask(v_df)]
            ytr = f_df["label"].to_numpy(int)

            # Graph propagation (inner 5-fold OOF for f_df, full f_df for v_df)
            prop_tr, prop_va, gbdt_tr_oa, gbdt_va_oa = build_fold_graph_matrices(oa_idx, f_df, v_df, inner_seed=42 + seed)

            # 1. oa_ref_knn
            Xtr_knn = np.hstack([prop_tr, knn_static_mat[oa_idx.idx_of(f_df["id"])]])
            Xva_knn = np.hstack([prop_va, knn_static_mat[oa_idx.idx_of(v_df["id"])]])
            qs_knn = fit_predict_ordinal_logreg(Xtr_knn, ytr, Xva_knn, C=0.2, standardize=True, seed=seed)
            buckets["exp007_oa_ref_knn"].append(_make_oof_rows(seed, k, v_df, qs_knn))

            # 2. oa_sparse_linear
            Xtr_sp = oa_idx.sparse_rows(f_df["id"])
            Xva_sp = oa_idx.sparse_rows(v_df["id"])
            qs_sp = fit_predict_ordinal_logreg(Xtr_sp, ytr, Xva_sp, C=best_sparse_c, standardize=False, max_iter=1500, seed=seed)
            buckets["exp007_oa_sparse_linear"].append(_make_oof_rows(seed, k, v_df, qs_sp))

            # 3. oa_gbdt_noq10
            qs_gb_noq = fit_predict_ordinal_lgbm(gbdt_tr_oa, ytr, gbdt_va_oa, seed=seed)
            buckets["exp007_oa_gbdt_noq10"].append(_make_oof_rows(seed, k, v_df, qs_gb_noq))

            # 4. oa_gbdt (+ compact non-SVD Q10 features)
            ext = Q10FeatureExtractor(s_idx).fit(f_df)
            Xtr_q10_df = ext.transform(f_df, loo=True)
            Xva_q10_df = ext.transform(v_df, loo=False)
            q10_cols = [c for c in Xtr_q10_df.columns if not c.startswith("svd_")]
            gbdt_tr_full = np.hstack([gbdt_tr_oa, Xtr_q10_df[q10_cols].to_numpy(np.float32)])
            gbdt_va_full = np.hstack([gbdt_va_oa, Xva_q10_df[q10_cols].to_numpy(np.float32)])
            qs_gb_full = fit_predict_ordinal_lgbm(gbdt_tr_full, ytr, gbdt_va_full, seed=seed)
            buckets["exp007_oa_gbdt"].append(_make_oof_rows(seed, k, v_df, qs_gb_full))

            print(f"seed {seed} fold {k} done in {time.time() - tf:.1f}s", flush=True)

    # Save OOFs
    _, E4 = exp004()
    idx = E4.index
    oofs: dict[str, pd.DataFrame] = {}
    for stem in stems:
        df_o = pd.concat(buckets[stem], ignore_index=True).set_index(["seed", "fold", "id"]).sort_index().loc[idx]
        df_o.to_pickle(OUT / f"{stem}_oof.pkl")
        oofs[stem] = df_o

    # Full-train test predictions (average across 3 seeds for GBDTs & inner-OOF stability)
    print("\nFitting full-train models for test predictions...", flush=True)
    y_all = tr["label"].to_numpy(int)
    te_ids = te["id"].to_numpy(int)

    # Sparse linear full train
    qs_te_sp = fit_predict_ordinal_logreg(oa_idx.sparse_rows(tr["id"]), y_all, oa_idx.sparse_rows(te["id"]), C=best_sparse_c, standardize=False, max_iter=1500, seed=0)
    _save_test_npz("exp007_oa_sparse_linear", te_ids, qs_te_sp)

    # Graph + GBDTs bagged across seeds 0, 1, 2
    qs_te_knn_sum = np.zeros((len(te), 4), dtype=np.float64)
    qs_te_gb_noq_sum = np.zeros((len(te), 4), dtype=np.float64)
    qs_te_gb_full_sum = np.zeros((len(te), 4), dtype=np.float64)
    for seed in SEEDS:
        prop_tr, prop_te, gbdt_tr_oa, gbdt_te_oa = build_fold_graph_matrices(oa_idx, tr, te, inner_seed=42 + seed)
        Xtr_knn = np.hstack([prop_tr, knn_static_mat[oa_idx.idx_of(tr["id"])]])
        Xte_knn = np.hstack([prop_te, knn_static_mat[oa_idx.idx_of(te["id"])]])
        qs_te_knn_sum += fit_predict_ordinal_logreg(Xtr_knn, y_all, Xte_knn, C=0.2, standardize=True, seed=seed)
        qs_te_gb_noq_sum += fit_predict_ordinal_lgbm(gbdt_tr_oa, y_all, gbdt_te_oa, seed=seed)

        ext_full = Q10FeatureExtractor(s_idx).fit(tr)
        Xtr_q10_df = ext_full.transform(tr, loo=True)
        Xte_q10_df = ext_full.transform(te, loo=False)
        q10_cols = [c for c in Xtr_q10_df.columns if not c.startswith("svd_")]
        gbdt_tr_full = np.hstack([gbdt_tr_oa, Xtr_q10_df[q10_cols].to_numpy(np.float32)])
        gbdt_te_full = np.hstack([gbdt_te_oa, Xte_q10_df[q10_cols].to_numpy(np.float32)])
        qs_te_gb_full_sum += fit_predict_ordinal_lgbm(gbdt_tr_full, y_all, gbdt_te_full, seed=seed)

    _save_test_npz("exp007_oa_ref_knn", te_ids, qs_te_knn_sum / len(SEEDS))
    _save_test_npz("exp007_oa_gbdt_noq10", te_ids, qs_te_gb_noq_sum / len(SEEDS))
    _save_test_npz("exp007_oa_gbdt", te_ids, qs_te_gb_full_sum / len(SEEDS))

    # Report standalone 15-fold results + per-venue AUCs
    print("\n=== STEP 2 STANDALONE 15-FOLD RESULTS (vs EXP-004) ===")
    summary: dict[str, dict] = {}
    for stem in stems:
        r = compare(stem, oofs[stem], E4)
        aucs = print_venue_aucs(stem, oofs[stem])
        r["venue_aucs"] = aucs
        summary[stem] = r

    # Quick StackQ blend check vs EXP-006 baseline
    print("\n=== QUICK BLEND GAIN CHECK ON EXP-006 StackQ(C=0.05) ===")
    idx_df = idx.to_frame(index=False)
    y = E4["label"].to_numpy(int)
    yb = (y > 1).astype(int)
    yg = (y - 1) / 4.0

    ctx_models = discover_ctx_models(idx, E4, require_test=False, min_oof_auc=0.78)
    eq10 = pd.read_pickle(OUT / "exp005_embed_q10_oof.pkl").loc[idx]
    lgb_o = pd.read_pickle(OUT / "exp005_tab_lgbm_oof.pkl").loc[idx]
    xgb_o = pd.read_pickle(OUT / "exp005_tab_xgb_oof.pkl").loc[idx]
    hgb_o = pd.read_pickle(OUT / "exp005_tab_hgb_oof.pkl").loc[idx]
    q10_df = build_compact_q10(idx)

    z_e4, g_e4 = logit(E4.pb.to_numpy()), E4.eg.to_numpy()
    z_eq10, g_eq10 = logit(np.clip(eq10.pb.to_numpy(), 1e-6, 1.0 - 1e-6)), eq10.eg.to_numpy()
    z_gbdt = np.mean([logit(np.clip(x.pb.to_numpy(), 1e-6, 1.0 - 1e-6)) for x in (lgb_o, xgb_o, hgb_o)], axis=0)
    g_gbdt = np.mean([x.eg.to_numpy() for x in (lgb_o, xgb_o, hgb_o)], axis=0)
    g_ctx_all = np.mean([df.eg.to_numpy() for df, _ in ctx_models.values()], axis=0)

    X_base = np.column_stack(
        [z_e4]
        + [logit(np.clip(ctx_models[k][0][qc].to_numpy(), 1e-6, 1.0 - 1e-6)) for k in sorted(ctx_models) for qc in ("q2", "q3", "q4", "q5")]
        + [z_eq10, z_gbdt, g_e4, g_ctx_all, g_eq10, g_gbdt, q10_df.to_numpy(float)]
    )

    from sklearn.linear_model import Ridge

    def eval_stack(X_mat: np.ndarray, label: str, C: float = 0.05) -> pd.DataFrame:
        pb_s, eg_s = np.zeros(len(y)), np.zeros(len(y))
        for s in SEEDS:
            ms = idx_df["seed"].to_numpy() == s
            for f in range(5):
                mv = ms & (idx_df["fold"].to_numpy() == f)
                mt = ms & (~mv)
                mu, sd = X_mat[mt].mean(0), X_mat[mt].std(0) + 1e-9
                Xtr, Xva = (X_mat[mt] - mu) / sd, (X_mat[mv] - mu) / sd
                pb_s[mv] = LogisticRegression(C=C, max_iter=1000).fit(Xtr, yb[mt]).predict_proba(Xva)[:, 1]
                eg_s[mv] = Ridge(alpha=200.0).fit(Xtr, yg[mt]).predict(Xva)
        df_c = E4.copy()
        df_c["pb"] = pb_s
        df_c["eg"] = eg_s
        summary[label] = compare(label, df_c, E4)
        print_venue_aucs(label, df_c)
        return df_c

    eval_stack(X_base, "Baseline EXP-006 StackQ(C=0.05)")
    for stem in stems:
        df_s = oofs[stem]
        X_add = np.column_stack(
            [X_base]
            + [logit(np.clip(df_s[qc].to_numpy(), 1e-6, 1.0 - 1e-6)) for qc in ("q2", "q3", "q4", "q5")]
            + [df_s["eg"].to_numpy()]
        )
        eval_stack(X_add, f"StackQ + {stem}")

    X_all3 = np.column_stack(
        [X_base]
        + [
            logit(np.clip(oofs[st][qc].to_numpy(), 1e-6, 1.0 - 1e-6))
            for st in ("exp007_oa_ref_knn", "exp007_oa_sparse_linear", "exp007_oa_gbdt_noq10", "exp007_oa_gbdt")
            for qc in ("q2", "q3", "q4", "q5")
        ]
    )
    eval_stack(X_all3, "StackQ + ALL Step2 OpenAlex (C=0.05)", C=0.05)
    eval_stack(X_all3, "StackQ + ALL Step2 OpenAlex (C=0.02)", C=0.02)

    (OUT / "exp007_step2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nStep 2 completed in {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=1):
        raise SystemExit(main())
