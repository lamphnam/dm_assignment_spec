"""Fast Zero-Leakage Local 15-Fold (or Seed-0 fallback) Audit for EXP-012 (TAPE + Qwen2.5-14B Judge + Qwen3-Reranker-4B).

    .venv-gpu\\Scripts\\python.exe -m research.exp012_audit_local
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from research.ens_compare import exp004
from research.exp005_ensemble import _prob
from research.exp008_llm_emb_cv import INTERIM, _eval_split_auc, load_aligned_emb, save_oof_and_test, subsample_298_win_rate
from research.exp010_audit_local import eval_top_policies, fast_t55_eval
from research.exp012a_s2_tabular_cv import _make_s2_num, _venue_reweighted_t55
from research.exp012b_iw_calib_ablation import _importance_weights
from research.finetune_cv import OUT, logit
from scripts.blend_exp006_local import discover_ctx_models
from scripts.blend_exp007_local import discover_kaggle_abs_models, load_local_exp007_models, strict_nested_q10_residual, to_priority_notie
from src.data import load_all
from src.features_q10 import Q10FeatureExtractor, StaticMetaIndex
from src.metric import score_arrays
from src.models import GAIN, _identity
from src.validation import SEEDS, folds, scored_mask


def _eval_subset_t55(pb: np.ndarray, eg: np.ndarray, seeds_a: np.ndarray, folds_a: np.ndarray, ids_a: np.ndarray, y_a: np.ndarray, seeds_keep: list[int]) -> float:
    sc = []
    for s in seeds_keep:
        ms = seeds_a == s
        for f in range(5):
            mv = ms & (folds_a == f)
            if mv.any():
                sc.append(score_arrays(ids_a[mv], to_priority_notie(eg[mv], pb[mv] >= 0.55), y_a[mv])[0])
    return float(np.mean(sc)) if sc else 0.0


def _fit_fold_calibrated_meta(
    df_oof_raw: pd.DataFrame,
    feat_cols: list[str],
    te_feats: np.ndarray,
    seeds_keep: list[int],
    C: float = 0.5,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Fit zero-leakage multi+binary LogReg on raw LLM/reranker logits strictly inside outer-train."""
    idx_df = df_oof_raw.index.to_frame(index=False)
    seeds_a = idx_df["seed"].to_numpy(int)
    folds_a = idx_df["fold"].to_numpy(int)
    y_a = df_oof_raw["label"].to_numpy(int)
    X_oof = df_oof_raw[feat_cols].to_numpy(np.float64)

    pb_out = np.zeros(len(df_oof_raw), dtype=np.float64)
    eg_out = np.zeros(len(df_oof_raw), dtype=np.float64)

    for s in seeds_keep:
        ms = seeds_a == s
        for f in range(5):
            mv = ms & (folds_a == f)
            mt = ms & (~mv)
            sc = StandardScaler().fit(X_oof[mt])
            Xtr_s, Xva_s = sc.transform(X_oof[mt]), sc.transform(X_oof[mv])
            multi = LogisticRegression(C=C, max_iter=1500, random_state=s).fit(Xtr_s, y_a[mt])
            bin_m = LogisticRegression(C=C, max_iter=1500, random_state=s).fit(Xtr_s, y_a[mt] > 1)
            P = multi.predict_proba(Xva_s)
            full = np.zeros((int(mv.sum()), 5), dtype=np.float64)
            for j, c in enumerate(multi.classes_):
                full[:, c - 1] = P[:, j]
            eg_out[mv] = full @ GAIN
            pb_out[mv] = bin_m.predict_proba(Xva_s)[:, 1]

    # Full-train fit on Seed 0 unique rows (each unique scored train paper appears once in Seed 0)
    ms0 = seeds_a == seeds_keep[0]
    sc_full = StandardScaler().fit(X_oof[ms0])
    Xtr_f = sc_full.transform(X_oof[ms0])
    Xte_f = sc_full.transform(te_feats)
    multi_f = LogisticRegression(C=C, max_iter=1500, random_state=0).fit(Xtr_f, y_a[ms0])
    bin_f = LogisticRegression(C=C, max_iter=1500, random_state=0).fit(Xtr_f, y_a[ms0] > 1)
    P_te = multi_f.predict_proba(Xte_f)
    full_te = np.zeros((len(te_feats), 5), dtype=np.float64)
    for j, c in enumerate(multi_f.classes_):
        full_te[:, c - 1] = P_te[:, j]
    eg_te = full_te @ GAIN
    pb_te = bin_f.predict_proba(Xte_f)[:, 1]

    df_cal = df_oof_raw.copy()
    df_cal["pb"] = np.clip(pb_out, 1e-6, 1.0 - 1e-6)
    df_cal["eg"] = eg_out
    return df_cal, np.clip(pb_te, 1e-6, 1.0 - 1e-6), eg_te


def run_tape_models(
    tr: pd.DataFrame,
    te: pd.DataFrame,
    all_meta: pd.DataFrame,
    df_tape: pd.DataFrame,
    ha_map: dict[int, int],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    tape_idx = df_tape.set_index("id")
    tape_cols = [c for c in df_tape.columns if c != "id"]
    prob_cols = [c for c in tape_cols if c.endswith("_prob")]

    print("\n=== TAPE 8-CONCEPT UNIVARIATE AUCs (Non-ICLP Train) ===")
    tr_ni = tr[scored_mask(tr)]
    yb_ni = (tr_ni["label"].to_numpy(int) > 1).astype(int)
    t_vals = tape_idx.loc[tr_ni["id"].to_numpy(int)]
    for c in prob_cols:
        auc = float(roc_auc_score(yb_ni, t_vals[c].to_numpy(float)))
        print(f"  {c:22s} | AUC={auc:.4f} | mean_pos={t_vals[c].to_numpy(float)[yb_ni==1].mean():.3f} vs mean_neg={t_vals[c].to_numpy(float)[yb_ni==0].mean():.3f}")

    # 1. exp012_tape_lin (TAPE 16 features + venue OHE)
    buckets_tlin = []
    for seed in SEEDS:
        for k, (ia, iv) in enumerate(folds(tr, seed)):
            f_df, v_df = tr.iloc[ia], tr.iloc[iv]
            v_df = v_df[scored_mask(v_df)]
            Xtr_t = tape_idx.loc[f_df["id"].to_numpy(int), tape_cols].to_numpy(np.float32)
            Xva_t = tape_idx.loc[v_df["id"].to_numpy(int), tape_cols].to_numpy(np.float32)
            sc = StandardScaler().fit(Xtr_t)
            ohe = OneHotEncoder(handle_unknown="ignore").fit(f_df[["venue"]].astype(str))
            Xtr = np.hstack([sc.transform(Xtr_t), 0.5 * ohe.transform(f_df[["venue"]].astype(str)).toarray()])
            Xva = np.hstack([sc.transform(Xva_t), 0.5 * ohe.transform(v_df[["venue"]].astype(str)).toarray()])
            ytr = f_df["label"].to_numpy(int)
            multi = LogisticRegression(C=0.3, max_iter=1500, random_state=seed).fit(Xtr, ytr)
            bin_m = LogisticRegression(C=0.3, max_iter=1500, random_state=seed).fit(Xtr, ytr > 1)
            P = multi.predict_proba(Xva)
            full = np.zeros((len(v_df), 5), dtype=np.float64)
            for j, c in enumerate(multi.classes_):
                full[:, c - 1] = P[:, j]
            buckets_tlin.append(pd.DataFrame({
                "seed": seed, "fold": k, "id": v_df["id"].to_numpy(int),
                "label": v_df["label"].to_numpy(int), "venue": v_df["venue"].to_numpy(),
                "pb": bin_m.predict_proba(Xva)[:, 1], "eg": full @ GAIN,
            }))

    sc_f = StandardScaler().fit(tape_idx.loc[tr["id"].to_numpy(int), tape_cols].to_numpy(np.float32))
    ohe_f = OneHotEncoder(handle_unknown="ignore").fit(tr[["venue"]].astype(str))
    Xtr_f = np.hstack([sc_f.transform(tape_idx.loc[tr["id"].to_numpy(int), tape_cols].to_numpy(np.float32)), 0.5 * ohe_f.transform(tr[["venue"]].astype(str)).toarray()])
    Xte_f = np.hstack([sc_f.transform(tape_idx.loc[te["id"].to_numpy(int), tape_cols].to_numpy(np.float32)), 0.5 * ohe_f.transform(te[["venue"]].astype(str)).toarray()])
    m_f = LogisticRegression(C=0.3, max_iter=1500, random_state=0).fit(Xtr_f, tr["label"].to_numpy(int))
    b_f = LogisticRegression(C=0.3, max_iter=1500, random_state=0).fit(Xtr_f, tr["label"].to_numpy(int) > 1)
    Pf = m_f.predict_proba(Xte_f)
    full_f = np.zeros((len(te), 5), dtype=np.float64)
    for j, c in enumerate(m_f.classes_):
        full_f[:, c - 1] = Pf[:, j]
    df_tlin = save_oof_and_test("exp012_tape_lin", buckets_tlin, te, b_f.predict_proba(Xte_f)[:, 1], full_f @ GAIN, None)

    # 2. exp012_eq_s2_iw_tape (exp012b_embed_q10_s2_iw + 0.35 * scaled TAPE features)
    all_ids = all_meta["id"].to_numpy(np.int64)
    id_to_pos = {int(pid): i for i, pid in enumerate(all_ids)}
    s2_df = pd.read_csv(INTERIM / "exp012_texts_s2.csv").set_index("id")
    E_q4b = load_aligned_emb(INTERIM / "emb_exp008_qwen3_4b.npz", all_ids)
    E_bge = load_aligned_emb(INTERIM / "emb_exp008_bge_m3.npz", all_ids)
    llm_dense_all = np.hstack([0.8 * E_q4b, 0.6 * E_bge]).astype(np.float32)
    s_idx = StaticMetaIndex.build(all_meta)

    def _fit_pred_s2_iw_tape(f_df, v_df, Xtr_q10, Xva_q10, llm_tr, llm_va, seed_i, sw):
        s2_tr, s2_va = s2_df.loc[f_df["id"].to_numpy(int)], s2_df.loc[v_df["id"].to_numpy(int)]
        word = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, strip_accents="unicode").fit(f_df["title"])
        char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True, strip_accents="unicode", max_features=30000).fit(f_df["title"])
        cat = OneHotEncoder(handle_unknown="ignore").fit(f_df[["venue", "year"]].astype(str))
        auth = CountVectorizer(analyzer=_identity, binary=True, min_df=2).fit(f_df["authors"])
        v_tldr = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.85, sublinear_tf=True, strip_accents="unicode", max_features=20000).fit(s2_tr["s2_tldr"].fillna(""))
        v_abs = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_df=0.85, sublinear_tf=True, strip_accents="unicode", max_features=35000).fit(s2_tr["best_abs"].fillna(""))
        v_tag = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True).fit((s2_tr["s2_fields"].fillna("") + " " + s2_tr["s2_pubtypes"].fillna("")).str.strip())

        sc_q10 = StandardScaler().fit(Xtr_q10)
        sc_s2 = StandardScaler().fit(_make_s2_num(s2_tr))
        tp_tr = tape_idx.loc[f_df["id"].to_numpy(int), tape_cols].to_numpy(np.float32)
        tp_va = tape_idx.loc[v_df["id"].to_numpy(int), tape_cols].to_numpy(np.float32)
        sc_tp = StandardScaler().fit(tp_tr)

        Xtr_s = sparse.hstack([
            word.transform(f_df["title"]), char.transform(f_df["title"]), cat.transform(f_df[["venue", "year"]].astype(str)),
            auth.transform(f_df["authors"]), sparse.csr_matrix(0.25 * sc_q10.transform(Xtr_q10)), sparse.csr_matrix(llm_tr),
            0.55 * v_tldr.transform(s2_tr["s2_tldr"].fillna("")), 0.45 * v_abs.transform(s2_tr["best_abs"].fillna("")),
            0.30 * v_tag.transform((s2_tr["s2_fields"].fillna("") + " " + s2_tr["s2_pubtypes"].fillna("")).str.strip()),
            sparse.csr_matrix(0.25 * sc_s2.transform(_make_s2_num(s2_tr))),
            sparse.csr_matrix(0.35 * sc_tp.transform(tp_tr)),
        ]).tocsr()
        Xva_s = sparse.hstack([
            word.transform(v_df["title"]), char.transform(v_df["title"]), cat.transform(v_df[["venue", "year"]].astype(str)),
            auth.transform(v_df["authors"]), sparse.csr_matrix(0.25 * sc_q10.transform(Xva_q10)), sparse.csr_matrix(llm_va),
            0.55 * v_tldr.transform(s2_va["s2_tldr"].fillna("")), 0.45 * v_abs.transform(s2_va["best_abs"].fillna("")),
            0.30 * v_tag.transform((s2_va["s2_fields"].fillna("") + " " + s2_va["s2_pubtypes"].fillna("")).str.strip()),
            sparse.csr_matrix(0.25 * sc_s2.transform(_make_s2_num(s2_va))),
            sparse.csr_matrix(0.35 * sc_tp.transform(tp_va)),
        ]).tocsr()

        ytr = f_df["label"].to_numpy(int)
        multi = LogisticRegression(C=0.35, max_iter=3000, random_state=seed_i).fit(Xtr_s, ytr, sample_weight=sw)
        bin_m = LogisticRegression(C=0.35, max_iter=3000, random_state=seed_i).fit(Xtr_s, ytr > 1, sample_weight=sw)
        P = multi.predict_proba(Xva_s)
        full = np.zeros((len(v_df), 5), dtype=np.float64)
        for j, c in enumerate(multi.classes_):
            full[:, c - 1] = P[:, j]
        return full @ GAIN, bin_m.predict_proba(Xva_s)[:, 1]

    buckets_eqt = []
    for seed in SEEDS:
        for k, (ia, iv) in enumerate(folds(tr, seed)):
            f_df, v_df = tr.iloc[ia], tr.iloc[iv]
            v_df = v_df[scored_mask(v_df)]
            ext = Q10FeatureExtractor(s_idx).fit(f_df)
            Xtr_q10 = ext.transform(f_df, loo=True).to_numpy(np.float32)
            Xva_q10 = ext.transform(v_df, loo=False).to_numpy(np.float32)
            tr_p = np.array([id_to_pos[int(i)] for i in f_df["id"]], dtype=np.int32)
            va_p = np.array([id_to_pos[int(i)] for i in v_df["id"]], dtype=np.int32)
            eg_v, pb_v = _fit_pred_s2_iw_tape(f_df, v_df, Xtr_q10, Xva_q10, llm_dense_all[tr_p], llm_dense_all[va_p], seed, _importance_weights(f_df))
            buckets_eqt.append(pd.DataFrame({
                "seed": seed, "fold": k, "id": v_df["id"].to_numpy(int),
                "label": v_df["label"].to_numpy(int), "venue": v_df["venue"].to_numpy(),
                "pb": pb_v, "eg": eg_v,
            }))
    ext_full = Q10FeatureExtractor(s_idx).fit(tr)
    eg_te, pb_te = _fit_pred_s2_iw_tape(
        tr, te, ext_full.transform(tr, loo=True).to_numpy(np.float32), ext_full.transform(te, loo=False).to_numpy(np.float32),
        llm_dense_all[[id_to_pos[int(i)] for i in tr["id"]]], llm_dense_all[[id_to_pos[int(i)] for i in te["id"]]],
        0, _importance_weights(tr),
    )
    df_eqt = save_oof_and_test("exp012_eq_s2_iw_tape", buckets_eqt, te, pb_te, eg_te, None)
    return df_tlin, df_eqt


def main() -> int:
    t0 = time.time()
    tr, te = load_all(check=True)
    te_ids = te["id"].to_numpy(np.int64)
    all_meta = pd.concat([tr[["id", "venue", "year", "title", "authors", "doi"]], te[["id", "venue", "year", "title", "authors", "doi"]]], ignore_index=True)

    _, E4 = exp004()
    idx = E4.index
    idx_df = idx.to_frame(index=False)
    seeds_a, folds_a, ids_a = idx_df["seed"].to_numpy(int), idx_df["fold"].to_numpy(int), idx_df["id"].to_numpy(int)
    y_a = E4["label"].to_numpy(int)
    yb = (y_a > 1).astype(int)

    txt08 = pd.read_csv(INTERIM / "exp008_texts.csv")
    ha_map = dict(zip(txt08["id"].to_numpy(int), txt08["has_abs"].to_numpy(int)))
    venue_map = dict(zip(tr["id"].to_numpy(int), tr["venue"].astype(str)))

    # Existing baselines
    ctx_models = discover_ctx_models(idx, E4, require_test=False, min_oof_auc=0.78)
    kaggle_abs = discover_kaggle_abs_models(idx, require_test=False, min_auc=0.75)
    local_007 = load_local_exp007_models(idx, require_test=False)
    eq10 = pd.read_pickle(OUT / "exp005_embed_q10_oof.pkl").loc[idx]
    eq_v2 = pd.read_pickle(OUT / "exp008_embed_q10_v2_oof.pkl").loc[idx]
    eq_iw_p = OUT / "exp012b_embed_q10_s2_iw_oof.pkl"
    eq_s2_p = OUT / "exp012a_embed_q10_s2_oof.pkl"
    s2_lin_p = OUT / "exp012a_s2_text_lin_oof.pkl"
    eq_s2 = pd.read_pickle(eq_iw_p if eq_iw_p.is_file() else eq_s2_p).loc[idx]
    s2_lin = pd.read_pickle(s2_lin_p).loc[idx]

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
    z_v4 = 0.95 * (0.30 * z_e4 + 0.32 * z_ctx + 0.18 * z_sp + 0.15 * _lz(eq_s2) + 0.05 * z_knn + 0.20 * z_q10_cl) + 0.05 * _lz(s2_lin)
    g_v4 = 0.95 * (0.30 * g_e4 + 0.32 * g_ctx + 0.18 * g_sp + 0.15 * _eg(eq_s2) + 0.05 * g_knn + 0.23 * g_q10_cl) + 0.05 * _eg(s2_lin)
    pb_007 = _prob(z_007)

    # Check TAPE concepts
    tape_models: dict[str, pd.DataFrame] = {}
    tape_path = OUT / "exp012_tape_concepts.csv"
    if tape_path.is_file():
        df_tape = pd.read_csv(tape_path)
        assert len(df_tape) == 3090 and df_tape["id"].is_unique
        df_tlin, df_eqt = run_tape_models(tr, te, all_meta, df_tape, ha_map)
        tape_models["exp012_tape_lin"] = df_tlin.loc[idx]
        tape_models["exp012_eq_s2_iw_tape"] = df_eqt.loc[idx]
        print("\n=== TAPE MODELS 15-FOLD RESULTS ===")
        for tn, tm in tape_models.items():
            aucs = _eval_split_auc(tm, ha_map)
            cv_m, _ = fast_t55_eval(tm["pb"].to_numpy(float), tm["eg"].to_numpy(float), seeds_a, folds_a, ids_a, y_a)
            tw_m = _venue_reweighted_t55(tm)
            print(f"  {tn:24s} | AUC={aucs['all']:.4f} (abs1={aucs['has_abs_1']:.4f}) | T55={cv_m:.5f} | TestW={tw_m:.5f}")

    # Load Judge & Reranker
    exp12_models: dict[str, tuple[pd.DataFrame, list[int]]] = {}
    for stem, oof_f, npz_f, meta_cols in [
        ("qwen14b_knn_icl", "oof_exp012_qwen14b_knn_icl.csv", "test_pred_exp012_qwen14b_knn_icl.npz", ["logit_1", "logit_2", "logit_3", "logit_4", "logit_5"]),
        ("qwen3_reranker", "oof_exp012_qwen3_reranker.csv", "test_pred_exp012_qwen3_reranker.npz", ["logit_pos", "logit_neg", "logit_diff"]),
    ]:
        op, np_p = OUT / oof_f, OUT / npz_f
        if not op.is_file():
            print(f"[SKIP] Missing {oof_f}", flush=True)
            continue
        dof = pd.read_csv(op)
        dof["venue"] = [venue_map[int(i)] for i in dof["id"]]
        dof = dof.set_index(["seed", "fold", "id"]).sort_index()
        seeds_have = sorted(int(s) for s in dof.index.get_level_values("seed").unique() if (dof.index.get_level_values("seed") == s).sum() == 2038)
        if not seeds_have:
            print(f"[SKIP] {stem}: incomplete Seed 0 ({len(dof)} rows)", flush=True)
            continue
        exp12_models[f"exp012_{stem}_raw"] = (dof, seeds_have)
        if stem == "qwen3_reranker":
            dpos = dof.copy()
            dpos["pb"] = np.clip(dpos["p_pos"].to_numpy(float), 1e-6, 1.0 - 1e-6)
            dpos["eg"] = dpos["pb"]
            exp12_models["exp012_qwen3_rr_pos"] = (dpos, seeds_have)
        if np_p.is_file():
            z_te = np.load(np_p)
            assert np.array_equal(z_te["id"].astype(np.int64), te_ids)
            if "logits" in z_te:
                X_te = z_te["logits"].astype(np.float64)
            else:
                X_te = np.column_stack([z_te[c].astype(np.float64) for c in meta_cols])
            d_cal, pb_te_c, eg_te_c = _fit_fold_calibrated_meta(dof, meta_cols, X_te, seeds_have, C=0.5)
            exp12_models[f"exp012_{stem}_cal"] = (d_cal, seeds_have)
            te_map_name = f"exp012_{stem}_cal"
            d_cal.to_pickle(OUT / f"{te_map_name}_oof.pkl")
            np.savez(OUT / f"test_pred_{te_map_name}.npz", id=te_ids, pb=pb_te_c, eg=eg_te_c)

    print("\n=== TABLE 1: EXP-012 STANDALONE LLM JUDGE & RERANKER ===")
    standalone_rows = []
    for mname, (mdf, seeds_have) in exp12_models.items():
        aucs = _eval_split_auc(mdf, ha_map)
        sub_idx = mdf.index
        sub_df = sub_idx.to_frame(index=False)
        sa, fa, ia_s = sub_df["seed"].to_numpy(int), sub_df["fold"].to_numpy(int), sub_df["id"].to_numpy(int)
        ya_s = mdf["label"].to_numpy(int)
        cv_s = _eval_subset_t55(mdf["pb"].to_numpy(float), mdf["eg"].to_numpy(float), sa, fa, ia_s, ya_s, seeds_have)
        z_sub = logit(np.clip(mdf["pb"].to_numpy(float), 1e-6, 1.0 - 1e-6))
        z_007_sub = z_007[idx.get_indexer(sub_idx)]
        corr = float(np.corrcoef(z_sub, z_007_sub)[0, 1])
        standalone_rows.append({"model": mname, "seeds": seeds_have, "aucs": {k: round(v, 4) for k, v in aucs.items()}, "T55": round(cv_s, 5), "corr_007": round(corr, 4)})
        print(
            f"  {mname:26s} s={seeds_have} | AUC={aucs['all']:.4f} (abs1={aucs['has_abs_1']:.4f} abs0={aucs['has_abs_0']:.4f}) | "
            f"cav={aucs['cav']:.4f} kr={aucs['kr']:.4f} lics={aucs['lics']:.4f} lpnmr={aucs['lpnmr']:.4f} | T55={cv_s:.5f} corr={corr:.3f}"
        )

    # Ensemble sweep across common available seeds
    common_seeds = [0, 1, 2]
    for _, sh in exp12_models.values():
        common_seeds = [s for s in common_seeds if s in sh]
    assert common_seeds, "No complete seed available!"
    eval_mask = np.isin(seeds_a, common_seeds)
    e_idx = idx[eval_mask]
    edf = e_idx.to_frame(index=False)
    sa_e, fa_e, ia_e = edf["seed"].to_numpy(int), edf["fold"].to_numpy(int), edf["id"].to_numpy(int)
    ya_e = E4.loc[e_idx, "label"].to_numpy(int)
    yb_e = (ya_e > 1).astype(int)
    z007_e, g007_e = z_007[eval_mask], g_007[eval_mask]
    zv4_e, gv4_e = z_v4[eval_mask], g_v4[eval_mask]
    t55_base_e = _eval_subset_t55(_prob(z007_e), g007_e, sa_e, fa_e, ia_e, ya_e, common_seeds)

    def _make_sub(pb_v, eg_v):
        d = E4.loc[e_idx].copy()
        d["pb"] = np.clip(pb_v, 1e-6, 1.0 - 1e-6)
        d["eg"] = eg_v
        return d

    cands: dict[str, tuple[np.ndarray, np.ndarray]] = {
        "EXP007_v2": (_prob(z007_e), g007_e),
        "V4_S2Base": (_prob(zv4_e), gv4_e),
    }

    if "exp012_eq_s2_iw_tape" in tape_models:
        tp = tape_models["exp012_eq_s2_iw_tape"].loc[e_idx]
        tl = tape_models["exp012_tape_lin"].loc[e_idx]
        z_v4_tp = 0.95 * (0.30 * z_e4[eval_mask] + 0.32 * z_ctx[eval_mask] + 0.18 * z_sp[eval_mask] + 0.15 * logit(np.clip(tp["pb"].to_numpy(float), 1e-6, 1 - 1e-6)) + 0.05 * z_knn[eval_mask] + 0.20 * z_q10_cl[eval_mask]) + 0.05 * _lz(s2_lin)[eval_mask]
        g_v4_tp = 0.95 * (0.30 * g_e4[eval_mask] + 0.32 * g_ctx[eval_mask] + 0.18 * g_sp[eval_mask] + 0.15 * tp["eg"].to_numpy(float) + 0.05 * g_knn[eval_mask] + 0.23 * g_q10_cl[eval_mask]) + 0.05 * _eg(s2_lin)[eval_mask]
        cands["V4_S2Base_IWTape"] = (_prob(z_v4_tp), g_v4_tp)
        z_tl, g_tl = logit(np.clip(tl["pb"].to_numpy(float), 1e-6, 1 - 1e-6)), tl["eg"].to_numpy(float)
        for w in (0.05, 0.10):
            cands[f"V4+{w:.2f}*TAPE_Lin"] = (_prob((1 - w) * zv4_e + w * z_tl), (1 - w) * gv4_e + w * g_tl)

    pairs_to_sweep = []
    for k in ("exp012_qwen14b_knn_icl_raw", "exp012_qwen14b_knn_icl_cal", "exp012_qwen3_reranker_raw", "exp012_qwen3_reranker_cal"):
        if k in exp12_models:
            dm = exp12_models[k][0].loc[e_idx]
            pairs_to_sweep.append((k.replace("exp012_", ""), logit(np.clip(dm["pb"].to_numpy(float), 1e-6, 1 - 1e-6)), dm["eg"].to_numpy(float)))
    if "exp012_qwen14b_knn_icl_cal" in exp12_models and "exp012_qwen3_reranker_cal" in exp12_models:
        d1 = exp12_models["exp012_qwen14b_knn_icl_cal"][0].loc[e_idx]
        d2 = exp12_models["exp012_qwen3_reranker_cal"][0].loc[e_idx]
        z_both = 0.5 * logit(np.clip(d1["pb"].to_numpy(float), 1e-6, 1 - 1e-6)) + 0.5 * logit(np.clip(d2["pb"].to_numpy(float), 1e-6, 1 - 1e-6))
        g_both = 0.5 * d1["eg"].to_numpy(float) + 0.5 * d2["eg"].to_numpy(float)
        pairs_to_sweep.append(("LLM14B+RR4B_Cal", z_both, g_both))

    for tag, zm, gm in pairs_to_sweep:
        for base_tag, zb0, gb0 in [("V2", z007_e, g007_e), ("V4", zv4_e, gv4_e)]:
            for w in (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40):
                cands[f"{base_tag}+{w:.2f}*{tag}"] = (_prob((1.0 - w) * zb0 + w * zm), (1.0 - w) * gb0 + w * gm)

    print(f"\n=== TABLE 2: ENSEMBLE SCREEN (seeds={common_seeds}, baseline T55={t55_base_e:.5f}) ===")
    screen_rows = []
    for cname, (pbc, egc) in cands.items():
        cv_c = _eval_subset_t55(pbc, egc, sa_e, fa_e, ia_e, ya_e, common_seeds)
        auc_c = float(roc_auc_score(yb_e, pbc))
        tw_c = _venue_reweighted_t55(_make_sub(pbc, egc)) if len(common_seeds) == 3 else 0.0
        screen_rows.append({"cand": cname, "T55": round(cv_c, 5), "delta_v2": round(cv_c - t55_base_e, 5), "TestW_T55": round(tw_c, 5), "auc": round(auc_c, 4)})
    for r in sorted(screen_rows, key=lambda x: -x["T55"])[:20]:
        print(f"  {r['cand']:36s} | T55={r['T55']:.5f} ({r['delta_v2']:+.5f}) | TestW={r['TestW_T55']:.5f} | AUC={r['auc']:.4f}")

    # Full policy + 298-paper bootstrap audit on baseline + top 6 (when all 3 seeds exist)
    top_audit = []
    if len(common_seeds) == 3:
        ranked = [r["cand"] for r in sorted([r for r in screen_rows if r["cand"] != "EXP007_v2"], key=lambda x: -x["T55"])[:6]]
        base_df = _make_sub(*cands["EXP007_v2"])
        _, arr_v2 = fast_t55_eval(pb_007, g_007, seeds_a, folds_a, ids_a, y_a)
        print("\n=== TABLE 3: TOP 6 FULL 15-FOLD POLICY & 298-PAPER BOOTSTRAP AUDIT ===")
        for cname in ["EXP007_v2"] + ranked:
            cdf = _make_sub(*cands[cname])
            aucs = _eval_split_auc(cdf, ha_map)
            tw_c = _venue_reweighted_t55(cdf)
            pols = eval_top_policies(cdf)
            for pname in ("FixedT55", "P0_baseline", "P3_plugin_g1"):
                pr = pols[pname]
                d = pr["fold_scores"] - arr_v2
                sd = {str(s): round(float(d[s * 5 : (s + 1) * 5].mean()), 5) for s in SEEDS}
                win298, _ = subsample_298_win_rate(cdf, base_df, policy=pname, n_draws=210)
                top_audit.append({"cand": cname, "policy": pname, "honest": round(pr["honest"], 5), "TestW_T55": round(tw_c, 5), "delta_v2": round(float(d.mean()), 5), "wins_15": int((d > 0).sum()), "seed_d": sd, "win_298": round(win298, 4), "auc": round(aucs["all"], 4)})
                print(f"  {cname:36s} + {pname:12s} | CV={pr['honest']:.5f} d={d.mean():+.5f} ({int((d>0).sum()):2d}/15) {sd} | w298={win298*100:5.1f}% | AUC={aucs['all']:.4f}")

    out_json = OUT / "exp012_local_audit.json"
    out_json.write_text(json.dumps({"common_seeds": common_seeds, "standalone": standalone_rows, "screen": screen_rows, "top_audit": top_audit}, indent=2), encoding="utf-8")
    print(f"\nSaved {out_json} in {time.time() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        raise SystemExit(main())
