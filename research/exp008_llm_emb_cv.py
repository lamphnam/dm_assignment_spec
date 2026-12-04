"""Step 1+2 (EXP-008): Zero-Leakage CPU 15-Fold LLM-Embedding Models & CleanHyb_v3 Benchmark.

    .venv-gpu\\Scripts\\python.exe -m research.exp008_llm_emb_cv

Models trained cleanly inside every outer train fold `ia` (zero leakage; full `tr` for Test):
  1. exp008_qwen3_4b_sem  : L2(qwen3_4b) + venue OHE + has_abs -> 4-head ordinal LogReg(C=1.0) + 15% cosine kNN(25)
  2. exp008_bge_m3_sem    : L2(bge_m3)   + venue OHE + has_abs -> 4-head ordinal LogReg(C=1.0) + 15% cosine kNN(25)
  3. exp008_llm_emb_sem   : L2([qwen3_4b, bge_m3, specter2, scincl]) + venue OHE + has_abs -> 4-head LogReg(C=1.0) + 15% avg kNN(25)
  4. exp008_embed_q10_v2  : TF-IDF(title) + OHE(venue,year) + authors + 0.25*Q10 + 0.8*qwen3_4b + 0.6*bge_m3 -> Multi+Bin LogReg(C=0.35)

Dry-run benchmark compares strictly non-negative, zero-leakage CleanHyb_v3 blends vs exp007_v2 (CleanHyb_v2_Sp + FixedT55).
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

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
from research.finetune_cv import OUT, logit
from scripts.blend_exp006_local import discover_ctx_models
from scripts.blend_exp007_local import (
    discover_kaggle_abs_models,
    eval_policies_15f,
    load_local_exp007_models,
    strict_nested_q10_residual,
    to_priority_notie,
)
from src.data import ROOT, load_all
from src.features_q10 import Q10FeatureExtractor, StaticMetaIndex
from src.metric import score_arrays
from src.models import GAIN, _identity
from src.validation import SEEDS, folds, scored_mask

INTERIM = ROOT / "data" / "interim"


def _l2_norm(mat: np.ndarray) -> np.ndarray:
    norms = np.maximum(np.linalg.norm(mat, axis=1, keepdims=True), 1e-9)
    return (mat / norms).astype(np.float32)


def load_aligned_emb(path: Path, expected_ids: np.ndarray) -> np.ndarray:
    """Load cached `.npz` embedding (key `id` or `ids`) aligned strictly to `expected_ids`, L2-normalized."""
    z = np.load(path)
    id_key = "id" if "id" in z else "ids"
    src_ids = z[id_key].astype(np.int64)
    lookup = {int(pid): i for i, pid in enumerate(src_ids)}
    perm = [lookup[int(pid)] for pid in expected_ids]
    emb = np.asarray(z["emb"], dtype=np.float32)[perm]
    assert np.isfinite(emb).all(), f"Non-finite values in {path.name}"
    return _l2_norm(emb)


def _emb_knn_probs(E_fit: np.ndarray, y_fit: np.ndarray, E_tgt: np.ndarray, k: int = 25) -> np.ndarray:
    """4-head ordinal cosine-weighted kNN probabilities matching exp007_abstract_cv._emb_knn_feats."""
    S = np.maximum(E_tgt @ E_fit.T, 0.0)
    kk = min(k, E_fit.shape[0])
    idx = np.argpartition(-S, kk - 1, axis=1)[:, :kk]
    sims = np.take_along_axis(S, idx, 1)
    w = sims ** 2
    w_sum = w.sum(axis=1, keepdims=True) + 1e-6
    prior = np.array([(y_fit >= thr).mean() for thr in (2, 3, 4, 5)], dtype=np.float32)
    Q_fit = np.column_stack([(y_fit >= thr).astype(np.float32) for thr in (2, 3, 4, 5)])
    return ((np.einsum("ij,ijc->ic", w, Q_fit[idx]) + 2.0 * prior[None, :]) / (w_sum + 2.0)).astype(np.float64)


def fit_predict_emb_sem_split(
    emb_blocks: list[np.ndarray],
    id_to_pos: dict[int, int],
    has_abs_all: np.ndarray,
    f_df: pd.DataFrame,
    v_df: pd.DataFrame,
    seed: int,
    C: float = 1.0,
) -> np.ndarray:
    """Zero-leakage 4-head ordinal LogReg on L2-normed concatenated blocks + 15% logit kNN(25)."""
    tr_pos = np.array([id_to_pos[int(i)] for i in f_df["id"]], dtype=np.int32)
    va_pos = np.array([id_to_pos[int(i)] for i in v_df["id"]], dtype=np.int32)
    ytr = f_df["label"].to_numpy(int)

    ohe = OneHotEncoder(handle_unknown="ignore").fit(f_df[["venue"]].astype(str))
    v_tr = ohe.transform(f_df[["venue"]].astype(str)).toarray().astype(np.float32)
    v_va = ohe.transform(v_df[["venue"]].astype(str)).toarray().astype(np.float32)

    E_tr_cat = _l2_norm(np.hstack([blk[tr_pos] for blk in emb_blocks]))
    E_va_cat = _l2_norm(np.hstack([blk[va_pos] for blk in emb_blocks]))

    X_tr = np.hstack([E_tr_cat, 0.35 * v_tr, 0.25 * has_abs_all[tr_pos, None]])
    X_va = np.hstack([E_va_cat, 0.35 * v_va, 0.25 * has_abs_all[va_pos, None]])

    qs_lr = np.zeros((len(v_df), 4), dtype=np.float64)
    for j, thr in enumerate((2, 3, 4, 5)):
        clf = LogisticRegression(C=C, max_iter=1500, random_state=seed + j).fit(X_tr, (ytr >= thr).astype(int))
        qs_lr[:, j] = clf.predict_proba(X_va)[:, 1]

    knn_qs = [_emb_knn_probs(blk[tr_pos], ytr, blk[va_pos], k=25) for blk in emb_blocks]
    qs_knn = np.clip(np.mean(knn_qs, axis=0), 1e-5, 1.0 - 1e-5)
    z = 0.85 * logit(np.clip(qs_lr, 1e-6, 1.0 - 1e-6)) + 0.15 * logit(qs_knn)
    return 1.0 / (1.0 + np.exp(-z))


def fit_predict_embed_q10_v2(
    f_df: pd.DataFrame,
    v_df: pd.DataFrame,
    Xtr_q10: np.ndarray,
    Xva_q10: np.ndarray,
    llm_tr: np.ndarray,
    llm_va: np.ndarray,
    seed: int,
    C: float = 0.35,
) -> tuple[np.ndarray, np.ndarray]:
    """EXP-005 embed_q10 upgraded inside each fold with dense Qwen3-4B + bge-m3 blocks."""
    word = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, strip_accents="unicode").fit(f_df["title"])
    char = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True, strip_accents="unicode", max_features=30000
    ).fit(f_df["title"])
    cat = OneHotEncoder(handle_unknown="ignore").fit(f_df[["venue", "year"]].astype(str))
    auth = CountVectorizer(analyzer=_identity, binary=True, min_df=2).fit(f_df["authors"])

    sc = StandardScaler().fit(Xtr_q10)
    Xtr_s = sparse.hstack([
        word.transform(f_df["title"]),
        char.transform(f_df["title"]),
        cat.transform(f_df[["venue", "year"]].astype(str)),
        auth.transform(f_df["authors"]),
        sparse.csr_matrix(0.25 * sc.transform(Xtr_q10)),
        sparse.csr_matrix(llm_tr),
    ]).tocsr()
    Xva_s = sparse.hstack([
        word.transform(v_df["title"]),
        char.transform(v_df["title"]),
        cat.transform(v_df[["venue", "year"]].astype(str)),
        auth.transform(v_df["authors"]),
        sparse.csr_matrix(0.25 * sc.transform(Xva_q10)),
        sparse.csr_matrix(llm_va),
    ]).tocsr()

    ytr = f_df["label"].to_numpy(int)
    multi = LogisticRegression(C=C, max_iter=3000, random_state=seed).fit(Xtr_s, ytr)
    bin_m = LogisticRegression(C=C, max_iter=3000, random_state=seed).fit(Xtr_s, ytr > 1)
    P = multi.predict_proba(Xva_s)
    full = np.zeros((len(v_df), 5), dtype=np.float64)
    for j, c in enumerate(multi.classes_):
        full[:, c - 1] = P[:, j]
    return full @ GAIN, bin_m.predict_proba(Xva_s)[:, 1]


def save_oof_and_test(
    stem: str,
    oof_rows: list[pd.DataFrame],
    te: pd.DataFrame,
    pb_te: np.ndarray,
    eg_te: np.ndarray,
    q_te: np.ndarray | None = None,
) -> pd.DataFrame:
    df_oof = pd.concat(oof_rows, ignore_index=True).set_index(["seed", "fold", "id"]).sort_index()
    val_cols = ["pb", "eg"] + (["q2", "q3", "q4", "q5"] if q_te is not None else [])
    assert np.isfinite(df_oof[val_cols].to_numpy()).all(), f"Non-finite OOF in {stem}"
    assert np.isfinite(pb_te).all() and np.isfinite(eg_te).all(), f"Non-finite test pred in {stem}"

    OUT.mkdir(parents=True, exist_ok=True)
    df_oof.to_pickle(OUT / f"{stem}_oof.pkl")
    te_ids = te["id"].to_numpy(np.int64)
    payload = {"id": te_ids, "pb": pb_te.astype(np.float64), "eg": eg_te.astype(np.float64)}
    if q_te is not None:
        assert np.isfinite(q_te).all()
        for j, col in enumerate(("q2", "q3", "q4", "q5")):
            payload[col] = q_te[:, j].astype(np.float64)
    np.savez(OUT / f"test_pred_{stem}.npz", **payload)
    chk = np.load(OUT / f"test_pred_{stem}.npz")
    assert np.array_equal(chk["id"], te_ids), f"Test ID mismatch after save for {stem}"
    return df_oof


def _eval_split_auc(df_oof: pd.DataFrame, has_abs_map: dict[int, int]) -> dict[str, float]:
    yb = (df_oof["label"].to_numpy(int) > 1).astype(int)
    pb = df_oof["pb"].to_numpy(float)
    ids = df_oof.index.get_level_values("id").to_numpy(int)
    ha = np.array([has_abs_map[i] for i in ids], dtype=int) == 1
    out = {
        "all": float(roc_auc_score(yb, pb)),
        "has_abs_1": float(roc_auc_score(yb[ha], pb[ha])),
        "has_abs_0": float(roc_auc_score(yb[~ha], pb[~ha])),
    }
    for v in ("cav", "kr", "lics", "lpnmr"):
        mv = (df_oof["venue"] == v).to_numpy()
        out[v] = float(roc_auc_score(yb[mv], pb[mv]))
    return out


def _fold_eval_subset(
    df_sub: pd.DataFrame, base_sub: pd.DataFrame, policy: str = "FixedT55"
) -> tuple[float, float, np.ndarray, np.ndarray]:
    """Compute honest fold scores & arrays on an arbitrary seed subset (e.g. Seed 0 only or all 15 folds)."""
    from research.exp006_policy_audit import P0_GRID

    idx_df = df_sub.index.to_frame(index=False)
    seeds_u = sorted(idx_df["seed"].unique().tolist())
    seeds_a = idx_df["seed"].to_numpy(int)
    folds_a = idx_df["fold"].to_numpy(int)
    ids_a = idx_df["id"].to_numpy(int)
    y_a = df_sub["label"].to_numpy(int)
    pb_a = df_sub["pb"].to_numpy(float)
    eg_a = df_sub["eg"].to_numpy(float)

    b_pb = base_sub.loc[df_sub.index, "pb"].to_numpy(float)
    b_eg = base_sub.loc[df_sub.index, "eg"].to_numpy(float)

    scores_cand, scores_base = [], []
    for s in seeds_u:
        ms = seeds_a == s
        for f in range(5):
            mv = ms & (folds_a == f)
            mt = ms & (~mv)
            if policy == "FixedT55":
                sc_c = score_arrays(ids_a[mv], to_priority_notie(eg_a[mv], pb_a[mv] >= 0.55), y_a[mv])[0]
                sc_b = score_arrays(ids_a[mv], to_priority_notie(b_eg[mv], b_pb[mv] >= 0.55), y_a[mv])[0]
            else:
                t_c = float(max(P0_GRID, key=lambda t: score_arrays(ids_a[mt], to_priority_notie(eg_a[mt], pb_a[mt] >= t), y_a[mt])[0]))
                t_b = float(max(P0_GRID, key=lambda t: score_arrays(ids_a[mt], to_priority_notie(b_eg[mt], b_pb[mv if False else mt] >= t), y_a[mt])[0]))
                sc_c = score_arrays(ids_a[mv], to_priority_notie(eg_a[mv], pb_a[mv] >= t_c), y_a[mv])[0]
                sc_b = score_arrays(ids_a[mv], to_priority_notie(b_eg[mv], b_pb[mv] >= t_b), y_a[mv])[0]
            scores_cand.append(sc_c)
            scores_base.append(sc_b)
    sc_arr = np.array(scores_cand)
    bs_arr = np.array(scores_base)
    return float(sc_arr.mean()), float((sc_arr - bs_arr).mean()), sc_arr, bs_arr


def subsample_298_win_rate(df_cand: pd.DataFrame, df_base: pd.DataFrame, policy: str = "FixedT55", n_draws: int = 210) -> tuple[float, float]:
    """298-paper half-split bootstrap win rate across the 15 folds (matching Kaggle test split size)."""
    from research.exp006_policy_audit import P0_GRID, _calibrate_fold, plugin_select

    idx_df = df_cand.index.to_frame(index=False)
    seeds_a = idx_df["seed"].to_numpy(int)
    folds_a = idx_df["fold"].to_numpy(int)
    ids_a = idx_df["id"].to_numpy(int)
    y_a = df_cand["label"].to_numpy(int)
    pb_c, eg_c = df_cand["pb"].to_numpy(float), df_cand["eg"].to_numpy(float)
    pb_b, eg_b = df_base.loc[df_cand.index, "pb"].to_numpy(float), df_base.loc[df_cand.index, "eg"].to_numpy(float)

    rng = np.random.default_rng(42)
    per_fold = max(1, math.ceil(n_draws / 15))
    deltas = []
    for s in SEEDS:
        ms = seeds_a == s
        for f in range(5):
            mv = ms & (folds_a == f)
            mt = ms & (~mv)
            if policy == "FixedT55":
                pc, pb_pr = to_priority_notie(eg_c[mv], pb_c[mv] >= 0.55), to_priority_notie(eg_b[mv], pb_b[mv] >= 0.55)
            elif policy == "P0_baseline":
                tc = float(max(P0_GRID, key=lambda t: score_arrays(ids_a[mt], to_priority_notie(eg_c[mt], pb_c[mt] >= t), y_a[mt])[0]))
                tb = float(max(P0_GRID, key=lambda t: score_arrays(ids_a[mt], to_priority_notie(eg_b[mt], pb_b[mt] >= t), y_a[mt])[0]))
                pc, pb_pr = to_priority_notie(eg_c[mv], pb_c[mv] >= tc), to_priority_notie(eg_b[mv], pb_b[mv] >= tb)
            else:
                _, pcv, _, ecv, _ = _calibrate_fold(pb_c[mt], eg_c[mt], y_a[mt], pb_c[mv], eg_c[mv])
                _, pbv, _, ebv, _ = _calibrate_fold(pb_b[mt], eg_b[mt], y_a[mt], pb_b[mv], eg_b[mv])
                pc = to_priority_notie(ecv, plugin_select(pcv, ecv, gamma=1.0))
                pb_pr = to_priority_notie(ebv, plugin_select(pbv, ebv, gamma=1.0))

            n_f = int(mv.sum())
            f_ids, f_y = ids_a[mv], y_a[mv]
            for _ in range(per_fold):
                take = rng.choice(n_f, size=min(298, n_f), replace=False)
                sc1 = score_arrays(f_ids[take], pc[take], f_y[take])[0]
                sc0 = score_arrays(f_ids[take], pb_pr[take], f_y[take])[0]
                deltas.append(sc1 - sc0)
    d = np.array(deltas[:n_draws])
    return float((d > 0).mean()), float(d.mean())


def main() -> int:
    t0 = time.time()
    tr, te = load_all(check=True)
    all_meta = pd.concat(
        [tr[["id", "venue", "year", "title", "authors", "doi"]], te[["id", "venue", "year", "title", "authors", "doi"]]],
        ignore_index=True,
    )
    all_ids = all_meta["id"].to_numpy(np.int64)
    id_to_pos = {int(pid): i for i, pid in enumerate(all_ids)}

    txt_df = pd.read_csv(INTERIM / "exp008_texts.csv")
    ha_lookup = dict(zip(txt_df["id"].to_numpy(int), txt_df["has_abs"].to_numpy(int)))
    has_abs_all = np.array([ha_lookup[int(pid)] for pid in all_ids], dtype=np.float32)

    E_q4b = load_aligned_emb(INTERIM / "emb_exp008_qwen3_4b.npz", all_ids)
    E_bge = load_aligned_emb(INTERIM / "emb_exp008_bge_m3.npz", all_ids)
    E_sp2 = load_aligned_emb(INTERIM / "emb_oa_specter2.npz", all_ids)
    E_sci = load_aligned_emb(INTERIM / "emb_oa_scincl.npz", all_ids)
    print(
        f"Loaded aligned embeddings: qwen3_4b={E_q4b.shape}, bge_m3={E_bge.shape}, "
        f"oa_specter2={E_sp2.shape}, oa_scincl={E_sci.shape} ({time.time() - t0:.1f}s)",
        flush=True,
    )

    s_idx = StaticMetaIndex.build(all_meta)
    llm_dense_all = np.hstack([0.8 * E_q4b, 0.6 * E_bge]).astype(np.float32)

    buckets: dict[str, list[pd.DataFrame]] = {
        k: [] for k in ("exp008_qwen3_4b_sem", "exp008_bge_m3_sem", "exp008_llm_emb_sem", "exp008_embed_q10_v2")
    }

    for seed in SEEDS:
        for k, (ia, iv) in enumerate(folds(tr, seed)):
            tf = time.time()
            f_df = tr.iloc[ia]
            v_df = tr.iloc[iv]
            v_df = v_df[scored_mask(v_df)]

            q_q4b = fit_predict_emb_sem_split([E_q4b], id_to_pos, has_abs_all, f_df, v_df, seed=seed, C=1.0)
            q_bge = fit_predict_emb_sem_split([E_bge], id_to_pos, has_abs_all, f_df, v_df, seed=seed, C=1.0)
            q_llm = fit_predict_emb_sem_split([E_q4b, E_bge, E_sp2, E_sci], id_to_pos, has_abs_all, f_df, v_df, seed=seed, C=1.0)

            ext = Q10FeatureExtractor(s_idx).fit(f_df)
            Xtr_q10 = ext.transform(f_df, loo=True).to_numpy(np.float32)
            Xva_q10 = ext.transform(v_df, loo=False).to_numpy(np.float32)
            tr_pos = np.array([id_to_pos[int(i)] for i in f_df["id"]], dtype=np.int32)
            va_pos = np.array([id_to_pos[int(i)] for i in v_df["id"]], dtype=np.int32)
            eg_eq2, pb_eq2 = fit_predict_embed_q10_v2(
                f_df, v_df, Xtr_q10, Xva_q10, llm_dense_all[tr_pos], llm_dense_all[va_pos], seed=seed, C=0.35
            )

            base_cols = {
                "seed": seed,
                "fold": k,
                "id": v_df["id"].to_numpy(int),
                "label": v_df["label"].to_numpy(int),
                "venue": v_df["venue"].to_numpy(),
            }
            for stem, qm in (
                ("exp008_qwen3_4b_sem", q_q4b),
                ("exp008_bge_m3_sem", q_bge),
                ("exp008_llm_emb_sem", q_llm),
            ):
                buckets[stem].append(
                    pd.DataFrame({
                        **base_cols,
                        "pb": qm[:, 0],
                        "eg": qm.mean(axis=1),
                        "q2": qm[:, 0],
                        "q3": qm[:, 1],
                        "q4": qm[:, 2],
                        "q5": qm[:, 3],
                    })
                )
            buckets["exp008_embed_q10_v2"].append(pd.DataFrame({**base_cols, "pb": pb_eq2, "eg": eg_eq2}))
            print(f"  fold seed={seed} f={k} done in {time.time() - tf:.1f}s", flush=True)

    # Full-train fits for Test.csv
    print("\nFitting full-train models for Test.csv...", flush=True)
    qt_q4b = fit_predict_emb_sem_split([E_q4b], id_to_pos, has_abs_all, tr, te, seed=0, C=1.0)
    qt_bge = fit_predict_emb_sem_split([E_bge], id_to_pos, has_abs_all, tr, te, seed=0, C=1.0)
    qt_llm = fit_predict_emb_sem_split([E_q4b, E_bge, E_sp2, E_sci], id_to_pos, has_abs_all, tr, te, seed=0, C=1.0)

    ext_full = Q10FeatureExtractor(s_idx).fit(tr)
    Xfull_tr = ext_full.transform(tr, loo=True).to_numpy(np.float32)
    Xfull_te = ext_full.transform(te, loo=False).to_numpy(np.float32)
    tr_full_pos = np.array([id_to_pos[int(i)] for i in tr["id"]], dtype=np.int32)
    te_full_pos = np.array([id_to_pos[int(i)] for i in te["id"]], dtype=np.int32)
    eg_eq2_te, pb_eq2_te = fit_predict_embed_q10_v2(
        tr, te, Xfull_tr, Xfull_te, llm_dense_all[tr_full_pos], llm_dense_all[te_full_pos], seed=0, C=0.35
    )

    new_oofs = {
        "exp008_qwen3_4b_sem": save_oof_and_test(
            "exp008_qwen3_4b_sem", buckets["exp008_qwen3_4b_sem"], te, qt_q4b[:, 0], qt_q4b.mean(1), qt_q4b
        ),
        "exp008_bge_m3_sem": save_oof_and_test(
            "exp008_bge_m3_sem", buckets["exp008_bge_m3_sem"], te, qt_bge[:, 0], qt_bge.mean(1), qt_bge
        ),
        "exp008_llm_emb_sem": save_oof_and_test(
            "exp008_llm_emb_sem", buckets["exp008_llm_emb_sem"], te, qt_llm[:, 0], qt_llm.mean(1), qt_llm
        ),
        "exp008_embed_q10_v2": save_oof_and_test(
            "exp008_embed_q10_v2", buckets["exp008_embed_q10_v2"], te, pb_eq2_te, eg_eq2_te, None
        ),
    }

    # Step 4: Full 15-fold & Seed-0 Audit
    _, E4 = exp004()
    idx = E4.index
    idx_df = idx.to_frame(index=False)
    y = E4.label.to_numpy(int)

    ctx_models = discover_ctx_models(idx, E4, require_test=False, min_oof_auc=0.78)
    kaggle_abs = discover_kaggle_abs_models(idx, require_test=False, min_auc=0.75)
    local_007 = load_local_exp007_models(idx, require_test=False)
    eq10 = pd.read_pickle(OUT / "exp005_embed_q10_oof.pkl").loc[idx]

    q7_s0_path = OUT / "exp008_qwen7b_sem_s0_oof.csv"
    q7_s0 = pd.read_csv(q7_s0_path).set_index(["seed", "fold", "id"]).sort_index() if q7_s0_path.exists() else None

    print("\n=== STEP 4.1: STANDALONE 15-FOLD AUC & HONEST CV ===")
    standalone_summary: dict[str, dict] = {}
    check_list = [
        ("E4", E4),
        ("abs_specter2", kaggle_abs["exp007_abs_specter2"][0]),
        ("embed_q10 (exp005)", eq10),
        ("exp008_qwen3_4b_sem", new_oofs["exp008_qwen3_4b_sem"].loc[idx]),
        ("exp008_bge_m3_sem", new_oofs["exp008_bge_m3_sem"].loc[idx]),
        ("exp008_llm_emb_sem", new_oofs["exp008_llm_emb_sem"].loc[idx]),
        ("exp008_embed_q10_v2", new_oofs["exp008_embed_q10_v2"].loc[idx]),
    ]
    for mname, mdf in check_list:
        aucs = _eval_split_auc(mdf, ha_lookup)
        pols = eval_policies_15f(mdf)
        standalone_summary[mname] = {"aucs": aucs, "FixedT55": pols["FixedT55"]["honest"], "P0": pols["P0_baseline"]["honest"]}
        print(
            f"  {mname:22s} | AUC={aucs['all']:.4f} (abs1={aucs['has_abs_1']:.4f}, abs0={aucs['has_abs_0']:.4f}) | "
            f"cav={aucs['cav']:.4f} kr={aucs['kr']:.4f} lics={aucs['lics']:.4f} lpnmr={aucs['lpnmr']:.4f} | "
            f"T55={pols['FixedT55']['honest']:.5f} P0={pols['P0_baseline']['honest']:.5f}"
        )
    if q7_s0 is not None:
        q7_aucs = _eval_split_auc(q7_s0.loc[0:0], ha_lookup)
        print(
            f"  {'exp008_qwen7b_sem[S0]':22s} | AUC={q7_aucs['all']:.4f} (abs1={q7_aucs['has_abs_1']:.4f}, abs0={q7_aucs['has_abs_0']:.4f}) | "
            f"cav={q7_aucs['cav']:.4f} kr={q7_aucs['kr']:.4f} lics={q7_aucs['lics']:.4f} lpnmr={q7_aucs['lpnmr']:.4f}"
        )

    # Logit vectors aligned to 15-fold idx
    def _lz(df_m: pd.DataFrame) -> np.ndarray:
        return logit(np.clip(df_m.loc[idx, "pb"].to_numpy(float), 1e-6, 1.0 - 1e-6))

    def _eg(df_m: pd.DataFrame) -> np.ndarray:
        return df_m.loc[idx, "eg"].to_numpy(float)

    z_e4, g_e4 = _lz(E4), _eg(E4)
    z_ctx = np.mean([_lz(df) for df, _ in ctx_models.values()], axis=0)
    g_ctx = np.mean([_eg(df) for df, _ in ctx_models.values()], axis=0)
    df_ctx_avg = E4.copy()
    df_ctx_avg["pb"] = _prob(z_ctx)
    df_ctx_avg["eg"] = g_ctx

    z_sp, g_sp = _lz(kaggle_abs["exp007_abs_specter2"][0]), _eg(kaggle_abs["exp007_abs_specter2"][0])
    z_knn, g_knn = _lz(local_007["exp007_oa_ref_knn"][0]), _eg(local_007["exp007_oa_ref_knn"][0])
    z_eq10, g_eq10 = _lz(eq10), _eg(eq10)
    z_eq2, g_eq2 = _lz(new_oofs["exp008_embed_q10_v2"]), _eg(new_oofs["exp008_embed_q10_v2"])
    z_q4b, g_q4b = _lz(new_oofs["exp008_qwen3_4b_sem"]), _eg(new_oofs["exp008_qwen3_4b_sem"])
    z_bge, g_bge = _lz(new_oofs["exp008_bge_m3_sem"]), _eg(new_oofs["exp008_bge_m3_sem"])
    z_llm, g_llm = _lz(new_oofs["exp008_llm_emb_sem"]), _eg(new_oofs["exp008_llm_emb_sem"])

    corr_cols = [
        ("E4", z_e4),
        ("ctx_all", z_ctx),
        ("abs_sp2", z_sp),
        ("eq10", z_eq10),
        ("qwen3_4b", z_q4b),
        ("bge_m3", z_bge),
        ("llm_emb", z_llm),
        ("eq10_v2", z_eq2),
    ]
    print("\n=== STEP 4.2: PAIRWISE LOGIT CORRELATION MATRIX (15-FOLD) ===")
    names_c = [c[0] for c in corr_cols]
    C_mat = np.corrcoef(np.vstack([c[1] for c in corr_cols]))
    print(f"{'':10s}" + " ".join(f"{n:>8s}" for n in names_c))
    for i, n in enumerate(names_c):
        print(f"{n:10s}" + " ".join(f"{C_mat[i, j]:8.4f}" for j in range(len(names_c))))

    # Zero-leakage inner-4-fold Q10 residual
    z_q10_cl, g_q10_cl = strict_nested_q10_residual(tr, all_meta, idx_df, y)

    def _make_cand(pb_v: np.ndarray, eg_v: np.ndarray) -> pd.DataFrame:
        d = E4.copy()
        d["pb"] = np.asarray(pb_v, dtype=np.float64)
        d["eg"] = np.asarray(eg_v, dtype=np.float64)
        return d

    cands_15f = {
        "EXP007_v2_CleanHyb_Sp": _make_cand(
            _prob(0.30 * z_e4 + 0.32 * z_ctx + 0.18 * z_sp + 0.15 * z_eq10 + 0.05 * z_knn + 0.20 * z_q10_cl),
            0.30 * g_e4 + 0.32 * g_ctx + 0.18 * g_sp + 0.15 * g_eq10 + 0.05 * g_knn + 0.23 * g_q10_cl,
        ),
        "CleanHyb_v3_EqV2": _make_cand(
            _prob(0.30 * z_e4 + 0.32 * z_ctx + 0.18 * z_sp + 0.15 * z_eq2 + 0.05 * z_knn + 0.20 * z_q10_cl),
            0.30 * g_e4 + 0.32 * g_ctx + 0.18 * g_sp + 0.15 * g_eq2 + 0.05 * g_knn + 0.23 * g_q10_cl,
        ),
        "CleanHyb_v3_LLM15": _make_cand(
            _prob(0.24 * z_e4 + 0.26 * z_ctx + 0.15 * z_sp + 0.15 * z_llm + 0.15 * z_eq10 + 0.05 * z_knn + 0.20 * z_q10_cl),
            0.24 * g_e4 + 0.26 * g_ctx + 0.15 * g_sp + 0.15 * g_llm + 0.15 * g_eq10 + 0.05 * g_knn + 0.23 * g_q10_cl,
        ),
        "CleanHyb_v3_Both": _make_cand(
            _prob(0.24 * z_e4 + 0.26 * z_ctx + 0.15 * z_sp + 0.15 * z_llm + 0.15 * z_eq2 + 0.05 * z_knn + 0.20 * z_q10_cl),
            0.24 * g_e4 + 0.26 * g_ctx + 0.15 * g_sp + 0.15 * g_llm + 0.15 * g_eq2 + 0.05 * g_knn + 0.23 * g_q10_cl,
        ),
        "CleanHyb_v3_Qwen4B": _make_cand(
            _prob(0.25 * z_e4 + 0.27 * z_ctx + 0.15 * z_sp + 0.13 * z_q4b + 0.15 * z_eq2 + 0.05 * z_knn + 0.20 * z_q10_cl),
            0.25 * g_e4 + 0.27 * g_ctx + 0.15 * g_sp + 0.13 * g_q4b + 0.15 * g_eq2 + 0.05 * g_knn + 0.23 * g_q10_cl,
        ),
    }

    base_df = cands_15f["EXP007_v2_CleanHyb_Sp"]
    base_pols = eval_policies_15f(base_df)
    base_t55_scores = base_pols["FixedT55"]["fold_scores"]

    print("\n=== STEP 4.3: 15-FOLD CLEANHYB_V3 BENCHMARK (VS EXP007_v2 FixedT55=0.63768) ===")
    bench_rows = []
    for cname, cdf in cands_15f.items():
        aucs = _eval_split_auc(cdf, ha_lookup)
        pols = eval_policies_15f(cdf)
        for pname in ("FixedT55", "P0_baseline", "P3_plugin_g1"):
            pr = pols[pname]
            d = pr["fold_scores"] - base_t55_scores
            d_seeds = {str(s): round(float(d[s * 5 : (s + 1) * 5].mean()), 5) for s in SEEDS}
            win298, d298 = subsample_298_win_rate(cdf, base_df, policy=pname, n_draws=210)
            row = {
                "cand": cname,
                "policy": pname,
                "honest": round(pr["honest"], 5),
                "auc_all": round(aucs["all"], 4),
                "auc_abs1": round(aucs["has_abs_1"], 4),
                "auc_abs0": round(aucs["has_abs_0"], 4),
                "delta_vs_exp007v2": round(float(d.mean()), 5),
                "wins_15": int((d > 0).sum()),
                "by_seed_d": d_seeds,
                "win_298": round(win298, 4),
                "Q": round(pr["Q"], 4),
                "R": round(pr["R"], 4),
                "share": round(pr["share"], 3),
            }
            bench_rows.append(row)
            print(
                f"  {cname:22s} + {pname:12s} | CV={pr['honest']:.5f} d={d.mean():+.5f} ({int((d>0).sum()):2d}/15) "
                f"{d_seeds} | win298={win298*100:5.1f}% | AUC={aucs['all']:.4f} (abs1={aucs['has_abs_1']:.4f})"
            )

    # Step 4.4: Seed-0 ablation checking whether adding qwen7b_sem (0.08 / 0.12 / 0.15) lifts Seed 0
    s0_ablation = []
    if q7_s0 is not None:
        print("\n=== STEP 4.4: SEED-0 ABLATION (+ qwen7b_sem onto CleanHyb_v3_Both) ===")
        s0_idx = E4.loc[0:0].index
        base_s0 = cands_15f["EXP007_v2_CleanHyb_Sp"].loc[s0_idx]
        both_s0 = cands_15f["CleanHyb_v3_Both"].loc[s0_idx]

        def _s0_vec(arr: np.ndarray) -> np.ndarray:
            return arr[: len(s0_idx)]

        # Explicit index alignment for Seed 0
        m_s0 = idx_df["seed"].to_numpy(int) == 0
        zq7_s0 = logit(np.clip(q7_s0.loc[s0_idx, "pb"].to_numpy(float), 1e-6, 1.0 - 1e-6))
        gq7_s0 = q7_s0.loc[s0_idx, "eg"].to_numpy(float)

        for label_w, w7 in [("Both (w7=0.00)", 0.00), ("Both+w7=0.05", 0.05), ("Both+w7=0.08", 0.08), ("Both+w7=0.12", 0.12), ("Both+w7=0.15", 0.15)]:
            # Rescale the non-residual weights by (1 - w7) except keep knn+eq2+residual clean
            scale = 1.0 - w7
            zb = (
                scale * (0.24 * z_e4[m_s0] + 0.26 * z_ctx[m_s0] + 0.15 * z_sp[m_s0] + 0.15 * z_llm[m_s0] + 0.15 * z_eq2[m_s0] + 0.05 * z_knn[m_s0])
                + w7 * zq7_s0
                + 0.20 * z_q10_cl[m_s0]
            )
            gb = (
                scale * (0.24 * g_e4[m_s0] + 0.26 * g_ctx[m_s0] + 0.15 * g_sp[m_s0] + 0.15 * g_llm[m_s0] + 0.15 * g_eq2[m_s0] + 0.05 * g_knn[m_s0])
                + w7 * gq7_s0
                + 0.23 * g_q10_cl[m_s0]
            )
            d_s0 = E4.loc[s0_idx].copy()
            d_s0["pb"] = _prob(zb)
            d_s0["eg"] = gb
            auc_s0 = float(roc_auc_score(d_s0["label"] > 1, d_s0["pb"]))
            cv_t55, d_t55, sc_t55, _ = _fold_eval_subset(d_s0, base_s0, policy="FixedT55")
            _, d_vs_both, _, _ = _fold_eval_subset(d_s0, both_s0, policy="FixedT55")
            s0_ablation.append({"name": label_w, "s0_auc": round(auc_s0, 5), "s0_T55": round(cv_t55, 5), "d_vs_v2": round(d_t55, 5), "d_vs_both": round(d_vs_both, 5)})
            print(f"  {label_w:15s} | Seed0 AUC={auc_s0:.5f} | Seed0 FixedT55={cv_t55:.5f} | d_vs_v2={d_t55:+.5f} | d_vs_Both={d_vs_both:+.5f}")

    summary_path = OUT / "exp008_llm_emb_summary.json"
    summary_path.write_text(
        json.dumps({"standalone": standalone_summary, "benchmark_15f": bench_rows, "seed0_ablation": s0_ablation}, indent=2),
        encoding="utf-8",
    )
    print(f"\nSaved {summary_path} (total time {time.time() - t0:.1f}s)")
    return 0


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        raise SystemExit(main())
