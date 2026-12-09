"""Step 1 (EXP-015): Zero-Leakage Multi-Hop Graph Propagation (15-fold CV + Full Train).

    .venv-gpu\\Scripts\\python.exe -m research.exp015_multihop_graph

Builds two strictly leak-free models:
  1. exp015_multihop_oa   : Pure OpenAlex 1..3-hop citation/bib-coupling/topic/co-author propagation (0% Q-10/id)
  2. exp015_multihop_full : Pure OpenAlex + same-(venue, year) id-proximity 1..3-hop propagation

Saves `outputs/research/exp015_multihop_{oa,full}_oof.pkl` and `test_pred_exp015_multihop_{oa,full}.npz`.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

from research.ens_compare import exp004
from research.exp008_llm_emb_cv import save_oof_and_test
from research.exp010_audit_local import fast_t55_eval
from research.finetune_cv import OUT
from scripts.blend_exp007_local import load_local_exp007_models
from src.data import VENUES, load_all, title_key
from src.features_openalex import OpenAlexIndex, build_fold_graph_matrices, fit_predict_ordinal_logreg
from src.validation import SEEDS, folds, scored_mask


def _row_norm(M: np.ndarray) -> np.ndarray:
    rs = M.sum(axis=1, keepdims=True)
    return np.where(rs > 1e-12, M / np.maximum(rs, 1e-12), 0.0).astype(np.float32)


def _topk_affinity(S: np.ndarray, k: int, power: float) -> np.ndarray:
    A = np.maximum(S, 0.0).astype(np.float32)
    np.fill_diagonal(A, 0.0)
    if k < A.shape[1]:
        idx = np.argpartition(-A, k, axis=1)[:, :k]
        out = np.zeros_like(A)
        rows = np.arange(A.shape[0])[:, None]
        out[rows, idx] = A[rows, idx]
        A = out
    if power != 1.0:
        A = np.power(A, power, dtype=np.float32)
    return _row_norm(A)


def build_affinity_graphs(oa_idx: OpenAlexIndex) -> tuple[np.ndarray, np.ndarray]:
    """Build unsupervised normalized transition matrices W_comb (pure OA) and W_full (OA + proc)."""
    n = len(oa_idx.meta)
    W_cite = oa_idx.A_cite_sym.astype(np.float32).copy()
    np.fill_diagonal(W_cite, 0.0)
    W_cite = _row_norm(W_cite)
    W_ref = _topk_affinity(oa_idx.S_ref, k=25, power=2.0)
    W_top = _topk_affinity(oa_idx.S_topic, k=25, power=2.0)
    W_auth = _topk_affinity(oa_idx.S_auth, k=15, power=1.5)
    W_comb = _row_norm(0.35 * W_cite + 0.35 * W_ref + 0.15 * W_top + 0.15 * W_auth)

    # Unsupervised proceedings id-proximity graph within same (venue, year)
    ids = oa_idx.meta["id"].to_numpy(np.int64)
    vy = (oa_idx.meta["venue"].astype(str) + "_" + oa_idx.meta["year"].astype(str)).to_numpy()
    W_proc = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        same = (vy == vy[i])
        d = np.abs(ids - ids[i])
        m = same & (d > 0) & (d <= 12)
        if m.any():
            W_proc[i, m] = np.exp(-d[m] / 3.0).astype(np.float32)
    W_proc = _row_norm(W_proc)
    W_full = _row_norm(0.65 * W_comb + 0.35 * W_proc)
    return W_comb, W_full


def _multihop_prop(
    W: np.ndarray,
    fit_idx: np.ndarray,
    tgt_idx: np.ndarray,
    y_fit: np.ndarray,
    n_hops: int = 3,
    m_smooth: float = 0.5,
) -> np.ndarray:
    """Strictly zero-leakage multi-hop label propagation (only fit_idx rows are non-zero)."""
    prior = np.array([(y_fit >= thr).mean() for thr in (2, 3, 4, 5)], dtype=np.float32)
    H = np.zeros((W.shape[0], 4), dtype=np.float32)
    H[fit_idx] = np.column_stack([(y_fit >= thr).astype(np.float32) - prior[j] for j, thr in enumerate((2, 3, 4, 5))])
    M = np.zeros((W.shape[0], 1), dtype=np.float32)
    M[fit_idx] = 1.0

    feats = []
    for _ in range(n_hops):
        H = W @ H
        M = W @ M
        m_t = M[tgt_idx]
        q_t = prior[None, :] + H[tgt_idx] / (m_t + m_smooth)
        feats.append(q_t)
        feats.append(np.log1p(m_t))
    return np.hstack(feats).astype(np.float32)


def _fold_multihop_pair(
    oa_idx: OpenAlexIndex,
    W_comb: np.ndarray,
    W_full: np.ndarray,
    f_df: pd.DataFrame,
    tgt_df: pd.DataFrame,
    inner_seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n_tr = len(f_df)
    fit_i = oa_idx.idx_of(f_df["id"])
    tgt_i = oa_idx.idx_of(tgt_df["id"])
    y_tr = f_df["label"].to_numpy(int)
    groups = f_df["title"].map(title_key).to_numpy()
    skf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=inner_seed)

    mh_oa_tr = None
    mh_fu_tr = None
    for in_tr, in_va in skf.split(np.zeros(n_tr), y_tr, groups):
        in_fit_i = fit_i[in_tr]
        in_va_i = fit_i[in_va]
        y_in = y_tr[in_tr]
        f_oa = _multihop_prop(W_comb, in_fit_i, in_va_i, y_in)
        f_fu = _multihop_prop(W_full, in_fit_i, in_va_i, y_in)
        if mh_oa_tr is None:
            mh_oa_tr = np.zeros((n_tr, f_oa.shape[1]), dtype=np.float32)
            mh_fu_tr = np.zeros((n_tr, f_fu.shape[1]), dtype=np.float32)
        mh_oa_tr[in_va] = f_oa
        mh_fu_tr[in_va] = f_fu

    mh_oa_tgt = _multihop_prop(W_comb, fit_i, tgt_i, y_tr)
    mh_fu_tgt = _multihop_prop(W_full, fit_i, tgt_i, y_tr)
    return mh_oa_tr, mh_oa_tgt, mh_fu_tr, mh_fu_tgt


def _make_oof_df(seed: int, fold: int, v_df: pd.DataFrame, qs: np.ndarray) -> pd.DataFrame:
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


def main() -> int:
    t0 = time.time()
    tr, te = load_all(check=True)
    all_meta = pd.concat(
        [tr[["id", "venue", "year", "title", "authors", "doi"]], te[["id", "venue", "year", "title", "authors", "doi"]]],
        ignore_index=True,
    )
    oa_idx = OpenAlexIndex.build(all_meta)
    W_comb, W_full = build_affinity_graphs(oa_idx)
    knn_static_cols = ["oa_matched", "oa_has_refs", "oa_has_abs"] + [f"oa_venue_{v}" for v in VENUES]
    knn_static_mat = oa_idx.static_df[knn_static_cols].to_numpy(np.float32)
    print(f"Built OpenAlex + Multi-Hop affinity graphs in {time.time() - t0:.1f}s", flush=True)

    buckets_oa, buckets_full = [], []
    for seed in SEEDS:
        for k, (ia, iv) in enumerate(folds(tr, seed)):
            tf = time.time()
            f_df = tr.iloc[ia].reset_index(drop=True)
            v_raw = tr.iloc[iv]
            v_df = v_raw[scored_mask(v_raw)].reset_index(drop=True)
            ytr = f_df["label"].to_numpy(int)

            prop_tr, prop_va, _, _ = build_fold_graph_matrices(oa_idx, f_df, v_df, inner_seed=42 + seed)
            mh_oa_tr, mh_oa_va, mh_fu_tr, mh_fu_va = _fold_multihop_pair(
                oa_idx, W_comb, W_full, f_df, v_df, inner_seed=42 + seed
            )
            st_tr = knn_static_mat[oa_idx.idx_of(f_df["id"])]
            st_va = knn_static_mat[oa_idx.idx_of(v_df["id"])]

            Xtr_oa = np.hstack([prop_tr, mh_oa_tr, st_tr])
            Xva_oa = np.hstack([prop_va, mh_oa_va, st_va])
            qs_oa = fit_predict_ordinal_logreg(Xtr_oa, ytr, Xva_oa, C=0.15, standardize=True, seed=seed)
            buckets_oa.append(_make_oof_df(seed, k, v_df, qs_oa))

            Xtr_fu = np.hstack([prop_tr, mh_oa_tr, mh_fu_tr, st_tr])
            Xva_fu = np.hstack([prop_va, mh_oa_va, mh_fu_va, st_va])
            qs_fu = fit_predict_ordinal_logreg(Xtr_fu, ytr, Xva_fu, C=0.15, standardize=True, seed=seed)
            buckets_full.append(_make_oof_df(seed, k, v_df, qs_fu))
            print(f"  fold s={seed} f={k} done ({time.time() - tf:.1f}s)", flush=True)

    # Full train -> Test
    tr_f = tr.reset_index(drop=True)
    y_f = tr_f["label"].to_numpy(int)
    prop_tr_f, prop_te_f, _, _ = build_fold_graph_matrices(oa_idx, tr_f, te, inner_seed=42)
    mh_oa_tr_f, mh_oa_te_f, mh_fu_tr_f, mh_fu_te_f = _fold_multihop_pair(oa_idx, W_comb, W_full, tr_f, te, inner_seed=42)
    st_tr_f = knn_static_mat[oa_idx.idx_of(tr_f["id"])]
    st_te_f = knn_static_mat[oa_idx.idx_of(te["id"])]

    qs_oa_te = fit_predict_ordinal_logreg(
        np.hstack([prop_tr_f, mh_oa_tr_f, st_tr_f]), y_f, np.hstack([prop_te_f, mh_oa_te_f, st_te_f]),
        C=0.15, standardize=True, seed=0,
    )
    qs_fu_te = fit_predict_ordinal_logreg(
        np.hstack([prop_tr_f, mh_oa_tr_f, mh_fu_tr_f, st_tr_f]), y_f, np.hstack([prop_te_f, mh_oa_te_f, mh_fu_te_f, st_te_f]),
        C=0.15, standardize=True, seed=0,
    )

    df_oa = save_oof_and_test("exp015_multihop_oa", buckets_oa, te, qs_oa_te[:, 0], qs_oa_te.mean(axis=1), qs_oa_te)
    df_fu = save_oof_and_test("exp015_multihop_full", buckets_full, te, qs_fu_te[:, 0], qs_fu_te.mean(axis=1), qs_fu_te)

    # Compare vs exp007_oa_ref_knn
    _, E4 = exp004()
    idx = E4.index
    idf = idx.to_frame(index=False)
    sa, fa, ia, ya = idf["seed"].to_numpy(int), idf["fold"].to_numpy(int), idf["id"].to_numpy(int), E4["label"].to_numpy(int)
    yb = (ya > 1).astype(int)
    knn_df = load_local_exp007_models(idx, require_test=False)["exp007_oa_ref_knn"][0]

    print("\n=== MULTI-HOP GRAPH 15-FOLD STANDALONE BENCHMARK ===")
    for nm, mdf in [("exp007_oa_ref_knn", knn_df), ("exp015_multihop_oa", df_oa.loc[idx]), ("exp015_multihop_full", df_fu.loc[idx])]:
        pb = mdf["pb"].to_numpy(float)
        eg = mdf["eg"].to_numpy(float)
        auc_all = float(roc_auc_score(yb, pb))
        v_aucs = {v: float(roc_auc_score(yb[mdf["venue"] == v], pb[mdf["venue"] == v])) for v in ("cav", "kr", "lics", "lpnmr")}
        t55, _ = fast_t55_eval(pb, eg, sa, fa, ia, ya)
        sp_pos = float(spearmanr(eg[ya > 1], ya[ya > 1]).statistic)
        print(
            f"  {nm:22s} | AUC={auc_all:.4f} (cav={v_aucs['cav']:.4f} kr={v_aucs['kr']:.4f} lics={v_aucs['lics']:.4f} lpnmr={v_aucs['lpnmr']:.4f}) "
            f"| T55={t55:.5f} | Sp_eg={sp_pos:.4f}"
        )
    print(f"Done in {time.time() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        raise SystemExit(main())
