"""Direction #1 (EXP-009): Zero-Leakage Multi-Graph Correct & Smooth (C&S) over 3,090 Papers.

    .venv-gpu\\Scripts\\python.exe -m research.exp009_multigraph_cs

Builds 5 unsupervised transductive symmetric graphs over all 3,090 papers (Train + Test):
  1. doi   : Q-10 (venue, year) local id-order + DOI volume paper_num adjacency
  2. cite  : OpenAlex direct intra-corpus citations + bibliographic coupling top-K
  3. auth  : DBLP co-authorship + OpenAlex author_id TF-IDF cosine
  4. sem   : SimTeG multi-encoder semantic kNN (Qwen3-4B, BGE-M3, SPECTER2, SciNCL, E7)
  5. topic : OpenAlex topics/concepts/keywords TF-IDF top-K

Evaluates dual zero-leakage base residuals (`StrictInnerProxy` strictly inside outer-train `ia`,
and `PureTextBase`), multi-hop residual diffusion (Correct), prediction smoothing (Smooth),
and inner-fold regularized NNLS graph weighting vs EXP007_v2 (0.63768 CV).
"""
from __future__ import annotations

import json
import math
import time

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import nnls
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import OneHotEncoder
from threadpoolctl import threadpool_limits

from research.ens_compare import exp004
from research.exp005_ensemble import _prob
from research.exp008_llm_emb_cv import (
    INTERIM,
    _eval_split_auc,
    _l2_norm,
    load_aligned_emb,
    subsample_298_win_rate,
)
from research.finetune_cv import OUT, logit
from scripts.blend_exp006_local import discover_ctx_models
from scripts.blend_exp007_local import (
    discover_kaggle_abs_models,
    eval_policies_15f,
    load_local_exp007_models,
    strict_nested_q10_residual,
)
from src.data import load_all, title_key
from src.features_openalex import OpenAlexIndex
from src.features_q10 import StaticMetaIndex, parse_doi
from src.validation import SEEDS, folds, scored_mask


def _sym_normalize(W: sparse.csr_matrix) -> sparse.csr_matrix:
    """Zero diagonal, symmetrize, and compute S = D^{-1/2} W D^{-1/2} (isolated nodes -> 0)."""
    W = W.tocsr().astype(np.float32)
    W.setdiag(0.0)
    W.eliminate_zeros()
    W = 0.5 * (W + W.T)
    W.setdiag(0.0)
    W.eliminate_zeros()
    deg = np.asarray(W.sum(axis=1)).ravel().astype(np.float64)
    inv_sqrt = np.where(deg > 0.0, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0)
    D_inv = sparse.diags(inv_sqrt.astype(np.float32))
    S = (D_inv @ W @ D_inv).tocsr()
    S.eliminate_zeros()
    return S


def _sym_topk_from_dense(M: np.ndarray, k: int = 15, min_sim: float = 0.05, square: bool = False) -> sparse.csr_matrix:
    """Keep top-k off-diagonal entries >= min_sim per row, then symmetrize."""
    n = M.shape[0]
    S = np.array(M, dtype=np.float32, copy=True)
    np.fill_diagonal(S, -1.0)
    kk = min(k, n - 1)
    idx_k = np.argpartition(-S, kk - 1, axis=1)[:, :kk]
    rows, cols, vals = [], [], []
    for i in range(n):
        for j in idx_k[i]:
            sim = float(S[i, j])
            if sim >= min_sim:
                rows.append(i)
                cols.append(int(j))
                vals.append(sim * sim if square else sim)
    W = sparse.csr_matrix((vals, (rows, cols)), shape=(n, n), dtype=np.float32)
    W.sum_duplicates()
    return 0.5 * (W + W.T)


def build_five_graphs(
    all_meta: pd.DataFrame,
    s_idx: StaticMetaIndex,
    oa_idx: OpenAlexIndex,
    E_q4b: np.ndarray,
    E_bge: np.ndarray,
    E_sp2: np.ndarray,
    E_sci: np.ndarray,
    tr_scored_ids: set[int],
    te_ids: set[int],
) -> tuple[dict[str, sparse.csr_matrix], dict[str, dict]]:
    """Build 5 unsupervised transductive symmetric normalized operators S_g over 3,090 sorted papers."""
    df = s_idx.meta
    n = len(df)
    ids = df["id"].to_numpy(int)
    assert np.array_equal(ids, oa_idx.meta["id"].to_numpy(int)), "StaticMetaIndex vs OpenAlexIndex ID order mismatch"

    # 1. doi graph: (venue, year) id-order |Δpos|<=12 + valid doi_vol |Δdoi_num|<=12
    dr, dc, dv = [], [], []
    for _, g in df.groupby(["venue", "year"]):
        g_idx = g.index.to_numpy()
        m = len(g_idx)
        for p1 in range(m):
            for p2 in range(p1 + 1, min(m, p1 + 13)):
                w = float(math.exp(-(p2 - p1) / 3.0))
                dr.extend((int(g_idx[p1]), int(g_idx[p2])))
                dc.extend((int(g_idx[p2]), int(g_idx[p1])))
                dv.extend((w, w))

    parsed = [parse_doi(d) for d in df["doi"]]
    vol_ser = pd.Series([p[0] for p in parsed], index=df.index)
    num_ser = pd.Series([p[1] for p in parsed], index=df.index)
    valid_mask = (~vol_ser.isin(["s2", "ceur", "other"])) & (num_ser >= 0)
    for _, g in df[valid_mask].assign(doi_vol=vol_ser[valid_mask], doi_num=num_ser[valid_mask]).groupby("doi_vol"):
        if len(g) < 2:
            continue
        gs = g.sort_values("doi_num")
        g_idx = gs.index.to_numpy()
        g_num = gs["doi_num"].to_numpy(int)
        m = len(g_idx)
        for p1 in range(m):
            for p2 in range(p1 + 1, m):
                dnum = int(g_num[p2] - g_num[p1])
                if dnum == 0:
                    continue
                if dnum > 12:
                    break
                w = float(math.exp(-dnum / 3.0))
                dr.extend((int(g_idx[p1]), int(g_idx[p2])))
                dc.extend((int(g_idx[p2]), int(g_idx[p1])))
                dv.extend((w, w))
    W_doi = sparse.csr_matrix((dv, (dr, dc)), shape=(n, n), dtype=np.float32)
    W_doi.sum_duplicates()

    # 2. cite graph: 1.5 * direct citation + 1.0 * bibliographic coupling top-15
    W_cite = 1.5 * sparse.csr_matrix(oa_idx.A_cite_sym, dtype=np.float32) + 1.0 * _sym_topk_from_dense(
        oa_idx.S_ref, k=15, min_sim=0.05, square=False
    )

    # 3. auth graph: DBLP co-authorship + OpenAlex S_auth
    auth_to_rows: dict[str, list[int]] = {}
    for i, auths in enumerate(df["authors"]):
        for a in sorted({x.lower() for x in auths}):
            auth_to_rows.setdefault(a, []).append(i)
    ar, ac, av = [], [], []
    for plist in auth_to_rows.values():
        if len(plist) < 2 or len(plist) > 60:
            continue
        w = 1.0 / (len(plist) - 1)
        for i in plist:
            for j in plist:
                if i != j:
                    ar.append(i)
                    ac.append(j)
                    av.append(w)
    W_dblp = sparse.csr_matrix((av, (ar, ac)), shape=(n, n), dtype=np.float32)
    W_dblp.sum_duplicates()
    W_oa_auth = sparse.csr_matrix(oa_idx.S_auth, dtype=np.float32)
    W_auth = W_dblp + W_oa_auth

    # 4. sem graph: average cosine across 5 normalized embedding spaces -> top-15 > 0.35 squared
    S_sem = 0.2 * (
        (E_q4b @ E_q4b.T) + (E_bge @ E_bge.T) + (E_sp2 @ E_sp2.T) + (E_sci @ E_sci.T) + (s_idx.E7 @ s_idx.E7.T)
    )
    W_sem = _sym_topk_from_dense(S_sem, k=15, min_sim=0.35, square=True)

    # 5. topic graph: OpenAlex topics top-15 >= 0.15
    W_topic = _sym_topk_from_dense(oa_idx.S_topic, k=15, min_sim=0.15, square=False)

    raw_graphs = {"doi": W_doi, "cite": W_cite, "auth": W_auth, "sem": W_sem, "topic": W_topic}
    norm_graphs: dict[str, sparse.csr_matrix] = {}
    stats: dict[str, dict] = {}
    is_tr_sc = np.array([int(pid) in tr_scored_ids for pid in ids], dtype=bool)
    is_te = np.array([int(pid) in te_ids for pid in ids], dtype=bool)

    print("\n=== MULTI-GRAPH STRUCTURE AUDIT (3,090 NODES) ===")
    for name, W in raw_graphs.items():
        S = _sym_normalize(W)
        norm_graphs[name] = S
        deg_bin = np.diff(S.indptr)
        n_undir_edges = int(S.nnz // 2)
        avg_deg = float(deg_bin.mean())
        cov_tr = float((deg_bin[is_tr_sc] > 0).mean())
        cov_te = float((deg_bin[is_te] > 0).mean())
        stats[name] = {
            "edges": n_undir_edges,
            "avg_deg": round(avg_deg, 2),
            "cov_train_scored": round(cov_tr, 4),
            "cov_test": round(cov_te, 4),
        }
        print(
            f"  graph={name:6s} | edges={n_undir_edges:6d} | avg_deg={avg_deg:5.2f} "
            f"| deg>0: train_scored={cov_tr*100:5.1f}% test={cov_te*100:5.1f}%"
        )
    return norm_graphs, stats


def diffuse(S: sparse.csr_matrix, X0: np.ndarray, alpha: float, n_iter: int = 25) -> np.ndarray:
    """Iterative diffusion X^{(t+1)} = (1 - alpha) * X^{(0)} + alpha * S @ X^{(t)}."""
    X = np.array(X0, dtype=np.float64, copy=True)
    one_minus = 1.0 - alpha
    for _ in range(n_iter):
        X = one_minus * X0 + alpha * (S @ X)
    return X


def correct_residual(
    S: sparse.csr_matrix,
    y_tr_vec: np.ndarray,
    base_tr_vec: np.ndarray,
    tr_pos: np.ndarray,
    alpha: float = 0.75,
    n_iter: int = 25,
    autoscale: bool = False,
) -> np.ndarray:
    """Diffuse residual errors (y_tr - base_tr) placed strictly on tr_pos; 0 everywhere else."""
    n = S.shape[0]
    m = y_tr_vec.shape[1] if y_tr_vec.ndim == 2 else 1
    E0 = np.zeros((n, m), dtype=np.float64)
    yt = y_tr_vec[:, None] if y_tr_vec.ndim == 1 else y_tr_vec
    bt = base_tr_vec[:, None] if base_tr_vec.ndim == 1 else base_tr_vec
    res_tr = yt - bt
    E0[tr_pos] = res_tr
    out = diffuse(S, E0, alpha=alpha, n_iter=n_iter)
    if autoscale:
        denom = np.maximum(np.abs(out[tr_pos]).mean(axis=0), 1e-6)
        scale = np.abs(res_tr).mean(axis=0) / denom
        out = out * np.clip(scale, 0.25, 2.5)[None, :]
    return out[:, 0] if y_tr_vec.ndim == 1 else out


def smooth_preds(
    S: sparse.csr_matrix,
    y_tr_vec: np.ndarray,
    corr_all_vec: np.ndarray,
    tr_pos: np.ndarray,
    alpha: float = 0.20,
    n_iter: int = 25,
) -> np.ndarray:
    """Overwrite tr_pos with ground truth y_tr, then diffuse predictions across S."""
    F0 = np.array(corr_all_vec, dtype=np.float64, copy=True)
    is_1d = F0.ndim == 1
    if is_1d:
        F0 = F0[:, None]
    yt = y_tr_vec[:, None] if y_tr_vec.ndim == 1 else y_tr_vec
    F0[tr_pos] = yt
    out = diffuse(S, F0, alpha=alpha, n_iter=n_iter)
    return out[:, 0] if is_1d else out


def compute_strict_inner_proxy_oofs(
    tr: pd.DataFrame,
    X_proxy_sorted: np.ndarray,
    id_to_pos: dict[int, int],
) -> dict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Compute 100% isolated inner 4-fold LogReg base predictions inside outer-train `ia` (all 15 folds)."""
    y_all = tr["label"].to_numpy(int)
    pos_all = np.array([id_to_pos[int(pid)] for pid in tr["id"]], dtype=np.int32)
    groups_all = tr["title"].map(title_key).to_numpy()
    out: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    for seed in SEEDS:
        for k, (ia, _) in enumerate(folds(tr, seed)):
            inner_skf = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=100 + seed * 10 + k)
            y_ia = y_all[ia]
            g_ia = groups_all[ia]
            pb_in = np.zeros(len(ia), dtype=np.float64)
            eg_in = np.zeros(len(ia), dtype=np.float64)
            for ia2, iv2 in inner_skf.split(np.zeros(len(ia)), y_ia, g_ia):
                Xtr = X_proxy_sorted[pos_all[ia[ia2]]]
                Xva = X_proxy_sorted[pos_all[ia[iv2]]]
                ytr2 = y_ia[ia2]
                qs = np.zeros((len(iv2), 4), dtype=np.float64)
                for j, thr in enumerate((2, 3, 4, 5)):
                    clf = LogisticRegression(C=1.0, max_iter=500, random_state=seed + j).fit(
                        Xtr, (ytr2 >= thr).astype(int)
                    )
                    qs[:, j] = clf.predict_proba(Xva)[:, 1]
                pb_in[iv2] = qs[:, 0]
                eg_in[iv2] = qs.mean(axis=1)
            out[(seed, k)] = (ia, pb_in, eg_in)
    return out


def _fit_reg_nnls(X: np.ndarray, target: np.ndarray, l2_lam: float = 0.05) -> np.ndarray:
    """Solve L2-regularized non-negative least squares min_{w >= 0} ||Xw - y||^2 + lam ||w||^2."""
    m = X.shape[1]
    A = np.vstack([X, math.sqrt(l2_lam) * np.eye(m, dtype=np.float64)])
    b = np.concatenate([target.astype(np.float64), np.zeros(m, dtype=np.float64)])
    w, _ = nnls(A, b)
    return w


def main() -> int:
    t0 = time.time()
    tr, te = load_all(check=True)
    all_meta = pd.concat(
        [tr[["id", "venue", "year", "title", "authors", "doi"]], te[["id", "venue", "year", "title", "authors", "doi"]]],
        ignore_index=True,
    )
    s_idx = StaticMetaIndex.build(all_meta)
    oa_idx = OpenAlexIndex.build(all_meta)

    sorted_ids = s_idx.meta["id"].to_numpy(np.int64)
    id_to_pos = s_idx.id_to_idx
    E_q4b = load_aligned_emb(INTERIM / "emb_exp008_qwen3_4b.npz", sorted_ids)
    E_bge = load_aligned_emb(INTERIM / "emb_exp008_bge_m3.npz", sorted_ids)
    E_sp2 = load_aligned_emb(INTERIM / "emb_oa_specter2.npz", sorted_ids)
    E_sci = load_aligned_emb(INTERIM / "emb_oa_scincl.npz", sorted_ids)

    txt_df = pd.read_csv(INTERIM / "exp008_texts.csv")
    ha_lookup = dict(zip(txt_df["id"].to_numpy(int), txt_df["has_abs"].to_numpy(int)))

    tr_scored_ids = set(tr.loc[scored_mask(tr), "id"].to_numpy(int).tolist())
    te_ids = set(te["id"].to_numpy(int).tolist())
    graphs, g_stats = build_five_graphs(
        all_meta, s_idx, oa_idx, E_q4b, E_bge, E_sp2, E_sci, tr_scored_ids, te_ids
    )
    g_names = ("doi", "cite", "auth", "sem", "topic")
    no_doi_names = ("cite", "auth", "sem", "topic")

    # Fixed multi-graph combined operators
    S_multi_raw = 0.35 * graphs["doi"] + 0.25 * graphs["cite"] + 0.15 * graphs["auth"] + 0.15 * graphs["sem"] + 0.10 * graphs["topic"]
    S_nodoi_raw = 0.38 * graphs["cite"] + 0.24 * graphs["auth"] + 0.24 * graphs["sem"] + 0.14 * graphs["topic"]

    # Load existing 15-fold OOFs
    _, E4 = exp004()
    idx = E4.index
    idx_df = idx.to_frame(index=False)
    y = E4.label.to_numpy(int)
    yb = (y > 1).astype(np.float64)
    yg = (y - 1) / 4.0

    ctx_models = discover_ctx_models(idx, E4, require_test=False, min_oof_auc=0.78)
    kaggle_abs = discover_kaggle_abs_models(idx, require_test=False, min_auc=0.75)
    local_007 = load_local_exp007_models(idx, require_test=False)
    eq10 = pd.read_pickle(OUT / "exp005_embed_q10_oof.pkl").loc[idx]
    eq2 = pd.read_pickle(OUT / "exp008_embed_q10_v2_oof.pkl").loc[idx]

    def _lz(df_m: pd.DataFrame) -> np.ndarray:
        return logit(np.clip(df_m.loc[idx, "pb"].to_numpy(float), 1e-6, 1.0 - 1e-6))

    def _eg(df_m: pd.DataFrame) -> np.ndarray:
        return df_m.loc[idx, "eg"].to_numpy(float)

    z_e4, g_e4 = _lz(E4), _eg(E4)
    z_ctx = np.mean([_lz(df) for df, _ in ctx_models.values()], axis=0)
    g_ctx = np.mean([_eg(df) for df, _ in ctx_models.values()], axis=0)
    z_sp, g_sp = _lz(kaggle_abs["exp007_abs_specter2"][0]), _eg(kaggle_abs["exp007_abs_specter2"][0])
    z_knn, g_knn = _lz(local_007["exp007_oa_ref_knn"][0]), _eg(local_007["exp007_oa_ref_knn"][0])
    z_eq10, g_eq10 = _lz(eq10), _eg(eq10)
    z_eq2, g_eq2 = _lz(eq2), _eg(eq2)

    z_q10_cl, g_q10_cl = strict_nested_q10_residual(tr, all_meta, idx_df, y)

    # PureTextBase (neural text-only base: E4 + ctx + abs_sp)
    z_pt_oof = 0.38 * z_e4 + 0.38 * z_ctx + 0.24 * z_sp
    pb_pt_oof = _prob(z_pt_oof)
    eg_pt_oof = 0.38 * g_e4 + 0.38 * g_ctx + 0.24 * g_sp

    # CleanHyb_v2_NoQ10 and EXP007_v2 (CleanHyb_v2_Sp) and CleanHyb_v3_EqV2
    z_noq10 = 0.30 * z_e4 + 0.32 * z_ctx + 0.18 * z_sp + 0.15 * z_eq10 + 0.05 * z_knn
    g_noq10 = 0.30 * g_e4 + 0.32 * g_ctx + 0.18 * g_sp + 0.15 * g_eq10 + 0.05 * g_knn
    pb_noq10 = _prob(z_noq10)

    z_v2 = z_noq10 + 0.20 * z_q10_cl
    g_v2 = g_noq10 + 0.23 * g_q10_cl
    pb_v2 = _prob(z_v2)

    z_v3eq = 0.30 * z_e4 + 0.32 * z_ctx + 0.18 * z_sp + 0.15 * z_eq2 + 0.05 * z_knn + 0.20 * z_q10_cl
    g_v3eq = 0.30 * g_e4 + 0.32 * g_ctx + 0.18 * g_sp + 0.15 * g_eq2 + 0.05 * g_knn + 0.23 * g_q10_cl
    pb_v3eq = _prob(z_v3eq)

    # StrictInnerProxy across all 15 folds
    ohe_all = OneHotEncoder(handle_unknown="ignore").fit_transform(s_idx.meta[["venue"]].astype(str)).toarray().astype(np.float32)
    X_proxy_sorted = np.hstack([
        _l2_norm(np.hstack([E_q4b, E_bge, E_sp2, E_sci, s_idx.E7])),
        0.35 * ohe_all,
    ]).astype(np.float32)
    tp = time.time()
    proxy_map = compute_strict_inner_proxy_oofs(tr, X_proxy_sorted, id_to_pos)
    print(f"\nComputed StrictInnerProxy (15 outer x 4 inner folds) in {time.time() - tp:.1f}s", flush=True)

    # Precompute diffused validation residuals for every graph & combined operator
    seeds_a = idx_df["seed"].to_numpy(int)
    folds_a = idx_df["fold"].to_numpy(int)
    ids_a = idx_df["id"].to_numpy(int)
    n_oof = len(y)

    # Lookup map: (seed, scored_id) -> (pb_pt, eg_pt) for PureTextBase
    pt_lookup: dict[tuple[int, int], tuple[float, float]] = {}
    for s_val, pid_val, p_val, g_val in zip(seeds_a, ids_a, pb_pt_oof, eg_pt_oof):
        pt_lookup[(int(s_val), int(pid_val))] = (float(p_val), float(g_val))

    E_proxy_pb = {g: np.zeros(n_oof, dtype=np.float64) for g in g_names}
    E_proxy_eg = {g: np.zeros(n_oof, dtype=np.float64) for g in g_names}
    E_pt_pb = {g: np.zeros(n_oof, dtype=np.float64) for g in g_names}
    E_pt_eg = {g: np.zeros(n_oof, dtype=np.float64) for g in g_names}

    # Nested NNLS C&S residuals (weights fit strictly on inner 4-fold OOF inside ia!)
    nnls_proxy_all_pb = np.zeros(n_oof, dtype=np.float64)
    nnls_proxy_all_eg = np.zeros(n_oof, dtype=np.float64)
    nnls_proxy_nodoi_pb = np.zeros(n_oof, dtype=np.float64)
    nnls_proxy_nodoi_eg = np.zeros(n_oof, dtype=np.float64)

    # Direct combined S_multi / S_nodoi Correct + Smooth arrays
    multi_proxy_corr_pb = np.zeros(n_oof, dtype=np.float64)
    multi_proxy_corr_eg = np.zeros(n_oof, dtype=np.float64)
    multi_pt_corr_pb = np.zeros(n_oof, dtype=np.float64)
    multi_pt_corr_eg = np.zeros(n_oof, dtype=np.float64)
    nodoi_proxy_corr_pb = np.zeros(n_oof, dtype=np.float64)
    nodoi_proxy_corr_eg = np.zeros(n_oof, dtype=np.float64)

    smooth_multi_a10_pb = np.zeros(n_oof, dtype=np.float64)
    smooth_multi_a10_eg = np.zeros(n_oof, dtype=np.float64)
    smooth_multi_a20_pb = np.zeros(n_oof, dtype=np.float64)
    smooth_multi_a20_eg = np.zeros(n_oof, dtype=np.float64)
    smooth_v2_a10_pb = np.zeros(n_oof, dtype=np.float64)
    smooth_v2_a10_eg = np.zeros(n_oof, dtype=np.float64)
    smooth_v2_a20_pb = np.zeros(n_oof, dtype=np.float64)
    smooth_v2_a20_eg = np.zeros(n_oof, dtype=np.float64)

    learned_w_all_pb, learned_w_nodoi_pb = [], []
    tr_ids_arr = tr["id"].to_numpy(int)
    tr_y_arr = tr["label"].to_numpy(int)
    tr_groups = tr["title"].map(title_key).to_numpy()
    tr_scored = scored_mask(tr)

    for s in SEEDS:
        ms = seeds_a == s
        for k, (ia, iv) in enumerate(folds(tr, s)):
            mv = ms & (folds_a == k)
            va_pos = np.array([id_to_pos[int(pid)] for pid in ids_a[mv]], dtype=np.int32)
            ia_idx, pb_in, eg_in = proxy_map[(s, k)]
            assert np.array_equal(ia_idx, ia)
            tr_pos = np.array([id_to_pos[int(pid)] for pid in tr_ids_arr[ia]], dtype=np.int32)
            y_ia = tr_y_arr[ia]
            yb_ia = (y_ia > 1).astype(np.float64)
            yg_ia = (y_ia - 1) / 4.0

            # PureTextBase targets on ia (use inner proxy for iclp rows where PureTextBase isn't scored)
            pb_pt_ia = np.array(
                [pt_lookup[(s, int(tr_ids_arr[i]))][0] if tr_scored[i] else pb_in[idx_loc] for idx_loc, i in enumerate(ia)],
                dtype=np.float64,
            )
            eg_pt_ia = np.array(
                [pt_lookup[(s, int(tr_ids_arr[i]))][1] if tr_scored[i] else eg_in[idx_loc] for idx_loc, i in enumerate(ia)],
                dtype=np.float64,
            )

            # 1) Diffuse each of the 5 graphs on outer-train `ia`
            y_base_proxy = np.column_stack([yb_ia, yg_ia])
            b_proxy = np.column_stack([pb_in, eg_in])
            b_pt = np.column_stack([pb_pt_ia, eg_pt_ia])

            out_va_proxy: dict[str, np.ndarray] = {}
            for g in g_names:
                d_pr = correct_residual(graphs[g], y_base_proxy, b_proxy, tr_pos, alpha=0.75, n_iter=25)
                out_va_proxy[g] = d_pr[va_pos]
                E_proxy_pb[g][mv] = d_pr[va_pos, 0]
                E_proxy_eg[g][mv] = d_pr[va_pos, 1]

                d_pt = correct_residual(graphs[g], y_base_proxy, b_pt, tr_pos, alpha=0.75, n_iter=25)
                E_pt_pb[g][mv] = d_pt[va_pos, 0]
                E_pt_eg[g][mv] = d_pt[va_pos, 1]

            # 2) Combined operators S_multi / S_nodoi
            dm_pr = correct_residual(S_multi_raw, y_base_proxy, b_proxy, tr_pos, alpha=0.75, n_iter=25)
            multi_proxy_corr_pb[mv] = dm_pr[va_pos, 0]
            multi_proxy_corr_eg[mv] = dm_pr[va_pos, 1]

            dm_pt = correct_residual(S_multi_raw, y_base_proxy, b_pt, tr_pos, alpha=0.75, n_iter=25)
            multi_pt_corr_pb[mv] = dm_pt[va_pos, 0]
            multi_pt_corr_eg[mv] = dm_pt[va_pos, 1]

            dn_pr = correct_residual(S_nodoi_raw, y_base_proxy, b_proxy, tr_pos, alpha=0.75, n_iter=25)
            nodoi_proxy_corr_pb[mv] = dn_pr[va_pos, 0]
            nodoi_proxy_corr_eg[mv] = dn_pr[va_pos, 1]

            # 3) Inner-4-fold NNLS weights for the 5 diffused residuals strictly inside `ia`
            inner_skf = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=100 + s * 10 + k)
            X_in_pb = np.zeros((len(ia), len(g_names)), dtype=np.float64)
            X_in_eg = np.zeros((len(ia), len(g_names)), dtype=np.float64)
            for ia2, iv2 in inner_skf.split(np.zeros(len(ia)), y_ia, tr_groups[ia]):
                in_pos = tr_pos[ia2]
                iv2_pos = tr_pos[iv2]
                y_in2 = np.column_stack([yb_ia[ia2], yg_ia[ia2]])
                b_in2 = np.column_stack([pb_in[ia2], eg_in[ia2]])
                for gi, g in enumerate(g_names):
                    dg = correct_residual(graphs[g], y_in2, b_in2, in_pos, alpha=0.75, n_iter=25)
                    X_in_pb[iv2, gi] = dg[iv2_pos, 0]
                    X_in_eg[iv2, gi] = dg[iv2_pos, 1]

            res_in_pb = yb_ia - pb_in
            res_in_eg = yg_ia - eg_in
            sc_ia = tr_scored[ia]
            w_all_pb = _fit_reg_nnls(X_in_pb[sc_ia], res_in_pb[sc_ia], l2_lam=0.05)
            w_all_eg = _fit_reg_nnls(X_in_eg[sc_ia], res_in_eg[sc_ia], l2_lam=0.05)
            w_nd_pb = _fit_reg_nnls(X_in_pb[sc_ia, 1:], res_in_pb[sc_ia], l2_lam=0.05)
            w_nd_eg = _fit_reg_nnls(X_in_eg[sc_ia, 1:], res_in_eg[sc_ia], l2_lam=0.05)
            learned_w_all_pb.append(w_all_pb)
            learned_w_nodoi_pb.append(w_nd_pb)

            X_va_pb = np.column_stack([out_va_proxy[g][:, 0] for g in g_names])
            X_va_eg = np.column_stack([out_va_proxy[g][:, 1] for g in g_names])
            nnls_proxy_all_pb[mv] = X_va_pb @ w_all_pb
            nnls_proxy_all_eg[mv] = X_va_eg @ w_all_eg
            nnls_proxy_nodoi_pb[mv] = X_va_pb[:, 1:] @ w_nd_pb
            nnls_proxy_nodoi_eg[mv] = X_va_eg[:, 1:] @ w_nd_eg

            # 4) Smooth steps (never place any validation labels into F0!)
            # Compute baseline on va + ia_scored in neutral all-node vector (unlabeled test / unlabeled keep corr)
            corr0_pb = np.clip(0.5 + dm_pr[:, 0], 0.0, 1.0)
            corr0_eg = np.clip(0.3 + dm_pr[:, 1], 0.0, 1.0)
            # Better: place exact fold's `pb_noq10[mv]` and `pb_v2[mv]` on val nodes (`va_pos`) and zero residual prior elsewhere
            # Note: smooth_preds overwrites `tr_pos` with exact ground truth `y_base_proxy` (`yb_ia, yg_ia`)!
            # Only outer-train labels enter F0[tr_pos]; val nodes keep model predictions, test nodes keep 0.5/0.3 prior.
            n_nodes = S_multi_raw.shape[0]
            base_noq_corr = np.full((n_nodes, 2), [0.5, 0.3], dtype=np.float64)
            base_noq_corr[va_pos, 0] = np.clip(pb_noq10[mv] + 0.50 * dm_pr[va_pos, 0], 0.0, 1.0)
            base_noq_corr[va_pos, 1] = np.clip(g_noq10[mv] + 0.50 * dm_pr[va_pos, 1], 0.0, 1.0)
            sm10 = smooth_preds(S_multi_raw, y_base_proxy, base_noq_corr, tr_pos, alpha=0.10, n_iter=25)
            sm20 = smooth_preds(S_multi_raw, y_base_proxy, base_noq_corr, tr_pos, alpha=0.20, n_iter=25)
            smooth_multi_a10_pb[mv] = sm10[va_pos, 0]
            smooth_multi_a10_eg[mv] = sm10[va_pos, 1]
            smooth_multi_a20_pb[mv] = sm20[va_pos, 0]
            smooth_multi_a20_eg[mv] = sm20[va_pos, 1]

            base_v2_corr = np.full((n_nodes, 2), [0.5, 0.3], dtype=np.float64)
            base_v2_corr[va_pos, 0] = np.clip(pb_v2[mv] + 0.50 * dn_pr[va_pos, 0], 0.0, 1.0)
            base_v2_corr[va_pos, 1] = np.clip(g_v2[mv] + 0.50 * dn_pr[va_pos, 1], 0.0, 1.0)
            smv10 = smooth_preds(S_nodoi_raw, y_base_proxy, base_v2_corr, tr_pos, alpha=0.10, n_iter=25)
            smv20 = smooth_preds(S_nodoi_raw, y_base_proxy, base_v2_corr, tr_pos, alpha=0.20, n_iter=25)
            smooth_v2_a10_pb[mv] = smv10[va_pos, 0]
            smooth_v2_a10_eg[mv] = smv10[va_pos, 1]
            smooth_v2_a20_pb[mv] = smv20[va_pos, 0]
            smooth_v2_a20_eg[mv] = smv20[va_pos, 1]

    w_mean_all = np.mean(learned_w_all_pb, axis=0)
    w_mean_nodoi = np.mean(learned_w_nodoi_pb, axis=0)
    print(
        f"Nested NNLS avg weights (5 graphs {g_names}): {[round(float(x), 3) for x in w_mean_all]}",
        flush=True,
    )
    print(
        f"Nested NNLS avg weights (NoDOI {no_doi_names}): {[round(float(x), 3) for x in w_mean_nodoi]}",
        flush=True,
    )

    # TABLE 1: Per-Graph Residual Signal Audit
    ha_oof = np.array([ha_lookup[int(pid)] for pid in ids_a], dtype=int) == 1
    true_err_v2 = yb - pb_v2
    true_err_pt = yb - pb_pt_oof
    auc_pt_base = float(roc_auc_score(yb, pb_pt_oof))

    print("\n=== TABLE 1: PER-GRAPH DIFFUSED RESIDUAL AUDIT (15-FOLD OOF) ===")
    table1 = []
    for base_tag, E_pb_map in [("StrictInnerProxy", E_proxy_pb), ("PureTextBase", E_pt_pb)]:
        print(f"  -- Residual Base: {base_tag} (PureTextBase AUC={auc_pt_base:.4f}) --")
        for g in g_names:
            ev = E_pb_map[g]
            corr_pt = float(np.corrcoef(ev, true_err_pt)[0, 1])
            corr_v2 = float(np.corrcoef(ev, true_err_v2)[0, 1])
            corr_v2_abs1 = float(np.corrcoef(ev[ha_oof], true_err_v2[ha_oof])[0, 1])
            v_corrs = {v: round(float(np.corrcoef(ev[(E4["venue"] == v).to_numpy()], true_err_v2[(E4["venue"] == v).to_numpy()])[0, 1]), 4) for v in ("cav", "kr", "lics", "lpnmr")}
            auc_lift = float(roc_auc_score(yb, z_pt_oof + 2.0 * ev)) - auc_pt_base
            row1 = {
                "base": base_tag,
                "graph": g,
                "corr_err_pt": round(corr_pt, 4),
                "corr_err_v2": round(corr_v2, 4),
                "corr_err_v2_abs1": round(corr_v2_abs1, 4),
                "auc_lift_on_pt": round(auc_lift, 5),
                "venue_corr_v2": v_corrs,
            }
            table1.append(row1)
            print(
                f"    graph={g:6s} | corr(err_PT)={corr_pt:+.4f} | corr(err_V2)={corr_v2:+.4f} "
                f"(abs1={corr_v2_abs1:+.4f}) | PT+2*E AUC_d={auc_lift:+.5f} | venues={v_corrs}"
            )

    def _make_df(pb_arr: np.ndarray, eg_arr: np.ndarray) -> pd.DataFrame:
        d = E4.copy()
        d["pb"] = np.clip(np.asarray(pb_arr, dtype=np.float64), 1e-6, 1.0 - 1e-6)
        d["eg"] = np.asarray(eg_arr, dtype=np.float64)
        return d

    # TABLE 2: Pure C&S vs CompactQ10Residual (Replacing q10_cl on NoQ10)
    t2_cands = {
        "NoQ10_alone": _make_df(pb_noq10, g_noq10),
        "EXP007_v2 (NoQ10+q10_cl)": _make_df(pb_v2, g_v2),
        "NoQ10 + CS_doi_only(s=2.0)": _make_df(_prob(z_noq10 + 2.0 * E_proxy_pb["doi"]), g_noq10 + 1.5 * E_proxy_eg["doi"]),
        "NoQ10 + CS_Multi_Proxy": _make_df(_prob(z_noq10 + 2.0 * multi_proxy_corr_pb), g_noq10 + 1.5 * multi_proxy_corr_eg),
        "NoQ10 + CS_Multi_PureText": _make_df(_prob(z_noq10 + 2.0 * multi_pt_corr_pb), g_noq10 + 1.5 * multi_pt_corr_eg),
        "NoQ10 + CS_Multi+Sm(a=0.10)": _make_df(smooth_multi_a10_pb, smooth_multi_a10_eg),
        "NoQ10 + CS_Multi+Sm(a=0.20)": _make_df(smooth_multi_a20_pb, smooth_multi_a20_eg),
        "NoQ10 + CS_NestedNNLS_Prob": _make_df(pb_noq10 + nnls_proxy_all_pb, g_noq10 + nnls_proxy_all_eg),
        "NoQ10 + CS_NestedNNLS_Logit": _make_df(_prob(z_noq10 + 4.0 * nnls_proxy_all_pb), g_noq10 + nnls_proxy_all_eg),
    }

    # TABLE 3: Augmenting EXP007_v2 & CleanHyb_v3_EqV2 with Multi-Graph C&S
    t3_cands = {
        "EXP007_v2 (Baseline)": _make_df(pb_v2, g_v2),
        "V2 + CS_All_Proxy(s=0.6)": _make_df(_prob(z_v2 + 0.60 * multi_proxy_corr_pb), g_v2 + 0.50 * multi_proxy_corr_eg),
        "V2 + CS_All_Proxy(s=1.2)": _make_df(_prob(z_v2 + 1.20 * multi_proxy_corr_pb), g_v2 + 1.00 * multi_proxy_corr_eg),
        "V2 + CS_All_PureText(s=1.2)": _make_df(_prob(z_v2 + 1.20 * multi_pt_corr_pb), g_v2 + 1.00 * multi_pt_corr_eg),
        "V2 + CS_NoDOI_Proxy(s=0.8)": _make_df(_prob(z_v2 + 0.80 * nodoi_proxy_corr_pb), g_v2 + 0.65 * nodoi_proxy_corr_eg),
        "V2 + CS_NoDOI_Proxy(s=1.5)": _make_df(_prob(z_v2 + 1.50 * nodoi_proxy_corr_pb), g_v2 + 1.20 * nodoi_proxy_corr_eg),
        "V2 + CS_NoDOI_Prob(w=0.5)": _make_df(pb_v2 + 0.50 * nodoi_proxy_corr_pb, g_v2 + 0.50 * nodoi_proxy_corr_eg),
        "V2 + CS_NoDOI+Sm(a=0.10)": _make_df(smooth_v2_a10_pb, smooth_v2_a10_eg),
        "V2 + CS_NoDOI+Sm(a=0.20)": _make_df(smooth_v2_a20_pb, smooth_v2_a20_eg),
        "V2 + CS_NestedNNLS_All": _make_df(_prob(z_v2 + 2.0 * nnls_proxy_all_pb), g_v2 + nnls_proxy_all_eg),
        "V2 + CS_NestedNNLS_NoDOI": _make_df(_prob(z_v2 + 2.0 * nnls_proxy_nodoi_pb), g_v2 + nnls_proxy_nodoi_eg),
        "V3EqV2 (0.63794)": _make_df(pb_v3eq, g_v3eq),
        "V3EqV2 + CS_NoDOI_Proxy(s=1.2)": _make_df(_prob(z_v3eq + 1.20 * nodoi_proxy_corr_pb), g_v3eq + 1.00 * nodoi_proxy_corr_eg),
        "V3EqV2 + CS_NestedNNLS_NoDOI": _make_df(_prob(z_v3eq + 2.0 * nnls_proxy_nodoi_pb), g_v3eq + nnls_proxy_nodoi_eg),
        "V3EqV2 + CS_NestedNNLS_All": _make_df(_prob(z_v3eq + 2.0 * nnls_proxy_all_pb), g_v3eq + nnls_proxy_all_eg),
    }

    base_df = t3_cands["EXP007_v2 (Baseline)"]
    base_pols = eval_policies_15f(base_df)
    base_t55_scores = base_pols["FixedT55"]["fold_scores"]

    def _run_table(title: str, cand_dict: dict[str, pd.DataFrame], policies: tuple[str, ...]) -> list[dict]:
        print(f"\n=== {title} ===")
        rows_out = []
        for cname, cdf in cand_dict.items():
            aucs = _eval_split_auc(cdf, ha_lookup)
            pols = eval_policies_15f(cdf)
            for pname in policies:
                pr = pols[pname]
                d = pr["fold_scores"] - base_t55_scores
                d_seeds = {str(s): round(float(d[s * 5 : (s + 1) * 5].mean()), 5) for s in SEEDS}
                win298, _ = subsample_298_win_rate(cdf, base_df, policy=pname, n_draws=210)
                r_obj = {
                    "cand": cname,
                    "policy": pname,
                    "honest": round(pr["honest"], 5),
                    "delta_vs_v2": round(float(d.mean()), 5),
                    "wins_15": int((d > 0).sum()),
                    "by_seed_d": d_seeds,
                    "win_298": round(win298, 4),
                    "auc_all": round(aucs["all"], 4),
                    "auc_abs1": round(aucs["has_abs_1"], 4),
                    "auc_abs0": round(aucs["has_abs_0"], 4),
                    "venues": {v: round(aucs[v], 4) for v in ("cav", "kr", "lics", "lpnmr")},
                    "Q": round(pr["Q"], 4),
                    "R": round(pr["R"], 4),
                    "share": round(pr["share"], 3),
                }
                rows_out.append(r_obj)
                print(
                    f"  {cname:30s} + {pname:12s} | CV={pr['honest']:.5f} d={d.mean():+.5f} ({int((d>0).sum()):2d}/15) "
                    f"{d_seeds} | w298={win298*100:5.1f}% | AUC={aucs['all']:.4f} (abs1={aucs['has_abs_1']:.4f} "
                    f"lics={aucs['lics']:.4f} cav={aucs['cav']:.4f})"
                )
        return rows_out

    t2_rows = _run_table("TABLE 2: PURE C&S VS Q10_CL (REPLACING q10_cl)", t2_cands, ("FixedT55", "P0_baseline"))
    t3_rows = _run_table("TABLE 3 & 4: AUGMENTING EXP007_v2 / V3EqV2 WITH MULTI-GRAPH C&S", t3_cands, ("FixedT55", "P0_baseline", "P3_plugin_g1"))

    out_path = OUT / "exp009_multigraph_cs_summary.json"
    out_path.write_text(
        json.dumps(
            {
                "graph_stats": g_stats,
                "nnls_avg_weights": {
                    "all_5": [round(float(x), 4) for x in w_mean_all],
                    "no_doi_4": [round(float(x), 4) for x in w_mean_nodoi],
                },
                "table1_per_graph": table1,
                "table2_replace_q10": t2_rows,
                "table3_augment_v2": t3_rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved {out_path} in {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        raise SystemExit(main())
