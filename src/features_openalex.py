"""OpenAlex metadata, citation/bibliographic-coupling graph, and leak-free feature builders.

Reads `data/external/openalex_all.jsonl` (fetched identically across train+test).
All unsupervised graph affinity matrices (referenced_works TF-IDF cosine, direct intra-corpus
citations, OpenAlex topics/concepts TF-IDF cosine, OpenAlex author_id TF-IDF cosine, metadata z-scores)
are built once in `OpenAlexIndex`.

All target-derived statistics (label propagation along citation/ref/topic/author graphs, topic target
encodings) are computed strictly inside each training fold, using 5-fold inner StratifiedGroupKFold
(grouped by `title_key`) for training rows to avoid LOO target inversion.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data import ROOT, VENUES, title_key

OA_CACHE = ROOT / "data" / "external" / "openalex_all.jsonl"
INNER_SPLITS = 5


def load_oa_records(path: Path = OA_CACHE) -> dict[int, dict]:
    if not path.exists():
        raise FileNotFoundError(f"Missing OpenAlex cache at {path}; run scripts/fetch_openalex.py first.")
    out: dict[int, dict] = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                r = json.loads(line)
                out[int(r["id"])] = r
    return out


def _identity(tokens):
    return list(tokens)


def _l2_norm_rows(mat: sparse.csr_matrix) -> sparse.csr_matrix:
    sq = np.asarray(mat.power(2).sum(axis=1)).ravel()
    inv = np.where(sq > 0, 1.0 / np.sqrt(np.maximum(sq, 1e-12)), 0.0)
    return sparse.diags(inv) @ mat


def format_topics_text(rec: dict | None, max_topics: int = 3, max_kw: int = 5) -> str:
    if not rec or not rec.get("matched"):
        return ""
    parts: list[str] = []
    pt = rec.get("primary_topic") or {}
    if pt.get("subfield"):
        parts.append(str(pt["subfield"]))
    for name, _ in (rec.get("topics") or [])[:max_topics]:
        if name and name not in parts:
            parts.append(str(name))
    for kw in (rec.get("keywords") or [])[:max_kw]:
        if kw and kw not in parts:
            parts.append(str(kw))
    return "; ".join(parts)


@dataclass
class OpenAlexIndex:
    """Unsupervised OpenAlex index aligned to sorted `all_meta['id']` (train + test)."""

    meta: pd.DataFrame
    records: list[dict]
    id_to_idx: dict[int, int]
    X_sparse_all: sparse.csr_matrix
    S_ref: np.ndarray
    S_topic: np.ndarray
    S_auth: np.ndarray
    A_cite_out: np.ndarray
    A_cite_in: np.ndarray
    A_cite_sym: np.ndarray
    static_df: pd.DataFrame
    primary_topic_arr: np.ndarray
    subfield_arr: np.ndarray
    author_ids_list: list[list[str]]

    @classmethod
    def build(cls, all_meta: pd.DataFrame, cache_path: Path = OA_CACHE) -> "OpenAlexIndex":
        oa_map = load_oa_records(cache_path)
        df = all_meta.sort_values("id").reset_index(drop=True).copy()
        n = len(df)
        ids = df["id"].to_numpy(int)
        id_to_idx = {int(pid): i for i, pid in enumerate(ids)}
        recs = [oa_map[int(pid)] for pid in ids]

        # Build sparse token corpora
        ref_tokens = [r.get("referenced_works") or [] for r in recs]
        auth_tokens = [r.get("author_ids") or [] for r in recs]
        inst_tokens = [r.get("institution_ids") or [] for r in recs]

        topic_docs = []
        for r in recs:
            bits = []
            pt = r.get("primary_topic") or {}
            if pt.get("name"):
                bits.extend([str(pt["name"])] * 2)
            if pt.get("subfield"):
                bits.append(str(pt["subfield"]))
            for name, sc in r.get("topics") or []:
                rep = 2 if sc >= 0.7 else 1
                bits.extend([str(name)] * rep)
            for name, sc in r.get("concepts") or []:
                if sc >= 0.35:
                    bits.append(str(name))
            for kw in r.get("keywords") or []:
                bits.append(str(kw))
            topic_docs.append(" | ".join(bits))

        vec_ref = TfidfVectorizer(analyzer=_identity, min_df=2, sublinear_tf=True, norm="l2")
        X_ref = vec_ref.fit_transform(ref_tokens).astype(np.float32)

        vec_topic = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, strip_accents="unicode", norm="l2")
        X_topic = vec_topic.fit_transform(topic_docs).astype(np.float32)

        vec_auth = TfidfVectorizer(analyzer=_identity, min_df=2, sublinear_tf=True, norm="l2")
        X_auth = vec_auth.fit_transform(auth_tokens).astype(np.float32)

        vec_inst = TfidfVectorizer(analyzer=_identity, min_df=2, sublinear_tf=True, norm="l2")
        X_inst = vec_inst.fit_transform(inst_tokens).astype(np.float32)

        types = np.array([str(r.get("type") or "unknown") for r in recs]).reshape(-1, 1)
        vy_cat = df[["venue", "year"]].astype(str)
        X_cat = OneHotEncoder(handle_unknown="ignore").fit_transform(
            np.column_stack([vy_cat.to_numpy(), types])
        ).astype(np.float32)

        # Combined sparse matrix for oa_sparse_linear
        X_sparse_all = sparse.hstack([X_ref, X_topic, 0.7 * X_auth, 0.5 * X_inst, 0.5 * X_cat]).tocsr()

        # Dense similarity matrices (3090 x 3090, ~38 MB float32 each -> very fast matrix ops)
        S_ref = (X_ref @ X_ref.T).toarray().astype(np.float32)
        S_topic = (X_topic @ X_topic.T).toarray().astype(np.float32)
        S_auth = (X_auth @ X_auth.T).toarray().astype(np.float32)
        for S in (S_ref, S_topic, S_auth):
            np.fill_diagonal(S, 0.0)

        # Direct intra-corpus citation matrices
        oa_to_idx = {r["oa_id"]: i for i, r in enumerate(recs) if r.get("oa_id")}
        A_out = np.zeros((n, n), dtype=np.float32)
        for i, r in enumerate(recs):
            for w in r.get("referenced_works") or []:
                j = oa_to_idx.get(w)
                if j is not None and j != i:
                    A_out[i, j] = 1.0
        A_in = A_out.T.copy()
        A_sym = np.maximum(A_out, A_in)

        # Unsupervised structured OpenAlex metadata features
        matched = np.array([float(bool(r.get("matched"))) for r in recs], dtype=np.float32)
        has_abs = np.array([float(bool(r.get("abstract"))) for r in recs], dtype=np.float32)
        abs_words = np.array([len(str(r.get("abstract") or "").split()) for r in recs], dtype=np.float32)
        n_refs_raw = np.array([float(r.get("referenced_works_count") or 0) for r in recs], dtype=np.float32)
        n_refs_list = np.array([float(len(r.get("referenced_works") or [])) for r in recs], dtype=np.float32)
        has_refs = (n_refs_list > 0).astype(np.float32)
        cited_by = np.array([float(r.get("cited_by_count") or 0) for r in recs], dtype=np.float32)
        log_cited = np.log1p(cited_by).astype(np.float32)

        # Unsupervised (venue, year) z-score of log_cited over matched papers
        df_tmp = pd.DataFrame({"venue": df["venue"], "year": df["year"], "lc": log_cited, "m": matched})
        vy_mu = df_tmp.groupby(["venue", "year"])["lc"].transform("mean").to_numpy(np.float32)
        vy_sd = df_tmp.groupby(["venue", "year"])["lc"].transform("std").fillna(1.0).replace(0.0, 1.0).to_numpy(np.float32)
        cited_z_vy = np.where(matched > 0, (log_cited - vy_mu) / np.maximum(vy_sd, 0.25), 0.0).astype(np.float32)

        page_cnt = np.array([float(r.get("page_count") or -1) for r in recs], dtype=np.float32)
        has_pages = (page_cnt > 0).astype(np.float32)
        is_oa = np.array([float(bool(r.get("is_oa"))) for r in recs], dtype=np.float32)
        n_authors = np.array([float(len(r.get("author_ids") or [])) for r in recs], dtype=np.float32)
        n_insts = np.array([float(len(r.get("institution_ids") or [])) for r in recs], dtype=np.float32)
        n_topics = np.array([float(len(r.get("topics") or [])) for r in recs], dtype=np.float32)
        n_concepts = np.array([float(len(r.get("concepts") or [])) for r in recs], dtype=np.float32)
        pt_score = np.array([float((r.get("primary_topic") or {}).get("score") or 0.0) for r in recs], dtype=np.float32)
        n_cite_out_corpus = A_out.sum(axis=1)
        n_cite_in_corpus = A_in.sum(axis=1)
        is_conf = np.array([float(r.get("type") == "conference-paper") for r in recs], dtype=np.float32)
        is_article = np.array([float(r.get("type") == "article") for r in recs], dtype=np.float32)

        static_dict: dict[str, np.ndarray] = {
            "oa_matched": matched,
            "oa_has_abs": has_abs,
            "oa_log_abs_words": np.log1p(abs_words),
            "oa_has_refs": has_refs,
            "oa_log_refs": np.log1p(n_refs_raw),
            "oa_log_cited": log_cited,
            "oa_cited_z_vy": cited_z_vy,
            "oa_page_cnt": page_cnt,
            "oa_has_pages": has_pages,
            "oa_is_oa": is_oa,
            "oa_n_authors": n_authors,
            "oa_n_insts": n_insts,
            "oa_n_topics": n_topics,
            "oa_n_concepts": n_concepts,
            "oa_pt_score": pt_score,
            "oa_log_cite_out_c": np.log1p(n_cite_out_corpus),
            "oa_log_cite_in_c": np.log1p(n_cite_in_corpus),
            "oa_is_conf": is_conf,
            "oa_is_article": is_article,
            "oa_year_num": (df["year"].to_numpy(np.float32) - 2020.0),
        }
        for v in VENUES:
            static_dict[f"oa_venue_{v}"] = (df["venue"] == v).to_numpy(np.float32)

        pt_arr = np.array([str((r.get("primary_topic") or {}).get("name") or "_none_") for r in recs], dtype=object)
        sf_arr = np.array([str((r.get("primary_topic") or {}).get("subfield") or "_none_") for r in recs], dtype=object)
        auth_list = [list(dict.fromkeys(r.get("author_ids") or [])) for r in recs]

        return cls(
            meta=df,
            records=recs,
            id_to_idx=id_to_idx,
            X_sparse_all=X_sparse_all,
            S_ref=S_ref,
            S_topic=S_topic,
            S_auth=S_auth,
            A_cite_out=A_out,
            A_cite_in=A_in,
            A_cite_sym=A_sym,
            static_df=pd.DataFrame(static_dict),
            primary_topic_arr=pt_arr,
            subfield_arr=sf_arr,
            author_ids_list=auth_list,
        )

    def idx_of(self, ids) -> np.ndarray:
        return np.array([self.id_to_idx[int(pid)] for pid in ids], dtype=np.int32)

    def sparse_rows(self, ids) -> sparse.csr_matrix:
        return self.X_sparse_all[self.idx_of(ids)]


def _sim_topk_propagation(
    S_sub: np.ndarray,
    y_fit: np.ndarray,
    prior_q: np.ndarray,
    ks: tuple[int, ...] = (10, 30),
    m_smooth: float = 2.0,
    power: float = 2.0,
) -> np.ndarray:
    """Compute similarity-weighted ordinal label propagation features from fit -> target."""
    n_tgt = S_sub.shape[0]
    Q_fit = np.column_stack([(y_fit >= thr).astype(np.float32) for thr in (2, 3, 4, 5)])
    feats: list[np.ndarray] = []

    S_pos = np.maximum(S_sub, 0.0)
    # Summary connectivity stats
    s_max = S_pos.max(axis=1)
    s_cnt05 = np.log1p((S_pos > 0.05).sum(axis=1).astype(np.float32))
    feats.extend([s_max, s_cnt05])

    for k in ks:
        kk = min(k, S_pos.shape[1])
        top_idx = np.argpartition(-S_pos, kk - 1, axis=1)[:, :kk]
        sims = np.take_along_axis(S_pos, top_idx, axis=1)
        w = np.power(sims, power)
        w_sum = w.sum(axis=1, keepdims=True)
        # Bayesian smooth toward fold prior
        q_num = np.einsum("ij,ijc->ic", w, Q_fit[top_idx]) + m_smooth * prior_q[None, :]
        q_hat = q_num / (w_sum + m_smooth)
        feats.append(q_hat)
        feats.append(np.log1p(w_sum.ravel()))
    return np.column_stack(feats).astype(np.float32)


def _direct_cite_propagation(
    A_sub: np.ndarray,
    y_fit: np.ndarray,
    prior_q: np.ndarray,
    m_smooth: float = 1.5,
) -> np.ndarray:
    Q_fit = np.column_stack([(y_fit >= thr).astype(np.float32) for thr in (2, 3, 4, 5)])
    cnt = A_sub.sum(axis=1, keepdims=True)
    q_hat = (A_sub @ Q_fit + m_smooth * prior_q[None, :]) / (cnt + m_smooth)
    return np.column_stack([q_hat, np.log1p(cnt.ravel())]).astype(np.float32)


def _cat_target_features(
    cats_fit: np.ndarray,
    y_fit: np.ndarray,
    cats_tgt: np.ndarray,
    prior_q2: float,
    prior_g: float,
    m_smooth: float = 5.0,
) -> np.ndarray:
    yb = (y_fit > 1).astype(np.float64)
    yg = (y_fit - 1.0) / 4.0
    sums_b: dict[str, float] = {}
    sums_g: dict[str, float] = {}
    cnts: dict[str, int] = {}
    for c, b, g in zip(cats_fit, yb, yg):
        if c == "_none_":
            continue
        sums_b[c] = sums_b.get(c, 0.0) + b
        sums_g[c] = sums_g.get(c, 0.0) + g
        cnts[c] = cnts.get(c, 0) + 1
    out = np.zeros((len(cats_tgt), 3), dtype=np.float32)
    for i, c in enumerate(cats_tgt):
        n = cnts.get(c, 0)
        sb = sums_b.get(c, 0.0)
        sg = sums_g.get(c, 0.0)
        out[i, 0] = (sb + m_smooth * prior_q2) / (n + m_smooth)
        out[i, 1] = (sg + m_smooth * prior_g) / (n + m_smooth)
        out[i, 2] = np.log1p(n)
    return out


def _oa_author_target_features(
    auths_fit: list[list[str]],
    y_fit: np.ndarray,
    auths_tgt: list[list[str]],
    prior_q2: float,
    prior_g: float,
    m_smooth: float = 3.0,
) -> np.ndarray:
    yb = (y_fit > 1).astype(np.float64)
    yg = (y_fit - 1.0) / 4.0
    sums_b: dict[str, float] = {}
    sums_g: dict[str, float] = {}
    cnts: dict[str, int] = {}
    for lst, b, g in zip(auths_fit, yb, yg):
        for a in lst:
            sums_b[a] = sums_b.get(a, 0.0) + b
            sums_g[a] = sums_g.get(a, 0.0) + g
            cnts[a] = cnts.get(a, 0) + 1
    out = np.zeros((len(auths_tgt), 5), dtype=np.float32)
    for i, lst in enumerate(auths_tgt):
        bs, gs, ns = [], [], []
        for a in lst:
            n = cnts.get(a, 0)
            if n > 0:
                bs.append((sums_b[a] + m_smooth * prior_q2) / (n + m_smooth))
                gs.append((sums_g[a] + m_smooth * prior_g) / (n + m_smooth))
                ns.append(n)
        out[i, 0] = max(bs) if bs else prior_q2
        out[i, 1] = float(np.mean(bs)) if bs else prior_q2
        out[i, 2] = max(gs) if gs else prior_g
        out[i, 3] = float(np.mean(gs)) if gs else prior_g
        out[i, 4] = np.log1p(sum(ns))
    return out


def compute_graph_features_split(
    oa_idx: OpenAlexIndex,
    fit_df: pd.DataFrame,
    tgt_df: pd.DataFrame,
    prior_override: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute leak-free graph propagation & OpenAlex target-encoded features from `fit_df` onto `tgt_df`.

    Returns `(prop_feats, gbdt_target_feats)`:
      - `prop_feats`: similarity propagation over S_ref, S_topic, S_auth, and direct citations A_cite_*
      - `gbdt_target_feats`: primary_topic, subfield, and OA author_id smoothed rates
    """
    fit_i = oa_idx.idx_of(fit_df["id"])
    tgt_i = oa_idx.idx_of(tgt_df["id"])
    y_fit = fit_df["label"].to_numpy(int)

    # Prior vector (q2, q3, q4, q5) using non-iclp if available or full fold
    if prior_override is not None:
        prior_q = prior_override
    else:
        prior_q = np.array([(y_fit >= thr).mean() for thr in (2, 3, 4, 5)], dtype=np.float32)
    prior_q2 = float(prior_q[0])
    prior_g = float(prior_q.mean())

    p_ref = _sim_topk_propagation(oa_idx.S_ref[np.ix_(tgt_i, fit_i)], y_fit, prior_q, ks=(10, 30), m_smooth=2.0, power=2.0)
    p_top = _sim_topk_propagation(oa_idx.S_topic[np.ix_(tgt_i, fit_i)], y_fit, prior_q, ks=(15, 40), m_smooth=2.5, power=2.0)
    p_aut = _sim_topk_propagation(oa_idx.S_auth[np.ix_(tgt_i, fit_i)], y_fit, prior_q, ks=(8, 20), m_smooth=2.0, power=1.5)
    c_out = _direct_cite_propagation(oa_idx.A_cite_out[np.ix_(tgt_i, fit_i)], y_fit, prior_q, m_smooth=1.5)
    c_in = _direct_cite_propagation(oa_idx.A_cite_in[np.ix_(tgt_i, fit_i)], y_fit, prior_q, m_smooth=1.5)
    c_sym = _direct_cite_propagation(oa_idx.A_cite_sym[np.ix_(tgt_i, fit_i)], y_fit, prior_q, m_smooth=1.5)
    prop_feats = np.hstack([p_ref, p_top, p_aut, c_out, c_in, c_sym]).astype(np.float32)

    pt_fit, pt_tgt = oa_idx.primary_topic_arr[fit_i], oa_idx.primary_topic_arr[tgt_i]
    sf_fit, sf_tgt = oa_idx.subfield_arr[fit_i], oa_idx.subfield_arr[tgt_i]
    au_fit = [oa_idx.author_ids_list[i] for i in fit_i]
    au_tgt = [oa_idx.author_ids_list[i] for i in tgt_i]

    te_pt = _cat_target_features(pt_fit, y_fit, pt_tgt, prior_q2, prior_g, m_smooth=5.0)
    te_sf = _cat_target_features(sf_fit, y_fit, sf_tgt, prior_q2, prior_g, m_smooth=8.0)
    te_au = _oa_author_target_features(au_fit, y_fit, au_tgt, prior_q2, prior_g, m_smooth=3.0)
    gbdt_te = np.hstack([te_pt, te_sf, te_au]).astype(np.float32)
    return prop_feats, gbdt_te


def build_fold_graph_matrices(
    oa_idx: OpenAlexIndex,
    f_df: pd.DataFrame,
    v_df: pd.DataFrame,
    inner_seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build strict 5-fold inner-OOF features for `f_df` (training fold) and full-fold features for `v_df`.

    Returns `(prop_tr, prop_va, full_gbdt_tr, full_gbdt_va)`.
    """
    n_tr = len(f_df)
    groups = f_df["title"].map(title_key).to_numpy()
    y_tr = f_df["label"].to_numpy(int)
    skf = StratifiedGroupKFold(n_splits=INNER_SPLITS, shuffle=True, random_state=inner_seed)

    prop_tr = None
    gte_tr = None
    for in_tr, in_va in skf.split(np.zeros(n_tr), y_tr, groups):
        p_va, g_va = compute_graph_features_split(oa_idx, f_df.iloc[in_tr], f_df.iloc[in_va])
        if prop_tr is None:
            prop_tr = np.zeros((n_tr, p_va.shape[1]), dtype=np.float32)
            gte_tr = np.zeros((n_tr, g_va.shape[1]), dtype=np.float32)
        prop_tr[in_va] = p_va
        gte_tr[in_va] = g_va

    prop_va, gte_va = compute_graph_features_split(oa_idx, f_df, v_df)

    tr_static = oa_idx.static_df.iloc[oa_idx.idx_of(f_df["id"])].to_numpy(np.float32)
    va_static = oa_idx.static_df.iloc[oa_idx.idx_of(v_df["id"])].to_numpy(np.float32)

    full_gbdt_tr = np.hstack([tr_static, prop_tr, gte_tr]).astype(np.float32)
    full_gbdt_va = np.hstack([va_static, prop_va, gte_va]).astype(np.float32)
    return prop_tr, prop_va, full_gbdt_tr, full_gbdt_va


def fit_predict_ordinal_logreg(
    Xtr: np.ndarray | sparse.csr_matrix,
    ytr: np.ndarray,
    Xva: np.ndarray | sparse.csr_matrix,
    C: float = 0.2,
    standardize: bool = True,
    max_iter: int = 1000,
    seed: int = 0,
) -> np.ndarray:
    """Fit 4 binary logistic regressions for cumulative ordinal heads q2, q3, q4, q5 -> shape (N_va, 4)."""
    if standardize and not sparse.issparse(Xtr):
        sc = StandardScaler().fit(Xtr)
        Xtr_u, Xva_u = sc.transform(Xtr), sc.transform(Xva)
    else:
        Xtr_u, Xva_u = Xtr, Xva

    qs = np.zeros((Xva_u.shape[0], 4), dtype=np.float64)
    for j, thr in enumerate((2, 3, 4, 5)):
        yb = (ytr >= thr).astype(int)
        clf = LogisticRegression(C=C, max_iter=max_iter, random_state=seed + j)
        clf.fit(Xtr_u, yb)
        qs[:, j] = clf.predict_proba(Xva_u)[:, 1]
    return qs
