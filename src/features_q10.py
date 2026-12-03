"""Leak-free Q-10 (id/proceedings structure), DOI volume, clustering, and co-author graph features.

Unsupervised structure (id ordering within (venue, year), DOI parsing, title embedding cosine similarities,
co-author topology, and Ward session clustering) is computed over train+test metadata only (NFR-05, Q-10 approved
2026-11-25).

CRITICAL ANTI-LEAKAGE / ANTI-LOO-INVERSION DESIGN:
All target-derived features on the training fold (`loo=True`) are computed via a strict 5-fold inner CV
(StratifiedGroupKFold grouped by normalised title) rather than leave-one-out subtraction. Leave-one-out
subtraction creates a `-own_y / (N-1)` inversion inside groups that GBDTs immediately memorize (tr_AUC 0.9997,
va_AUC 0.62). Using 5-fold inner out-of-fold for ALL target features (text, LP, kNN, author, DOI volume,
cluster, and id-neighborhood) completely eliminates this artifact.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import OneHotEncoder

from src.data import VENUES, title_key
from src.embeddings import title_embeddings
from src.models import _author_stats, author_target_features

EMB7 = ("minilm", "mpnet", "specter", "scincl", "bge_large", "e5_large", "gte_large")
EMB3 = ("minilm", "mpnet", "specter")
TITLE_REGEX = (
    ("kw_proceedings", r"\bproceedings\b"),
    ("kw_front_matter", r"\bfront matter\b"),
    ("kw_preface", r"\bpreface\b"),
    ("kw_workshop", r"\bworkshop\b"),
    ("kw_short", r"\bshort paper\b"),
    ("kw_invited", r"\binvited\b"),
    ("kw_abstract", r"\babstract\b"),
    ("kw_tool", r"\b(?:tool|system|solver|checker)\b"),
    ("kw_benchmark", r"\bbenchmark(?:s|ing)?\b"),
    ("kw_survey", r"\b(?:survey|overview|review)\b"),
    ("kw_tutorial", r"\btutorial\b"),
    ("kw_demo", r"\bdemo(?:nstration)?\b"),
)
DOI_TYPES = ("springer_lncs", "ieee", "acm", "eptcs", "kr_ijcai", "ceur", "s2", "other")


def parse_doi(d: str) -> tuple[str, int, str]:
    """Extract (volume_key, paper_number_in_volume, publisher_type) from a DOI or URL string."""
    s = str(d).strip()
    sl = s.lower()
    if "semanticscholar" in sl:
        return "s2", -1, "s2"
    if "ceur-ws" in sl:
        m = re.search(r"(vol-\d+)", sl)
        return (f"ceur:{m.group(1)}" if m else "ceur"), -1, "ceur"
    if sl.startswith("10.1007/"):
        m = re.match(r"^(.+)_(\d+)$", s)
        if m:
            return m.group(1), int(m.group(2)), "springer_lncs"
        return s.rsplit("/", 1)[0], -1, "springer_lncs"
    if sl.startswith("10.1109/"):
        m = re.match(r"^(.+?)\.(\d+)$", s)
        if m:
            return m.group(1), int(m.group(2)), "ieee"
        return s.rsplit("/", 1)[0], -1, "ieee"
    if sl.startswith("10.1145/"):
        m = re.match(r"^(.+?)\.(\d+)$", s)
        if m:
            return m.group(1), int(m.group(2)), "acm"
        return s.rsplit("/", 1)[0], -1, "acm"
    if sl.startswith("10.4204/eptcs"):
        m = re.match(r"^(.+?)\.(\d+)$", s)
        if m:
            return m.group(1), int(m.group(2)), "eptcs"
        return "10.4204/eptcs", -1, "eptcs"
    if sl.startswith("10.24963/"):
        m = re.match(r"^(.+?)/(\d+)$", s)
        if m:
            return m.group(1), int(m.group(2)), "kr_ijcai"
        return s.rsplit("/", 1)[0], -1, "kr_ijcai"
    m = re.match(r"^(.+?)[_./](\d+)$", s)
    if m:
        return m.group(1), int(m.group(2)), "other"
    return (s.split("/")[0] if "/" in s else "other"), -1, "other"


def _row_norm(mat: sparse.csr_matrix) -> sparse.csr_matrix:
    rs = np.asarray(mat.sum(axis=1)).ravel()
    inv = np.where(rs > 0, 1.0 / np.maximum(rs, 1e-12), 0.0)
    return sparse.diags(inv) @ mat


@dataclass
class StaticMetaIndex:
    """Unsupervised structural index built once over train+test metadata (no labels)."""

    meta: pd.DataFrame
    id_to_idx: dict[int, int]
    E3: np.ndarray
    E7: np.ndarray
    svd16: np.ndarray
    static_feats: np.ndarray
    static_names: list[str]
    P_multi: sparse.csr_matrix
    P_auth: sparse.csr_matrix

    @classmethod
    def build(cls, all_meta: pd.DataFrame) -> "StaticMetaIndex":
        df = all_meta.sort_values("id").reset_index(drop=True).copy()
        n = len(df)
        ids = df["id"].to_numpy(int)
        id_to_idx = {int(pid): i for i, pid in enumerate(ids)}

        # Positional structure within (venue, year)
        df["pos"] = df.groupby(["venue", "year"]).cumcount()
        df["cnt"] = df.groupby(["venue", "year"])["id"].transform("count")
        df["rel_pos"] = df["pos"] / np.maximum(df["cnt"] - 1, 1)
        df["dist_from_end"] = df["cnt"] - 1 - df["pos"]

        # DOI parsing
        parsed = [parse_doi(d) for d in df["doi"]]
        df["doi_vol"] = [p[0] for p in parsed]
        df["doi_num"] = [p[1] for p in parsed]
        df["doi_type"] = [p[2] for p in parsed]
        df["vol_cnt"] = df.groupby("doi_vol")["id"].transform("count")

        vol_max = df.groupby("doi_vol")["doi_num"].transform("max").replace(-1, 1)
        df["doi_rel_num"] = np.where(df["doi_num"] >= 0, df["doi_num"] / np.maximum(vol_max, 1), -1.0)

        # Load cached L2-normalised embeddings
        E3 = np.hstack([title_embeddings(df, k) for k in EMB3]).astype(np.float32)
        E3 /= np.maximum(np.linalg.norm(E3, axis=1, keepdims=True), 1e-9)

        E7 = np.hstack([title_embeddings(df, k) for k in EMB7]).astype(np.float32)
        E7 /= np.maximum(np.linalg.norm(E7, axis=1, keepdims=True), 1e-9)

        svd16 = TruncatedSVD(n_components=16, random_state=42).fit_transform(E7).astype(np.float32)

        # Unsupervised Ward session clustering within each (venue, year)
        svd12 = TruncatedSVD(n_components=12, random_state=42).fit_transform(E3)
        clusters = np.empty(n, dtype=object)
        for (v, yr), g in df.groupby(["venue", "year"]):
            idx = g.index.to_numpy()
            if len(idx) < 6:
                for i in idx:
                    clusters[i] = f"{v}_{yr}_0"
                continue
            k_clu = max(2, min(8, len(idx) // 12))
            Xc = np.column_stack([2.5 * g["rel_pos"].to_numpy(), svd12[idx]])
            labs = AgglomerativeClustering(n_clusters=k_clu, linkage="ward").fit_predict(Xc)
            for i, cl in zip(idx, labs):
                clusters[i] = f"{v}_{yr}_{int(cl)}"
        df["cluster_id"] = clusters
        df["clu_cnt"] = df.groupby("cluster_id")["id"].transform("count")

        # Unsupervised neighbor similarity cohesion & boundary detectors (using E3)
        sim_left3 = np.zeros(n, dtype=np.float32)
        sim_right3 = np.zeros(n, dtype=np.float32)
        sim_max_adj = np.zeros(n, dtype=np.float32)
        sim_vy_mean = np.zeros(n, dtype=np.float32)
        sim_vol_mean = np.zeros(n, dtype=np.float32)

        for (_, _), g in df.groupby(["venue", "year"]):
            idx = g.index.to_numpy()
            S = E3[idx] @ E3[idx].T
            m = len(idx)
            if m > 1:
                sim_vy_mean[idx] = (S.sum(axis=1) - 1.0) / (m - 1)
            for pos_i, row_i in enumerate(idx):
                l_idx = [p for p in range(max(0, pos_i - 3), pos_i)]
                r_idx = [p for p in range(pos_i + 1, min(m, pos_i + 4))]
                sim_left3[row_i] = S[pos_i, l_idx].mean() if l_idx else sim_vy_mean[row_i]
                sim_right3[row_i] = S[pos_i, r_idx].mean() if r_idx else sim_vy_mean[row_i]
                adj = []
                if pos_i > 0:
                    adj.append(S[pos_i, pos_i - 1])
                if pos_i + 1 < m:
                    adj.append(S[pos_i, pos_i + 1])
                sim_max_adj[row_i] = max(adj) if adj else sim_vy_mean[row_i]

        sim_vol_mean[:] = sim_vy_mean
        for vol, g in df.groupby("doi_vol"):
            if vol in ("s2", "ceur", "other") or len(g) < 2:
                continue
            idx = g.index.to_numpy()
            S = E3[idx] @ E3[idx].T
            sim_vol_mean[idx] = (S.sum(axis=1) - 1.0) / (len(idx) - 1)

        # Static feature matrix
        cols, names = [], []

        def add(name, arr):
            names.append(name)
            cols.append(np.asarray(arr, dtype=np.float32))

        add("pos", df["pos"])
        add("cnt", df["cnt"])
        add("rel_pos", df["rel_pos"])
        add("dist_from_end", df["dist_from_end"])
        add("is_last_3", (df["dist_from_end"] < 3).astype(float))
        add("is_last_5", (df["dist_from_end"] < 5).astype(float))
        add("is_first_5", (df["pos"] < 5).astype(float))
        add("id_norm", df["id"] / 3100.0)
        add("doi_num", np.clip(df["doi_num"], -1, 500))
        add("has_doi_num", (df["doi_num"] >= 0).astype(float))
        add("doi_rel_num", df["doi_rel_num"])
        add("vol_cnt", np.log1p(df["vol_cnt"]))
        add("clu_cnt", np.log1p(df["clu_cnt"]))
        add("year_num", df["year"] - 2020.0)
        add("n_authors", [len(a) for a in df["authors"]])
        add("no_authors", [float(len(a) == 0) for a in df["authors"]])
        add("title_len_char", df["title"].str.len())
        add("title_len_word", df["title"].str.split().str.len())
        add("has_colon", df["title"].str.contains(":", regex=False).astype(float))
        add("has_question", df["title"].str.contains("?", regex=False).astype(float))
        add("n_hyphens", df["title"].str.count("-"))

        for v in VENUES:
            add(f"venue_{v}", (df["venue"] == v).astype(float))
        for dt in DOI_TYPES:
            add(f"doitype_{dt}", (df["doi_type"] == dt).astype(float))
        tl = df["title"].str.lower()
        for kname, pat in TITLE_REGEX:
            add(kname, tl.str.contains(pat, regex=True).astype(float))

        add("sim_left3", sim_left3)
        add("sim_right3", sim_right3)
        add("sim_diff_lr", sim_left3 - sim_right3)
        add("sim_max_adj", sim_max_adj)
        add("sim_vy_mean", sim_vy_mean)
        add("sim_vol_mean", sim_vol_mean)

        for j in range(svd16.shape[1]):
            add(f"svd_{j}", svd16[:, j])

        static_feats = np.column_stack(cols).astype(np.float32)

        # Build sparse affinity matrices for Graph Label Propagation
        auth_to_rows: dict[str, list[int]] = {}
        for i, auths in enumerate(df["authors"]):
            for a in sorted({x.lower() for x in auths}):
                auth_to_rows.setdefault(a, []).append(i)
        ar, ac, av = [], [], []
        for _, plist in auth_to_rows.items():
            if len(plist) < 2 or len(plist) > 60:
                continue
            w = 1.0 / (len(plist) - 1)
            for i in plist:
                for j in plist:
                    if i != j:
                        ar.append(i); ac.append(j); av.append(w)
        W_auth = sparse.csr_matrix((av, (ar, ac)), shape=(n, n), dtype=np.float32)
        W_auth.sum_duplicates()

        S7 = E7 @ E7.T
        np.fill_diagonal(S7, -1.0)
        kr, kc, kv = [], [], []
        idx_k = np.argpartition(-S7, 10, axis=1)[:, :10]
        for i in range(n):
            for j in idx_k[i]:
                sim = float(S7[i, j])
                if sim > 0.25:
                    kr.append(i); kc.append(int(j)); kv.append(sim)
        W_knn = sparse.csr_matrix((kv, (kr, kc)), shape=(n, n), dtype=np.float32)
        W_knn = 0.5 * (W_knn + W_knn.T)

        ir, ic, iv = [], [], []
        for (_, _), g in df.groupby(["venue", "year"]):
            g_ids = g["id"].to_numpy()
            g_idx = g.index.to_numpy()
            for p1 in range(len(g_idx)):
                for p2 in range(p1 + 1, len(g_idx)):
                    d = abs(int(g_ids[p1]) - int(g_ids[p2]))
                    if d > 12:
                        break
                    w = float(np.exp(-d / 3.0))
                    ir.extend([g_idx[p1], g_idx[p2]])
                    ic.extend([g_idx[p2], g_idx[p1]])
                    iv.extend([w, w])
        W_id = sparse.csr_matrix((iv, (ir, ic)), shape=(n, n), dtype=np.float32)

        return cls(
            meta=df,
            id_to_idx=id_to_idx,
            E3=E3,
            E7=E7,
            svd16=svd16,
            static_feats=static_feats,
            static_names=names,
            P_multi=_row_norm(1.0 * W_auth + 0.6 * W_knn + 0.8 * W_id),
            P_auth=_row_norm(W_auth),
        )


def _label_prop(P: sparse.csr_matrix, mask_seed: np.ndarray, y_seed: np.ndarray, prior: float,
                gamma: float = 0.55, steps: int = 5) -> np.ndarray:
    """Damped label propagation on graph P keeping seed nodes anchored to their true values."""
    f0 = np.full(P.shape[0], prior, dtype=np.float32)
    f0[mask_seed] = y_seed[mask_seed]
    f = f0.copy()
    row_has = np.asarray(P.sum(axis=1)).ravel() > 0
    for _ in range(steps):
        f_nb = P @ f
        f_new = np.where(row_has, (1.0 - gamma) * f0 + gamma * f_nb, f0)
        f_new[mask_seed] = y_seed[mask_seed]
        f = f_new
    return f


class _RefBank:
    """Target-derived feature builder from a disjoint reference training set `ref_df`."""

    def __init__(self, static_idx: StaticMetaIndex, ref_df: pd.DataFrame, res_b: np.ndarray, res_g: np.ndarray):
        self.s = static_idx
        self.ref_g_idx = np.array([static_idx.id_to_idx[int(i)] for i in ref_df["id"]], dtype=int)
        self.ref_ids = ref_df["id"].to_numpy(int)
        self.ref_y = ref_df["label"].to_numpy(int)
        self.ref_yb = (self.ref_y > 1).astype(np.float32)
        self.ref_g = ((self.ref_y - 1) / 4.0).astype(np.float32)
        self.ref_y5 = np.eye(5, dtype=np.float32)[self.ref_y - 1]
        self.ref_rb = res_b.astype(np.float32)
        self.ref_rg = res_g.astype(np.float32)

        self.gb = float(self.ref_yb.mean())
        self.gg = float(self.ref_g.mean())
        self.gp5 = self.ref_y5.mean(axis=0)

        meta_ref = static_idx.meta.iloc[self.ref_g_idx]
        self.ref_venue = meta_ref["venue"].to_numpy()
        self.ref_vy = (meta_ref["venue"] + "_" + meta_ref["year"].astype(str)).to_numpy()
        self.ref_vol = meta_ref["doi_vol"].to_numpy()
        self.ref_clu = meta_ref["cluster_id"].to_numpy()
        self.auth_stats = _author_stats(ref_df)

        self.v_stats = {}
        for v in set(self.ref_venue):
            m = self.ref_venue == v
            self.v_stats[v] = (float(self.ref_yb[m].sum()), float(self.ref_g[m].sum()), int(m.sum()))

        self.vy_stats = {}
        self.vy_rows: dict[str, list[int]] = {}
        for k, vy in enumerate(self.ref_vy):
            sb, sg, sn = self.vy_stats.get(vy, (0.0, 0.0, 0))
            self.vy_stats[vy] = (sb + float(self.ref_yb[k]), sg + float(self.ref_g[k]), sn + 1)
            self.vy_rows.setdefault(vy, []).append(k)
        for vy, rows in self.vy_rows.items():
            self.vy_rows[vy] = np.array(rows, dtype=int)

        self.vol_stats = {}
        for k, vol in enumerate(self.ref_vol):
            sb, sg, sp5, srb, srg, sn = self.vol_stats.get(vol, (0.0, 0.0, 0.0, 0.0, 0.0, 0))
            self.vol_stats[vol] = (
                sb + float(self.ref_yb[k]),
                sg + float(self.ref_g[k]),
                sp5 + float(self.ref_y5[k, 4]),
                srb + float(self.ref_rb[k]),
                srg + float(self.ref_rg[k]),
                sn + 1,
            )

        self.clu_stats = {}
        for k, clu in enumerate(self.ref_clu):
            sb, sg, sn = self.clu_stats.get(clu, (0.0, 0.0, 0))
            self.clu_stats[clu] = (sb + float(self.ref_yb[k]), sg + float(self.ref_g[k]), sn + 1)

    def _knn_feats(self, E_fit: np.ndarray, E_tgt: np.ndarray, prefix: str) -> tuple[np.ndarray, list[str]]:
        S = E_tgt @ E_fit.T
        out_cols, out_names = [], []
        for k in (5, 20):
            idx = np.argpartition(-S, k, axis=1)[:, :k]
            sims = np.take_along_axis(S, idx, 1)
            ys = self.ref_y[idx]
            wts = np.maximum(sims, 0.0) + 1e-6
            ws = wts.sum(1)
            out_cols.extend([
                (wts * ((ys - 1) / 4.0)).sum(1) / ws,
                (wts * (ys > 1)).sum(1) / ws,
                sims.mean(1),
            ])
            out_names.extend([f"{prefix}_k{k}_g", f"{prefix}_k{k}_b", f"{prefix}_k{k}_sim"])
        for lab in (1, 5):
            Sl = np.where(self.ref_y[None, :] == lab, S, -np.inf)
            out_cols.append(np.sort(Sl, axis=1)[:, -5:].mean(1))
            out_names.append(f"{prefix}_top5_y{lab}")
        return np.column_stack(out_cols).astype(np.float32), out_names

    def compute(self, q_df: pd.DataFrame, text_pb: np.ndarray, text_eg: np.ndarray,
                lp_mb: np.ndarray, lp_mg: np.ndarray, lp_ab: np.ndarray, lp_ag: np.ndarray) -> pd.DataFrame:
        n = len(q_df)
        g_idx = np.array([self.s.id_to_idx[int(i)] for i in q_df["id"]], dtype=int)
        meta_q = self.s.meta.iloc[g_idx]
        q_ids = q_df["id"].to_numpy(int)
        q_venue = meta_q["venue"].to_numpy()
        q_vy = (meta_q["venue"] + "_" + meta_q["year"].astype(str)).to_numpy()
        q_vol = meta_q["doi_vol"].to_numpy()
        q_clu = meta_q["cluster_id"].to_numpy()

        X_static = self.s.static_feats[g_idx]
        X_auth = author_target_features(self.auth_stats, q_df, loo=False).astype(np.float32)
        auth_names = ["auth_max_g", "auth_mean_g", "auth_max_w", "auth_min_w", "auth_log_n", "auth_known", "auth_empty"]

        knn3, knn3_names = self._knn_feats(self.s.E3[self.ref_g_idx], self.s.E3[g_idx], prefix="knn3")
        knn7, knn7_names = self._knn_feats(self.s.E7[self.ref_g_idx], self.s.E7[g_idx], prefix="knn7")

        bws = (1.2, 3.0, 7.0, 15.0)
        dyn_names = [
            "vy_b", "vy_g", "vol_b", "vol_g", "vol_p5",
            "vol_res_b", "vol_res_g", "clu_b", "clu_g",
            "nb_left_b", "nb_left_g", "nb_right_b", "nb_right_g", "nb_lr_diff_g",
            "d_left", "d_right", "d_min", "nb1_b", "nb1_g",
            "sim_nb_b_3", "sim_nb_g_3", "sim_nb_b_10", "sim_nb_g_10",
            "nb_res_b_2", "nb_res_g_2", "nb_res_b_6", "nb_res_g_6",
        ]
        for bw in bws:
            dyn_names.extend([f"nb_b_{bw}", f"nb_g_{bw}", f"nb_p5_{bw}"])
        dyn = np.zeros((n, len(dyn_names)), dtype=np.float32)

        for i in range(n):
            pid = int(q_ids[i])
            v, vy, vol, clu = q_venue[i], q_vy[i], q_vol[i], q_clu[i]

            vsb, vsg, vsn = self.v_stats.get(v, (self.gb, self.gg, 0))
            vb0 = (vsb + 5.0 * self.gb) / (vsn + 5.0)
            vg0 = (vsg + 5.0 * self.gg) / (vsn + 5.0)

            ysb, ysg, ysn = self.vy_stats.get(vy, (0.0, 0.0, 0))
            vyb = (ysb + 5.0 * vb0) / (ysn + 5.0)
            vyg = (ysg + 5.0 * vg0) / (ysn + 5.0)

            lsb, lsg, lsp5, lsrb, lsrg, lsn = self.vol_stats.get(vol, (0.0, 0.0, 0.0, 0.0, 0.0, 0))
            vol_b = (lsb + 3.0 * vyb) / (lsn + 3.0)
            vol_g = (lsg + 3.0 * vyg) / (lsn + 3.0)
            vol_p5 = (lsp5 + 3.0 * float(self.gp5[4])) / (lsn + 3.0)
            vol_res_b = lsrb / (lsn + 3.0)
            vol_res_g = lsrg / (lsn + 3.0)

            csb, csg, csn = self.clu_stats.get(clu, (0.0, 0.0, 0))
            clu_b = (csb + 3.0 * vyb) / (csn + 3.0)
            clu_g = (csg + 3.0 * vyg) / (csn + 3.0)

            row_vals = [vyb, vyg, vol_b, vol_g, vol_p5, vol_res_b, vol_res_g, clu_b, clu_g]

            t_rows = self.vy_rows.get(vy)
            if t_rows is not None and len(t_rows) > 0:
                t_ids = self.ref_ids[t_rows]
                t_yb = self.ref_yb[t_rows]
                t_g = self.ref_g[t_rows]
                t_p5 = self.ref_y5[t_rows, 4]
                t_rb = self.ref_rb[t_rows]
                t_rg = self.ref_rg[t_rows]
                d = np.abs(t_ids - pid)

                ml = t_ids < pid
                mr = t_ids > pid
                if ml.any():
                    wl = np.exp(-d[ml] / 3.0)
                    nb_lb = (wl @ t_yb[ml] + vyb) / (wl.sum() + 1.0)
                    nb_lg = (wl @ t_g[ml] + vyg) / (wl.sum() + 1.0)
                    d_left = float(d[ml].min())
                else:
                    nb_lb, nb_lg, d_left = vyb, vyg, 50.0
                if mr.any():
                    wr = np.exp(-d[mr] / 3.0)
                    nb_rb = (wr @ t_yb[mr] + vyb) / (wr.sum() + 1.0)
                    nb_rg = (wr @ t_g[mr] + vyg) / (wr.sum() + 1.0)
                    d_right = float(d[mr].min())
                else:
                    nb_rb, nb_rg, d_right = vyb, vyg, 50.0
                j1 = int(np.argmin(d))
                d_min = float(d[j1])
                nb1_b, nb1_g = float(t_yb[j1]), float(t_g[j1])

                sims = np.maximum(self.s.E3[self.ref_g_idx[t_rows]] @ self.s.E3[g_idx[i]], 0.0) ** 2
                s3 = np.exp(-d / 3.0) * sims
                s10 = np.exp(-d / 10.0) * sims
                sim_nb_b_3 = (s3 @ t_yb + 0.5 * vyb) / (s3.sum() + 0.5)
                sim_nb_g_3 = (s3 @ t_g + 0.5 * vyg) / (s3.sum() + 0.5)
                sim_nb_b_10 = (s10 @ t_yb + 0.5 * vyb) / (s10.sum() + 0.5)
                sim_nb_g_10 = (s10 @ t_g + 0.5 * vyg) / (s10.sum() + 0.5)

                w2 = np.exp(-d / 2.0)
                w6 = np.exp(-d / 6.0)
                nb_res_b_2 = (w2 @ t_rb) / (w2.sum() + 1.0)
                nb_res_g_2 = (w2 @ t_rg) / (w2.sum() + 1.0)
                nb_res_b_6 = (w6 @ t_rb) / (w6.sum() + 1.0)
                nb_res_g_6 = (w6 @ t_rg) / (w6.sum() + 1.0)

                row_vals.extend([
                    nb_lb, nb_lg, nb_rb, nb_rg, abs(nb_lg - nb_rg),
                    min(d_left, 50.0), min(d_right, 50.0), min(d_min, 50.0), nb1_b, nb1_g,
                    sim_nb_b_3, sim_nb_g_3, sim_nb_b_10, sim_nb_g_10,
                    nb_res_b_2, nb_res_g_2, nb_res_b_6, nb_res_g_6,
                ])
                for bw in bws:
                    w = np.exp(-d / bw)
                    ws = w.sum() + 1.0
                    row_vals.extend([
                        (w @ t_yb + vyb) / ws,
                        (w @ t_g + vyg) / ws,
                        (w @ t_p5 + float(self.gp5[4])) / ws,
                    ])
            else:
                row_vals.extend([
                    vyb, vyg, vyb, vyg, 0.0, 50.0, 50.0, 50.0, vyb, vyg,
                    vyb, vyg, vyb, vyg, 0.0, 0.0, 0.0, 0.0,
                ])
                for _ in bws:
                    row_vals.extend([vyb, vyg, float(self.gp5[4])])

            dyn[i] = row_vals

        model_signals = np.column_stack([text_pb, text_eg, lp_mb, lp_mg, lp_ab, lp_ag]).astype(np.float32)
        model_names = ["text_pb", "text_eg", "lp_multi_b", "lp_multi_g", "lp_auth_b", "lp_auth_g"]

        all_X = np.hstack([X_static, X_auth, model_signals, knn3, knn7, dyn])
        all_names = self.s.static_names + auth_names + model_names + knn3_names + knn7_names + dyn_names
        return pd.DataFrame(all_X, columns=all_names, index=q_df.index)


class Q10FeatureExtractor:
    """Strictly in-fold feature extractor using 5-fold inner OOF for training rows."""

    def __init__(self, static_idx: StaticMetaIndex):
        self.s = static_idx

    def _text_X(self, global_idx: np.ndarray, fit: bool = False) -> np.ndarray:
        df_sub = self.s.meta.iloc[global_idx]
        cats = df_sub[["venue", "year"]].astype(str)
        if fit:
            self.ohe_ = OneHotEncoder(handle_unknown="ignore").fit(cats)
        cat_arr = self.ohe_.transform(cats).toarray().astype(np.float32)
        return np.hstack([self.s.E7[global_idx], cat_arr])

    def fit(self, train_df: pd.DataFrame) -> "Q10FeatureExtractor":
        g_idx = np.array([self.s.id_to_idx[int(i)] for i in train_df["id"]], dtype=int)
        tr_y = train_df["label"].to_numpy(int)
        tr_yb = (tr_y > 1).astype(np.float32)
        tr_g = ((tr_y - 1) / 4.0).astype(np.float32)

        X_txt = self._text_X(g_idx, fit=True)
        groups = train_df["title"].map(title_key).to_numpy()
        skf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
        splits = list(skf.split(np.zeros(len(train_df)), tr_y, groups))

        inner_pb = np.zeros(len(train_df), dtype=np.float32)
        inner_eg = np.zeros(len(train_df), dtype=np.float32)
        n_all = len(self.s.meta)
        lp_mb = np.zeros(len(train_df), dtype=np.float32)
        lp_mg = np.zeros(len(train_df), dtype=np.float32)
        lp_ab = np.zeros(len(train_df), dtype=np.float32)
        lp_ag = np.zeros(len(train_df), dtype=np.float32)

        y_full_b = np.zeros(n_all, dtype=np.float32)
        y_full_g = np.zeros(n_all, dtype=np.float32)
        y_full_b[g_idx] = tr_yb
        y_full_g[g_idx] = tr_g

        for ia, iv in splits:
            lr = LogisticRegression(C=1.0, max_iter=2000, random_state=42).fit(X_txt[ia], tr_yb[ia] > 0.5)
            rd = Ridge(alpha=30.0).fit(X_txt[ia], tr_g[ia])
            inner_pb[iv] = lr.predict_proba(X_txt[iv])[:, 1]
            inner_eg[iv] = rd.predict(X_txt[iv])

            seed_mask = np.zeros(n_all, dtype=bool)
            seed_mask[g_idx[ia]] = True
            prior_b, prior_g = float(tr_yb[ia].mean()), float(tr_g[ia].mean())
            lp_mb[iv] = _label_prop(self.s.P_multi, seed_mask, y_full_b, prior_b)[g_idx[iv]]
            lp_mg[iv] = _label_prop(self.s.P_multi, seed_mask, y_full_g, prior_g)[g_idx[iv]]
            lp_ab[iv] = _label_prop(self.s.P_auth, seed_mask, y_full_b, prior_b)[g_idx[iv]]
            lp_ag[iv] = _label_prop(self.s.P_auth, seed_mask, y_full_g, prior_g)[g_idx[iv]]

        res_b = tr_yb - inner_pb
        res_g = tr_g - inner_eg

        # Build strict 5-fold inner OOF feature table for train_df (zero LOO inversion!)
        oof_parts = []
        for ia, iv in splits:
            bank_in = _RefBank(self.s, train_df.iloc[ia], res_b[ia], res_g[ia])
            part = bank_in.compute(
                train_df.iloc[iv],
                inner_pb[iv],
                inner_eg[iv],
                lp_mb[iv],
                lp_mg[iv],
                lp_ab[iv],
                lp_ag[iv],
            )
            oof_parts.append(part)
        self.X_tr_oof_ = pd.concat(oof_parts).loc[train_df.index]

        # Full-fold models and ref bank for val / test
        self.full_lr_ = LogisticRegression(C=1.0, max_iter=2000, random_state=42).fit(X_txt, tr_yb > 0.5)
        self.full_rd_ = Ridge(alpha=30.0).fit(X_txt, tr_g)
        full_seed_mask = np.zeros(n_all, dtype=bool)
        full_seed_mask[g_idx] = True
        pb0, pg0 = float(tr_yb.mean()), float(tr_g.mean())
        self.full_lp_mb_ = _label_prop(self.s.P_multi, full_seed_mask, y_full_b, pb0)
        self.full_lp_mg_ = _label_prop(self.s.P_multi, full_seed_mask, y_full_g, pg0)
        self.full_lp_ab_ = _label_prop(self.s.P_auth, full_seed_mask, y_full_b, pb0)
        self.full_lp_ag_ = _label_prop(self.s.P_auth, full_seed_mask, y_full_g, pg0)
        self.full_bank_ = _RefBank(self.s, train_df, res_b, res_g)
        return self

    def transform(self, df: pd.DataFrame, loo: bool = False) -> pd.DataFrame:
        if loo:
            return self.X_tr_oof_
        g_idx = np.array([self.s.id_to_idx[int(i)] for i in df["id"]], dtype=int)
        X_txt = self._text_X(g_idx, fit=False)
        text_pb = self.full_lr_.predict_proba(X_txt)[:, 1].astype(np.float32)
        text_eg = self.full_rd_.predict(X_txt).astype(np.float32)
        return self.full_bank_.compute(
            df,
            text_pb,
            text_eg,
            self.full_lp_mb_[g_idx],
            self.full_lp_mg_[g_idx],
            self.full_lp_ab_[g_idx],
            self.full_lp_ag_[g_idx],
        )
