"""Step 2 (EXP-015): Full Zero-Leakage 15-Fold Audit, C&S Graph, and Decoupled `eg` 5-Label Ranking.

    .venv-gpu\\Scripts\\python.exe -m research.exp015_audit_local

Evaluates:
  - Axis A: Clean non-negative `pb` ensembles (`EXP-015` + `EXP-011` + `exp015_multihop_{oa,full}` + C&S residual prop)
  - Axis B: Decoupled `eg` ranking (`B1` ordinal/BGE weights, `B2` `exp010_tab{icl,pfn}_meta`, `B3` nested CPU `exp015_eg_meta`, `B4` combined)
  - Axis C: Test set diff & sanity check (`exp013_v1`, `exp011_v2`, `s2_url` / Invited Talk guard)
"""
from __future__ import annotations

import json
import time
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from research.ens_compare import exp004
from research.exp005_ensemble import _prob
from research.exp008_llm_emb_cv import INTERIM, _eval_split_auc, subsample_298_win_rate
from research.exp010_audit_local import eval_top_policies, fast_t55_eval
from research.exp012a_s2_tabular_cv import _venue_reweighted_t55
from research.exp015_multihop_graph import build_affinity_graphs
from research.finetune_cv import OUT, logit
from scripts.blend_exp006_local import discover_ctx_models
from scripts.blend_exp007_local import (
    discover_kaggle_abs_models,
    load_local_exp007_models,
    strict_nested_q10_residual,
    to_priority_notie,
)
from scripts.build_exp011_submission import _align_test_dict, _eval_smooth_t
from src.data import ROOT, load_all
from src.features_openalex import OpenAlexIndex
from src.metric import score_arrays
from src.models import CompactQ10Residual
from src.validation import SEEDS

warnings.filterwarnings("ignore", category=UserWarning)
TRAP_IDS = {884, 1208, 1581}


def _eval_nokr24_t55(
    pb: np.ndarray, eg: np.ndarray, sa: np.ndarray, fa: np.ndarray, ia: np.ndarray, ya: np.ndarray, keep_mask: np.ndarray
) -> float:
    sc = []
    for s in SEEDS:
        ms = (sa == s) & keep_mask
        for f in range(5):
            mv = ms & (fa == f)
            prio = to_priority_notie(eg[mv], pb[mv] >= 0.55)
            sc.append(score_arrays(ia[mv], prio, ya[mv])[0])
    return float(np.mean(sc))


def _eval_qr_t55(pb: np.ndarray, eg: np.ndarray, sa: np.ndarray, fa: np.ndarray, ia: np.ndarray, ya: np.ndarray) -> tuple[float, float, float, np.ndarray]:
    hs, qs, rs = [], [], []
    for s in SEEDS:
        ms = sa == s
        for f in range(5):
            mv = ms & (fa == f)
            prio = to_priority_notie(eg[mv], pb[mv] >= 0.55)
            h, q, r = score_arrays(ia[mv], prio, ya[mv])
            hs.append(h)
            qs.append(q)
            rs.append(r)
    return float(np.mean(hs)), float(np.mean(qs)), float(np.mean(rs)), np.asarray(hs, dtype=np.float64)


def _cs_residual_prop(
    W: np.ndarray,
    oa_idx: OpenAlexIndex,
    pb_base: np.ndarray,
    eg_base: np.ndarray,
    sa: np.ndarray,
    fa: np.ndarray,
    ia: np.ndarray,
    ya: np.ndarray,
    tr_df: pd.DataFrame,
    te_df: pd.DataFrame,
    pbt_base: np.ndarray,
    egt_base: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Strictly fold-isolated 1-hop & 2-hop Correct & Smooth residual propagation."""
    n_nodes = W.shape[0]
    yb = (ya > 1).astype(np.float64)
    yg = (ya - 1.0) / 4.0

    r_pb_1 = np.zeros(len(ya), dtype=np.float64)
    r_eg_1 = np.zeros(len(ya), dtype=np.float64)

    for s in SEEDS:
        ms = sa == s
        # Average 3-fold-like residuals strictly inside mt=(sa==s)&(fa!=f) -> mv
        for f in range(5):
            mt = ms & (fa != f)
            mv = ms & (fa == f)
            mt_pos = oa_idx.idx_of(ia[mt])
            mv_pos = oa_idx.idx_of(ia[mv])

            R0 = np.zeros((n_nodes, 2), dtype=np.float32)
            M0 = np.zeros((n_nodes, 1), dtype=np.float32)
            R0[mt_pos, 0] = (yb[mt] - pb_base[mt]).astype(np.float32)
            R0[mt_pos, 1] = (yg[mt] - eg_base[mt]).astype(np.float32)
            M0[mt_pos, 0] = 1.0

            R1 = W @ R0
            M1 = W @ M0
            R2 = W @ R1
            M2 = W @ M1
            h1 = R1[mv_pos] / (M1[mv_pos] + 0.5)
            h2 = R2[mv_pos] / (M2[mv_pos] + 0.5)
            r_pb_1[mv] = 0.70 * h1[:, 0] + 0.30 * h2[:, 0]
            r_eg_1[mv] = 0.70 * h1[:, 1] + 0.30 * h2[:, 1]

    # Full-train propagation -> Test using 3-seed averaged OOF base on unique scored train IDs
    df_tmp = pd.DataFrame({"id": ia, "yb": yb, "yg": yg, "pb": pb_base, "eg": eg_base}).groupby("id", as_index=False).mean()
    tr_pos = oa_idx.idx_of(df_tmp["id"].to_numpy(int))
    te_pos = oa_idx.idx_of(te_df["id"].to_numpy(int))
    R0_f = np.zeros((n_nodes, 2), dtype=np.float32)
    M0_f = np.zeros((n_nodes, 1), dtype=np.float32)
    R0_f[tr_pos, 0] = (df_tmp["yb"] - df_tmp["pb"]).to_numpy(np.float32)
    R0_f[tr_pos, 1] = (df_tmp["yg"] - df_tmp["eg"]).to_numpy(np.float32)
    M0_f[tr_pos, 0] = 1.0
    R1_f = W @ R0_f
    M1_f = W @ M0_f
    R2_f = W @ R1_f
    M2_f = W @ M1_f
    h1_t = R1_f[te_pos] / (M1_f[te_pos] + 0.5)
    h2_t = R2_f[te_pos] / (M2_f[te_pos] + 0.5)
    rt_pb = 0.70 * h1_t[:, 0] + 0.30 * h2_t[:, 0]
    rt_eg = 0.70 * h1_t[:, 1] + 0.30 * h2_t[:, 1]
    return r_pb_1, r_eg_1, rt_pb, rt_eg


def _build_eg_meta_ranker(
    idx: pd.MultiIndex,
    sa: np.ndarray,
    fa: np.ndarray,
    ia: np.ndarray,
    ya: np.ndarray,
    va: np.ndarray,
    ha_oof: np.ndarray,
    te_df: pd.DataFrame,
    ha_te: np.ndarray,
    q_models_oof: list[pd.DataFrame],
    q_models_te: list[dict],
    s_models_oof: list[pd.DataFrame],
    s_models_te: list[dict],
    z_q10: np.ndarray,
    g_q10: np.ndarray,
    z_q10_te: np.ndarray,
    g_q10_te: np.ndarray,
    tape_df: pd.DataFrame,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Strictly nested outer-(seed, fold) CPU 5-label `eg` meta-ranker."""
    tape_cols = [c for c in tape_df.columns if c.endswith("_logit")]
    venues = ("cav", "kr", "lics", "lpnmr")

    def _assemble_X(q_list, s_list, zq, gq, venues_arr, ha_arr, ids_arr, is_te=False):
        cols = []
        for qm in q_list:
            if is_te:
                cols.append(np.column_stack([qm[c] for c in ("q2", "q3", "q4", "q5", "eg")]).astype(np.float32))
            else:
                cols.append(qm[["q2", "q3", "q4", "q5", "eg"]].to_numpy(np.float32))
        for sm in s_list:
            if is_te:
                cols.append(np.column_stack([sm["pb"], sm["eg"]]).astype(np.float32))
            else:
                cols.append(sm[["pb", "eg"]].to_numpy(np.float32))
        cols.append(np.column_stack([zq, gq]).astype(np.float32))
        cols.append(np.column_stack([(venues_arr == v).astype(np.float32) for v in venues] + [ha_arr.astype(np.float32)]))
        cols.append(tape_df.loc[ids_arr, tape_cols].to_numpy(np.float32))
        return np.nan_to_num(np.hstack(cols), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    X_oof = _assemble_X(q_models_oof, s_models_oof, z_q10, g_q10, va, ha_oof, ia, is_te=False)
    te_ids = te_df["id"].to_numpy(int)
    X_te = _assemble_X(q_models_te, s_models_te, z_q10_te, g_q10_te, te_df["venue"].astype(str).to_numpy(), ha_te, te_ids, is_te=True)

    yg = (ya - 1.0) / 4.0
    sw_pos = np.where(ya > 1, 2.0, 1.0).astype(np.float64)
    oof_preds = {k: np.zeros(len(ya), dtype=np.float64) for k in ("ridge_all", "ridge_pos", "lgb_l2", "lgb_rank", "combo")}

    lgb_l2_params = dict(
        max_depth=3, num_leaves=7, min_child_samples=40, learning_rate=0.03,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_alpha=2.0, reg_lambda=25.0,
        n_estimators=150, n_jobs=4, verbose=-1,
    )
    lgb_rk_params = dict(
        objective="lambdarank", max_depth=3, num_leaves=7, min_child_samples=40, learning_rate=0.03,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_alpha=2.0, reg_lambda=25.0,
        n_estimators=120, n_jobs=4, verbose=-1,
    )

    def _fit_fold_models(Xtr, y_int, sw, grps, Xva, seed_v):
        yg_tr = (y_int - 1.0) / 4.0
        mu = Xtr.mean(axis=0)
        sd = Xtr.std(axis=0) + 1e-6
        Xtr_s = (Xtr - mu) / sd
        Xva_s = (Xva - mu) / sd

        r_all = Ridge(alpha=300.0).fit(Xtr_s, yg_tr).predict(Xva_s)
        r_pos = Ridge(alpha=300.0).fit(Xtr_s, yg_tr, sample_weight=sw).predict(Xva_s)
        l2_m = lgb.LGBMRegressor(**lgb_l2_params, random_state=seed_v).fit(Xtr, yg_tr)
        p_l2 = l2_m.predict(Xva)

        rk_m = lgb.LGBMRanker(**lgb_rk_params, random_state=seed_v + 50).fit(Xtr, (y_int - 1).astype(int), group=grps)
        p_rk_raw = rk_m.predict(Xva)
        p_rk_tr = rk_m.predict(Xtr)
        p_rk = 0.35 + 0.20 * (p_rk_raw - p_rk_tr.mean()) / max(float(p_rk_tr.std()), 1e-6)
        combo = 0.30 * r_all + 0.30 * r_pos + 0.25 * p_l2 + 0.15 * p_rk
        return r_all, r_pos, p_l2, p_rk, combo

    for s in SEEDS:
        ms = sa == s
        for f in range(5):
            mt = ms & (fa != f)
            mv = ms & (fa == f)
            # Group sizes for 4 training folds inside seed s
            grps = [int((mt & (fa == fk)).sum()) for fk in range(5) if fk != f]
            ra, rp, l2, rk, cb = _fit_fold_models(X_oof[mt], ya[mt], sw_pos[mt], grps, X_oof[mv], seed_v=s * 10 + f)
            oof_preds["ridge_all"][mv] = ra
            oof_preds["ridge_pos"][mv] = rp
            oof_preds["lgb_l2"][mv] = l2
            oof_preds["lgb_rank"][mv] = rk
            oof_preds["combo"][mv] = cb

    # Full-train fit: average OOF features per unique train paper ID (2,038 rows), group by seed=0 fold
    df_u = pd.DataFrame(X_oof)
    df_u["id"] = ia
    df_u["y"] = ya
    df_u_mean = df_u.groupby("id", as_index=False).mean()
    u_ids = df_u_mean["id"].to_numpy(int)
    X_u = df_u_mean.drop(columns=["id", "y"]).to_numpy(np.float32)
    y_u = np.round(df_u_mean["y"].to_numpy(float)).astype(int)
    sw_u = np.where(y_u > 1, 2.0, 1.0).astype(np.float64)
    # Build deterministic 5-fold group sizes matching seed 0 fold assignment on unique train IDs
    s0_mask = sa == 0
    id_to_f0 = dict(zip(ia[s0_mask].tolist(), fa[s0_mask].tolist()))
    f0_u = np.array([id_to_f0[pid] for pid in u_ids], dtype=int)
    ord_u = np.argsort(f0_u, kind="mergesort")
    grps_u = [int((f0_u == fk).sum()) for fk in range(5)]

    te_preds_acc = {k: [] for k in oof_preds}
    for s in SEEDS:
        ra, rp, l2, rk, cb = _fit_fold_models(X_u[ord_u], y_u[ord_u], sw_u[ord_u], grps_u, X_te, seed_v=100 + s)
        for k, arr in zip(("ridge_all", "ridge_pos", "lgb_l2", "lgb_rank", "combo"), (ra, rp, l2, rk, cb)):
            te_preds_acc[k].append(arr)
    te_preds = {k: np.mean(v, axis=0) for k, v in te_preds_acc.items()}
    return oof_preds, te_preds


def main() -> int:
    t0 = time.time()
    tr, te = load_all(check=True)
    te_ids = te["id"].to_numpy(np.int64)
    te_lu = te.set_index("id")
    all_meta = pd.concat(
        [tr[["id", "venue", "year", "title", "authors", "doi"]], te[["id", "venue", "year", "title", "authors", "doi"]]],
        ignore_index=True,
    )
    txt08 = pd.read_csv(INTERIM / "exp008_texts.csv")
    ha_map = dict(zip(txt08["id"].to_numpy(int), txt08["has_abs"].to_numpy(int)))
    tr_yr_map = dict(zip(tr["id"].to_numpy(int), tr["year"].to_numpy(int)))
    tr_ven_map = dict(zip(tr["id"].to_numpy(int), tr["venue"].astype(str).to_numpy()))

    _, E4 = exp004()
    idx = E4.index
    idf = idx.to_frame(index=False)
    sa, fa, ia, ya = idf["seed"].to_numpy(int), idf["fold"].to_numpy(int), idf["id"].to_numpy(int), E4["label"].to_numpy(int)
    va = E4["venue"].astype(str).to_numpy()
    yb = (ya > 1).astype(int)
    ha_oof = np.array([ha_map[int(i)] for i in ia], dtype=int)
    ha_te = np.array([ha_map[int(i)] for i in te_ids], dtype=int)
    nokr24_mask = np.array([not (tr_ven_map[int(i)] == "kr" and tr_yr_map[int(i)] >= 2024) for i in ia], dtype=bool)

    def lz(v): return logit(np.clip(np.asarray(v, dtype=np.float64), 1e-6, 1.0 - 1e-6))
    def ld_csv(s):
        return (
            pd.read_csv(OUT / f"{s}_oof.csv").set_index(["seed", "fold", "id"]).loc[idx],
            _align_test_dict(dict(np.load(OUT / f"test_pred_{s}.npz")), te_ids, s),
        )
    def ld_pkl(s):
        return (
            pd.read_pickle(OUT / f"{s}_oof.pkl").loc[idx],
            _align_test_dict(dict(np.load(OUT / f"test_pred_{s}.npz")), te_ids, s),
        )

    e4_te = _align_test_dict(dict(np.load(ROOT / "outputs" / "exp004_ft_ens_v1" / "test_predictions.npz")), te_ids, "E4")
    ctx = {k: (d, _align_test_dict(t, te_ids, k)) for k, (d, t) in discover_ctx_models(idx, E4, require_test=True, min_oof_auc=0.78).items()}
    sp_df, sp_te = discover_kaggle_abs_models(idx, require_test=True, min_auc=0.75)["exp007_abs_specter2"]
    sp_te = _align_test_dict(sp_te, te_ids, "sp2")
    kn_df, kn_te = load_local_exp007_models(idx, require_test=True)["exp007_oa_ref_knn"]
    kn_te = _align_test_dict(kn_te, te_ids, "knn")

    mho_df, mho_te = ld_pkl("exp015_multihop_oa")
    mhf_df, mhf_te = ld_pkl("exp015_multihop_full")
    eq12_df, eq12_te = ld_pkl("exp012b_embed_q10_s2_iw")
    eq13_df, eq13_te = ld_pkl("exp013_embed_q10_s2_v2_iw")
    sl_df, sl_te = ld_pkl("exp012a_s2_text_lin")
    zq, gq = strict_nested_q10_residual(tr, all_meta, idf, ya)
    gqt, zqt = CompactQ10Residual(all_meta).fit(tr).predict(te)

    j11_sp, j11_spt = ld_csv("joint_pl_specter2")
    j11_bg, j11_bgt = ld_csv("joint_pl_bge_large")
    j11_e5, j11_e5t = ld_csv("joint_e5_large")
    x15_e5, x15_e5t = ld_csv("xf_pl_e5_large")
    x15_sp, x15_spt = ld_csv("xf_pl_specter2")
    x15_bg, x15_bgt = ld_csv("xf_pl_bge_large")
    x15_sc, x15_sct = ld_csv("xf_pl_scibert")

    tab_icl_df, tab_icl_te = ld_csv("exp010_tabicl_meta")
    tab_pfn_df, tab_pfn_te = ld_csv("exp010_tabpfn_meta")
    tape_df = pd.read_csv(OUT / "exp012_tape_concepts.csv").set_index("id")

    z_e4, g_e4, zt_e4, gt_e4 = lz(E4["pb"]), E4["eg"].to_numpy(float), lz(e4_te["pb"]), np.asarray(e4_te["eg"], float)
    z_ctx = np.mean([lz(d["pb"]) for d, _ in ctx.values()], 0)
    g_ctx = np.mean([d["eg"].to_numpy(float) for d, _ in ctx.values()], 0)
    zt_ctx = np.mean([lz(t["pb"]) for _, t in ctx.values()], 0)
    gt_ctx = np.mean([np.asarray(t["eg"], float) for _, t in ctx.values()], 0)

    # Helper to construct clean linear blend
    m_map = {
        "sp2": (sp_df, sp_te),
        "knn": (kn_df, kn_te),
        "mho": (mho_df, mho_te),
        "mhf": (mhf_df, mhf_te),
        "eq12": (eq12_df, eq12_te),
        "eq13": (eq13_df, eq13_te),
        "sl": (sl_df, sl_te),
        "j11_sp": (j11_sp, j11_spt),
        "j11_bg": (j11_bg, j11_bgt),
        "j11_e5": (j11_e5, j11_e5t),
        "x15_e5": (x15_e5, x15_e5t),
        "x15_sp": (x15_sp, x15_spt),
        "x15_bg": (x15_bg, x15_bgt),
        "x15_sc": (x15_sc, x15_sct),
    }

    def eval_pair(w_z: dict[str, float], w_g: dict[str, float], w_e4=0.25, w_ctx=0.32, w_sl=0.03, w_zq=0.20, w_gq=0.23):
        z = w_e4 * z_e4 + w_ctx * z_ctx + w_zq * zq
        zt = w_e4 * zt_e4 + w_ctx * zt_ctx + w_zq * zqt
        for k, w in w_z.items():
            if w == 0.0:
                continue
            z = z + w * lz(m_map[k][0]["pb"])
            zt = zt + w * lz(m_map[k][1]["pb"])
        z = (1.0 - w_sl) * z + w_sl * lz(sl_df["pb"])
        zt = (1.0 - w_sl) * zt + w_sl * lz(sl_te["pb"])

        g = w_e4 * g_e4 + w_ctx * g_ctx + w_gq * gq
        gt = w_e4 * gt_e4 + w_ctx * gt_ctx + w_gq * gqt
        for k, w in w_g.items():
            if w == 0.0:
                continue
            g = g + w * m_map[k][0]["eg"].to_numpy(float)
            gt = gt + w * np.asarray(m_map[k][1]["eg"], float)
        g = (1.0 - w_sl) * g + w_sl * sl_df["eg"].to_numpy(float)
        gt = (1.0 - w_sl) * gt + w_sl * np.asarray(sl_te["eg"], float)
        return _prob(z), g, _prob(zt), gt

    # Baselines
    b11_w = {"sp2": 0.05, "j11_sp": 0.072, "j11_bg": 0.072, "j11_e5": 0.036, "eq12": 0.15, "knn": 0.05}
    b13_w = {"sp2": 0.05, "j11_sp": 0.072, "j11_bg": 0.072, "j11_e5": 0.036, "eq13": 0.15, "knn": 0.05}
    pb11, g11, pbt11, gt11 = eval_pair(b11_w, b11_w)
    pb13, g13, pbt13, gt13 = eval_pair(b13_w, b13_w)
    df11 = E4.copy(); df11["pb"] = pb11; df11["eg"] = g11
    df13 = E4.copy(); df13["pb"] = pb13; df13["eg"] = g13
    _, _, _, arr11 = _eval_qr_t55(pb11, g11, sa, fa, ia, ya)
    _, _, _, arr13 = _eval_qr_t55(pb13, g13, sa, fa, ia, ya)

    # =========================================================================
    # AXIS A: Clean Non-Negative `pb` Ensembles + Multi-Hop Graph + C&S Prop
    # =========================================================================
    axis_a_specs = [
        ("exp011_v2 (LB 0.67796)", b11_w, 0.25, 0.32, 0.03),
        ("exp013_v1 (LB 0.67799)", b13_w, 0.25, 0.32, 0.03),
        ("A1_swap_e5_sp2_eq13", {"sp2": 0.05, "x15_sp": 0.072, "j11_bg": 0.072, "x15_e5": 0.036, "eq13": 0.15, "knn": 0.05}, 0.25, 0.32, 0.03),
        ("A2_swap_e5_sp2_eq1213", {"sp2": 0.05, "x15_sp": 0.072, "j11_bg": 0.072, "x15_e5": 0.036, "eq12": 0.075, "eq13": 0.075, "knn": 0.05}, 0.25, 0.32, 0.03),
        ("A3_swap_e5_sp2_mho", {"sp2": 0.05, "x15_sp": 0.072, "j11_bg": 0.072, "x15_e5": 0.036, "eq13": 0.15, "knn": 0.025, "mho": 0.025}, 0.25, 0.32, 0.03),
        ("A4_swap_e5_sp2_mhf", {"sp2": 0.05, "x15_sp": 0.072, "j11_bg": 0.072, "x15_e5": 0.036, "eq13": 0.15, "knn": 0.02, "mhf": 0.03}, 0.25, 0.32, 0.03),
        ("A5_xf4_jbg_eq1213_mho", {"sp2": 0.04, "x15_sp": 0.05, "x15_e5": 0.05, "x15_bg": 0.02, "j11_bg": 0.04, "x15_sc": 0.02, "eq12": 0.075, "eq13": 0.075, "knn": 0.025, "mho": 0.025}, 0.24, 0.32, 0.03),
        ("A6_xf_j11_J20_mho_eq1213", {"sp2": 0.04, "x15_sp": 0.045, "j11_sp": 0.025, "x15_e5": 0.05, "j11_bg": 0.045, "x15_bg": 0.02, "x15_sc": 0.015, "eq12": 0.075, "eq13": 0.075, "knn": 0.02, "mho": 0.03}, 0.24, 0.32, 0.03),
        ("A7_xf_e5_sp2_sc_jbg_eq13", {"sp2": 0.05, "x15_sp": 0.055, "j11_bg": 0.065, "x15_e5": 0.045, "x15_sc": 0.015, "eq13": 0.15, "knn": 0.025, "mho": 0.025}, 0.25, 0.32, 0.03),
        ("A8_keepctx_e5_sp2_eq1213_sl2", {"sp2": 0.05, "x15_sp": 0.065, "j11_bg": 0.065, "x15_e5": 0.05, "eq12": 0.075, "eq13": 0.075, "knn": 0.025, "mho": 0.025}, 0.25, 0.32, 0.02),
    ]

    oa_idx = OpenAlexIndex.build(all_meta)
    W_comb, W_full = build_affinity_graphs(oa_idx)

    axis_a_res = {}
    print("\n=== AXIS A: CLEAN PB + MULTI-HOP GRAPH (15-FOLD) ===")
    for nm, wm, we4, wctx, wsl in axis_a_specs:
        pbo, ego, pbt, egt = eval_pair(wm, wm, w_e4=we4, w_ctx=wctx, w_sl=wsl)
        axis_a_res[nm] = (pbo, ego, pbt, egt)
        h, q, r, arr = _eval_qr_t55(pbo, ego, sa, fa, ia, ya)
        sm = _eval_smooth_t(pbo, ego, sa, fa, ia, ya)
        dfc = E4.copy(); dfc["pb"] = pbo; dfc["eg"] = ego
        tw = _venue_reweighted_t55(dfc)
        nkr = _eval_nokr24_t55(pbo, ego, sa, fa, ia, ya, nokr24_mask)
        auc = float(roc_auc_score(yb, pbo))
        d13 = float((arr - arr13).mean())
        print(f"  {nm:30s} | T55={h:.5f} (Q={q:.5f} R={r:.5f}) SmT={sm:.5f} TestW={tw:.5f} NoKR24={nkr:.5f} | d13={d13:+.5f} ({int((arr>arr13).sum()):2d}/15) | AUC={auc:.4f}")

    # Test C&S Residual Graph Propagation on top Axis A winner (strictly masked)
    best_a_nm = max(
        [k for k in axis_a_res if not k.startswith("exp01")],
        key=lambda k: _eval_qr_t55(*axis_a_res[k][:2], sa, fa, ia, ya)[0] * 0.5 + _eval_smooth_t(*axis_a_res[k][:2], sa, fa, ia, ya) * 0.5,
    )
    ba_pb, ba_eg, ba_pbt, ba_egt = axis_a_res[best_a_nm]
    ba_z, ba_zt = lz(ba_pb), lz(ba_pbt)
    print(f"\n=== AXIS A2: CORRECT & SMOOTH (C&S) RESIDUAL GRAPH PROP ON {best_a_nm} ===")
    for gname, Wm in [("W_comb_OA", W_comb), ("W_full_OA_Proc", W_full)]:
        rp, rg, rpt, rgt = _cs_residual_prop(Wm, oa_idx, ba_pb, ba_eg, sa, fa, ia, ya, tr, te, ba_pbt, ba_egt)
        for lam in (0.03, 0.06, 0.10):
            pbo = _prob(ba_z + lam * rp)
            ego = ba_eg + lam * rg
            h, q, r, arr = _eval_qr_t55(pbo, ego, sa, fa, ia, ya)
            sm = _eval_smooth_t(pbo, ego, sa, fa, ia, ya)
            dfc = E4.copy(); dfc["pb"] = pbo; dfc["eg"] = ego
            tw = _venue_reweighted_t55(dfc)
            print(f"  {gname:16s} lam={lam:.2f} | T55={h:.5f} SmT={sm:.5f} TestW={tw:.5f} | d13={float((arr-arr13).mean()):+.5f} ({int((arr>arr13).sum()):2d}/15) | AUC={roc_auc_score(yb,pbo):.4f}")

    # =========================================================================
    # AXIS B: DECOUPLED `eg` (ORDERING / Q) OPTIMIZATION
    # =========================================================================
    print("\n=== AXIS B: BUILDING STRICTLY NESTED CPU `exp015_eg_meta` RANKER ===")
    ctx_avg_oof = E4[["pb", "eg"]].copy()
    for col in ("q2", "q3", "q4", "q5", "eg"):
        ctx_avg_oof[col] = np.mean([d[col].to_numpy(float) for d, _ in ctx.values()], axis=0)
    ctx_avg_te = {col: np.mean([np.asarray(t[col], float) for _, t in ctx.values()], axis=0) for col in ("q2", "q3", "q4", "q5", "eg")}

    q_list_oof = [x15_e5, x15_sp, x15_bg, x15_sc, j11_sp, j11_bg, ctx_avg_oof, sp_df, mho_df]
    q_list_te = [x15_e5t, x15_spt, x15_bgt, x15_sct, j11_spt, j11_bgt, ctx_avg_te, sp_te, mho_te]
    s_list_oof = [E4, eq13_df, sl_df]
    s_list_te = [e4_te, eq13_te, sl_te]

    meta_oof, meta_te = _build_eg_meta_ranker(
        idx, sa, fa, ia, ya, va, ha_oof, te, ha_te,
        q_list_oof, q_list_te, s_list_oof, s_list_te,
        zq, gq, zqt, gqt, tape_df,
    )
    # Save exp015_eg_meta OOF & Test for reproducibility
    eg_meta_oof_df = pd.DataFrame({
        "seed": sa, "fold": fa, "id": ia, "label": ya, "venue": va,
        "pb": ba_pb, "eg": meta_oof["combo"],
        **{f"eg_{k}": v for k, v in meta_oof.items()},
    }).set_index(["seed", "fold", "id"]).sort_index()
    eg_meta_oof_df.to_pickle(OUT / "exp015_eg_meta_oof.pkl")
    np.savez(
        OUT / "test_pred_exp015_eg_meta.npz",
        id=te_ids, pb=ba_pbt.astype(np.float64), eg=meta_te["combo"].astype(np.float64),
        **{f"eg_{k}": v.astype(np.float64) for k, v in meta_te.items()},
    )

    # Check Spearman of each eg source on y>1
    pos_m = ya > 1
    print("  Standalone Spearman(eg, y | y>1):")
    for k, arr_m in [("base_eg", ba_eg), ("exp010_tabicl_meta", tab_icl_df["eg"].to_numpy(float)), ("exp010_tabpfn_meta", tab_pfn_df["eg"].to_numpy(float))] + [(f"meta_{k}", v) for k, v in meta_oof.items()]:
        print(f"    {k:22s}: Sp(y>1)={spearmanr(arr_m[pos_m], ya[pos_m]).statistic:.4f}")

    # B1: Top-heavy ordinal q-heads + BGE-heavy eg
    q_srcs_oof = [x15_e5, x15_sp, x15_bg, j11_bg, j11_sp, ctx_avg_oof]
    q_srcs_te = [x15_e5t, x15_spt, x15_bgt, j11_bgt, j11_spt, ctx_avg_te]
    w_top = np.array([0.5, 1.0, 1.5, 2.0]) / 5.0
    g_b1_top = np.mean([m[["q2", "q3", "q4", "q5"]].to_numpy(float) @ w_top for m in q_srcs_oof], axis=0)
    gt_b1_top = np.mean([np.column_stack([t[c] for c in ("q2", "q3", "q4", "q5")]) @ w_top for t in q_srcs_te], axis=0)

    g_bge = 0.5 * x15_bg["eg"].to_numpy(float) + 0.5 * j11_bg["eg"].to_numpy(float)
    gt_bge = 0.5 * np.asarray(x15_bgt["eg"], float) + 0.5 * np.asarray(j11_bgt["eg"], float)

    g_tab = 0.5 * tab_icl_df["eg"].to_numpy(float) + 0.5 * tab_pfn_df["eg"].to_numpy(float)
    gt_tab = 0.5 * np.asarray(tab_icl_te["eg"], float) + 0.5 * np.asarray(tab_pfn_te["eg"], float)

    # Test decoupled eg variants on top of TWO strong pb bases: exp013_v1 pb AND best_a_nm pb
    finalists = [
        ("exp011_v2 (LB 0.67796)", pb11, g11, pbt11, gt11),
        ("exp013_v1 (LB 0.67799)", pb13, g13, pbt13, gt13),
        (f"{best_a_nm} (base eg)", ba_pb, ba_eg, ba_pbt, ba_egt),
    ]
    for ptag, pbo, ego, pbt, egt in [(best_a_nm, ba_pb, ba_eg, ba_pbt, ba_egt), ("exp013_pb", pb13, g13, pbt13, gt13)]:
        eg_variants = [
            ("B1_topheavy_15", 0.85 * ego + 0.15 * g_b1_top, 0.85 * egt + 0.15 * gt_b1_top),
            ("B1_bge_eg_15", 0.85 * ego + 0.15 * g_bge, 0.85 * egt + 0.15 * gt_bge),
            ("B2_tab010_20", 0.80 * ego + 0.20 * g_tab, 0.80 * egt + 0.20 * gt_tab),
            ("B2_tab010_30", 0.70 * ego + 0.30 * g_tab, 0.70 * egt + 0.30 * gt_tab),
            ("B3_egmeta_ridge_25", 0.75 * ego + 0.25 * meta_oof["ridge_pos"], 0.75 * egt + 0.25 * meta_te["ridge_pos"]),
            ("B3_egmeta_lgb_20", 0.80 * ego + 0.20 * meta_oof["lgb_l2"], 0.80 * egt + 0.20 * meta_te["lgb_l2"]),
            ("B3_egmeta_rank_15", 0.85 * ego + 0.15 * meta_oof["lgb_rank"], 0.85 * egt + 0.15 * meta_te["lgb_rank"]),
            ("B3_egmeta_combo_25", 0.75 * ego + 0.25 * meta_oof["combo"], 0.75 * egt + 0.25 * meta_te["combo"]),
            ("B3_egmeta_combo_35", 0.65 * ego + 0.35 * meta_oof["combo"], 0.65 * egt + 0.35 * meta_te["combo"]),
            ("B4_meta20_tab20", 0.60 * ego + 0.20 * meta_oof["combo"] + 0.20 * g_tab, 0.60 * egt + 0.20 * meta_te["combo"] + 0.20 * gt_tab),
            ("B4_meta25_tab25", 0.50 * ego + 0.25 * meta_oof["combo"] + 0.25 * g_tab, 0.50 * egt + 0.25 * meta_te["combo"] + 0.25 * gt_tab),
        ]
        for vnm, gn, gtn in eg_variants:
            finalists.append((f"{ptag}+{vnm}", pbo, gn, pbt, gtn))

    # Also test A5_xf4_jbg_eq1213_mho and A6_xf_j11_J20_mho_eq1213 with B4_meta20_tab20
    for anm in ("A5_xf4_jbg_eq1213_mho", "A6_xf_j11_J20_mho_eq1213", "A8_keepctx_e5_sp2_eq1213_sl2"):
        apb, aeg, apbt, aegt = axis_a_res[anm]
        finalists.append((f"{anm}+B3_meta25", apb, 0.75 * aeg + 0.25 * meta_oof["combo"], apbt, 0.75 * aegt + 0.25 * meta_te["combo"]))
        finalists.append((f"{anm}+B4_m20_t20", apb, 0.60 * aeg + 0.20 * meta_oof["combo"] + 0.20 * g_tab, apbt, 0.60 * aegt + 0.20 * meta_te["combo"] + 0.20 * gt_tab))

    print("\n=== AXIS B SUMMARY: ALL DECOUPLED `eg` CANDIDATES ===")
    scored_rows = []
    for nm, pbo, ego, pbt, egt in finalists:
        h, q, r, arr = _eval_qr_t55(pbo, ego, sa, fa, ia, ya)
        sm = _eval_smooth_t(pbo, ego, sa, fa, ia, ya)
        dfc = E4.copy(); dfc["pb"] = pbo; dfc["eg"] = ego
        tw = _venue_reweighted_t55(dfc)
        nkr = _eval_nokr24_t55(pbo, ego, sa, fa, ia, ya, nokr24_mask)
        auc = float(roc_auc_score(yb, pbo))
        d13 = arr - arr13
        d11 = arr - arr11
        sd13 = {str(s): round(float(d13[s * 5 : (s + 1) * 5].mean()), 5) for s in SEEDS}
        comp = 0.4 * h + 0.3 * sm + 0.3 * tw
        scored_rows.append((comp, nm, h, q, r, sm, tw, nkr, float(d13.mean()), int((d13 > 0).sum()), float(d11.mean()), int((d11 > 0).sum()), sd13, auc, dfc, pbt, egt))

    for row in sorted(scored_rows, key=lambda x: -x[0])[:18]:
        _, nm, h, q, r, sm, tw, nkr, d13, w13, d11, w11, sd13, auc, _, _, _ = row
        print(
            f"  {nm:42s} | T55={h:.5f}(Q={q:.5f}) SmT={sm:.5f} TestW={tw:.5f} NoKR24={nkr:.5f} "
            f"| d13={d13:+.5f}({w13:2d}/15) d11={d11:+.5f}({w11:2d}/15) | AUC={auc:.4f}"
        )

    # =========================================================================
    # AXIS C: TOP 5 FINALISTS FULL AUDIT (298-BOOTSTRAP + TEST DIFF + TRAP GUARD)
    # =========================================================================
    prio13 = to_priority_notie(gt13, pbt13 >= 0.55)
    sel13 = prio13 > 0
    prio11 = to_priority_notie(gt11, pbt11 >= 0.55)
    sel11 = prio11 > 0

    top5 = [r for r in sorted(scored_rows, key=lambda x: -x[0]) if not r[1].startswith("exp01")][:5]
    audit_top5 = []
    print("\n=== AXIS C: TOP 5 FINALISTS — BOOTSTRAP WIN RATE & TEST DIFF VS exp013_v1 ===")
    for _, nm, h, q, r, sm, tw, nkr, d13, w13, d11, w11, sd13, auc, dfc, pbt, egt in top5:
        wr13, dm13 = subsample_298_win_rate(dfc, df13, policy="FixedT55", n_draws=300)
        wr11, dm11 = subsample_298_win_rate(dfc, df11, policy="FixedT55", n_draws=300)
        pols = eval_top_policies(dfc)
        aucs = _eval_split_auc(dfc, ha_map)
        prio = to_priority_notie(egt, pbt >= 0.55)
        sel = prio > 0
        added = [int(x) for x in te_ids[sel & ~sel13]]
        dropped = [int(x) for x in te_ids[~sel & sel13]]
        sp_all = float(spearmanr(prio13, prio).statistic)
        sp_ov = float(spearmanr(prio13[sel & sel13], prio[sel & sel13]).statistic)
        traps_added = sorted(TRAP_IDS & set(added))
        print(f"\n  [{nm}]")
        print(
            f"    T55={h:.5f} (Q={q:.5f} R={r:.5f}) | SmT={sm:.5f} | TestW={tw:.5f} | NoKR24={nkr:.5f} | P0={pols['P0_baseline']['honest']:.5f}\n"
            f"    d13={d13:+.5f} ({w13}/15, seeds={sd13}) | win298_013={wr13*100:.1f}% | win298_011={wr11*100:.1f}%\n"
            f"    AUC={aucs['all']:.4f} (abs1={aucs['has_abs_1']:.4f} cav={aucs['cav']:.4f} kr={aucs['kr']:.4f} lics={aucs['lics']:.4f})\n"
            f"    Test: {int(sel.sum())}/596 (+{len(added)}/-{len(dropped)} vs exp013_v1, Sp_all={sp_all:.5f}, Sp_ov={sp_ov:.5f}, traps_added={traps_added})"
        )
        for tag, lst in [("ADD", added), ("DRP", dropped)]:
            for pid in lst[:8]:
                tr_row = te_lu.loc[pid]
                print(f"      {tag} id={pid:4d} {tr_row['venue']:5s} {int(tr_row['year'])} abs={ha_map[pid]} | {str(tr_row['doi'])[:26]:26s} | {str(tr_row['title'])[:62]}")
        audit_top5.append({
            "name": nm, "T55": round(h, 5), "Q": round(q, 5), "R": round(r, 5),
            "SmoothT": round(sm, 5), "TestW_T55": round(tw, 5), "NoKR24_T55": round(nkr, 5),
            "P0": round(pols["P0_baseline"]["honest"], 5),
            "d13": round(d13, 5), "wins13": w13, "seeds_d13": sd13,
            "win298_013": round(wr13, 4), "win298_011": round(wr11, 4),
            "aucs": {k: round(v, 4) for k, v in aucs.items()},
            "test_selected": int(sel.sum()), "added": added, "dropped": dropped,
            "spearman_all": round(sp_all, 5), "spearman_overlap": round(sp_ov, 5),
            "traps_added": traps_added,
        })

    out_json = OUT / "exp015_local_audit.json"
    out_json.write_text(json.dumps({"top5": audit_top5}, indent=2), encoding="utf-8")
    print(f"\nSaved {out_json} in {time.time() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        raise SystemExit(main())
