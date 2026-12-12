"""Clean 15-Fold Zero-Leakage Local Audit for EXP-019:
Retrieval-Augmented Cross-Encoder (`kNN-In-Context`, Top-4 strictly train-only neighbors,
max_len=512, 0% PL, IW iclp=0.35 / kr>=2024=0.50, Snapshot 0.35*ep3 + 0.65*ep4).

    .venv-gpu\\Scripts\\python.exe -m research.exp019_audit_local

Benchmarked strictly against `exp018_v3 (0.68086)` AND `exp018_v4 (pure g17)`.
Anti-regression rules enforced: 0% S2-TLDR, 0% C&S, 0% 1-level OOF stacking, 0% negative weights, 0% leakage.
"""
from __future__ import annotations

import json
import time
import warnings

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from research.ens_compare import exp004
from research.exp005_ensemble import _prob
from research.exp008_llm_emb_cv import subsample_298_win_rate
from research.exp016_audit_local import CTX_IW_ALL, _eval_nokr24_t, _eval_qr_t, _eval_smootht_shift
from research.exp017_audit_local import EXP017_RICH
from research.exp018_step0_calib_audit import nested_align_by_abs
from research.finetune_cv import OUT, logit
from scripts.blend_exp006_local import discover_ctx_models
from scripts.blend_exp007_local import (
    discover_kaggle_abs_models,
    load_local_exp007_models,
    strict_nested_q10_residual,
    to_priority_notie,
)
from scripts.build_exp011_submission import _align_test_dict
from scripts.build_exp016_submission import _eval_testw_nokr24_t
from src.data import ROOT, load_all
from src.models import CompactQ10Residual
from src.validation import SEEDS

warnings.filterwarnings("ignore", category=UserWarning)

KNN19_ALL = (
    "knn19_arctic_l_v2",
    "knn19_specter2",
    "knn19_e5_large",
    "knn19_bge_m3",
    "knn19_me5_large",
    "knn19_scibert",
)
KNN19_CORE4 = (
    "knn19_arctic_l_v2",
    "knn19_specter2",
    "knn19_e5_large",
    "knn19_bge_m3",
)
KNN19_TOP3 = (
    "knn19_arctic_l_v2",
    "knn19_specter2",
    "knn19_bge_m3",
)
KNN19_TOP2 = (
    "knn19_arctic_l_v2",
    "knn19_specter2",
)
KNN19_DIV3 = (
    "knn19_arctic_l_v2",
    "knn19_bge_m3",
    "knn19_me5_large",
)
KNN19_W = {
    "knn19_arctic_l_v2": 0.30,
    "knn19_specter2": 0.24,
    "knn19_e5_large": 0.18,
    "knn19_bge_m3": 0.14,
    "knn19_me5_large": 0.10,
    "knn19_scibert": 0.04,
}


def nested_offset_by_abs(
    zm: np.ndarray,
    ztm: np.ndarray,
    z_ref: np.ndarray,
    sa: np.ndarray,
    fa: np.ndarray,
    ha: np.ndarray,
    te_ha: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Strictly zero-leakage per-fold mean-offset alignment inside each `has_abs` group."""
    z_out = np.empty_like(zm, dtype=np.float64)
    for s in SEEDS:
        ms = sa == s
        for k in range(5):
            mt = ms & (fa != k)
            mv = ms & (fa == k)
            for grp in (True, False):
                mtr = mt & (ha == grp)
                mva = mv & (ha == grp)
                mu_m = float(zm[mtr].mean())
                mu_r = float(z_ref[mtr].mean())
                z_out[mva] = zm[mva] + (mu_r - mu_m)

    zt_out = np.empty_like(ztm, dtype=np.float64)
    for grp in (True, False):
        mo = ha == grp
        mte = te_ha == grp
        mu_m = float(zm[mo].mean())
        mu_r = float(z_ref[mo].mean())
        zt_out[mte] = ztm[mte] + (mu_r - mu_m)
    return z_out, zt_out


def main() -> int:
    t0 = time.time()
    tr, te = load_all(check=True)
    te_ids = te["id"].to_numpy(np.int64)
    all_meta = pd.concat(
        [tr[["id", "venue", "year", "title", "authors", "doi"]], te[["id", "venue", "year", "title", "authors", "doi"]]],
        ignore_index=True,
    )
    tr_yr_map = dict(zip(tr["id"].to_numpy(int), tr["year"].to_numpy(int)))
    tr_ven_map = dict(zip(tr["id"].to_numpy(int), tr["venue"].astype(str).to_numpy()))

    _, E4 = exp004()
    idx = E4.index
    idf = idx.to_frame(index=False)
    sa = idf["seed"].to_numpy(int)
    fa = idf["fold"].to_numpy(int)
    ia = idf["id"].to_numpy(int)
    ya = E4["label"].to_numpy(int)
    yb = (ya > 1).astype(int)
    va = E4["venue"].astype(str).to_numpy()
    nokr24 = np.array([not (tr_ven_map[int(i)] == "kr" and tr_yr_map[int(i)] >= 2024) for i in ia], dtype=bool)

    df_txt18 = pd.read_csv(ROOT / "data" / "interim" / "exp018_texts.csv")
    ha_map = dict(zip(df_txt18["id"].astype(int), df_txt18["has_abs"].astype(int)))
    ha_mask = np.array([ha_map[int(i)] == 1 for i in ia], dtype=bool)
    te_ha_mask = np.array([ha_map[int(i)] == 1 for i in te_ids], dtype=bool)

    def lz(v):
        return logit(np.clip(np.asarray(v, dtype=np.float64), 1e-6, 1.0 - 1e-6))

    def ld_pkl(s):
        return (
            pd.read_pickle(OUT / f"{s}_oof.pkl").loc[idx],
            _align_test_dict(dict(np.load(OUT / f"test_pred_{s}.npz")), te_ids, s),
        )

    def ld_csv(s):
        return (
            pd.read_csv(OUT / f"{s}_oof.csv").set_index(["seed", "fold", "id"]).loc[idx],
            _align_test_dict(dict(np.load(OUT / f"test_pred_{s}.npz")), te_ids, s),
        )

    def avg_comp(pairs_dict: dict[str, tuple[pd.DataFrame, dict]], weights: dict[str, float] | None = None):
        keys = list(pairs_dict.keys())
        ws = (
            {k: 1.0 / len(keys) for k in keys}
            if weights is None
            else {k: weights[k] / sum(weights[x] for x in keys) for k in keys}
        )
        z = sum(ws[k] * lz(pairs_dict[k][0]["pb"]) for k in keys)
        g = sum(ws[k] * pairs_dict[k][0]["eg"].to_numpy(float) for k in keys)
        zt = sum(ws[k] * lz(pairs_dict[k][1]["pb"]) for k in keys)
        gt = sum(ws[k] * np.asarray(pairs_dict[k][1]["eg"], float) for k in keys)
        return z, g, zt, gt

    # Load baselines (exp017_v1, exp018_v3, exp018_v4) + EXP-019
    e4_te = _align_test_dict(dict(np.load(ROOT / "outputs" / "exp004_ft_ens_v1" / "test_predictions.npz")), te_ids, "E4")
    ctx_old = {
        k: (d, _align_test_dict(t, te_ids, k))
        for k, (d, t) in discover_ctx_models(idx, E4, require_test=True, min_oof_auc=0.78).items()
    }
    sp_df, sp_te = discover_kaggle_abs_models(idx, require_test=True, min_auc=0.75)["exp007_abs_specter2"]
    sp_te = _align_test_dict(sp_te, te_ids, "sp2")
    kn_df, kn_te = load_local_exp007_models(idx, require_test=True)["exp007_oa_ref_knn"]
    kn_te = _align_test_dict(kn_te, te_ids, "knn")

    eq13_df, eq13_te = ld_pkl("exp013_embed_q10_s2_v2_iw")
    sl_df, sl_te = ld_pkl("exp012a_s2_text_lin")
    zq, gq = strict_nested_q10_residual(tr, all_meta, idf, ya)
    gqt, zqt = CompactQ10Residual(all_meta).fit(tr).predict(te)

    j11_sp, j11_spt = ld_csv("joint_pl_specter2")
    j11_bg, j11_bgt = ld_csv("joint_pl_bge_large")
    j11_e5, j11_e5t = ld_csv("joint_e5_large")

    ciw = {k: ld_csv(k) for k in CTX_IW_ALL}
    jm3_df, jm3_te = ld_csv("joint_iw_bge_m3")
    e17 = {k: ld_csv(k) for k in EXP017_RICH}
    j18_e5_df, j18_e5_te = ld_csv("j18_e5_large")
    j18_gte_df, j18_gte_te = ld_csv("j18_gte_large")
    j18_sp2_df, j18_sp2_te = ld_csv("j18_specter2")
    k19 = {k: ld_csv(k) for k in KNN19_ALL}

    z_e4, g_e4, zt_e4, gt_e4 = lz(E4["pb"]), E4["eg"].to_numpy(float), lz(e4_te["pb"]), np.asarray(e4_te["eg"], float)
    z_ctx3, g_ctx3, zt_ctx3, gt_ctx3 = avg_comp(ctx_old)
    z_j11, g_j11, zt_j11, gt_j11 = avg_comp(
        {"sp": (j11_sp, j11_spt), "bg": (j11_bg, j11_bgt), "e5": (j11_e5, j11_e5t)},
        {"sp": 0.4, "bg": 0.4, "e5": 0.2},
    )

    z13 = 0.97 * (0.25 * z_e4 + 0.32 * z_ctx3 + 0.05 * lz(sp_df["pb"]) + 0.18 * z_j11 + 0.15 * lz(eq13_df["pb"]) + 0.05 * lz(kn_df["pb"]) + 0.20 * zq) + 0.03 * lz(sl_df["pb"])
    g13 = 0.97 * (0.25 * g_e4 + 0.32 * g_ctx3 + 0.05 * sp_df["eg"].to_numpy(float) + 0.18 * g_j11 + 0.15 * eq13_df["eg"].to_numpy(float) + 0.05 * kn_df["eg"].to_numpy(float) + 0.23 * gq) + 0.03 * sl_df["eg"].to_numpy(float)
    zt13 = 0.97 * (0.25 * zt_e4 + 0.32 * zt_ctx3 + 0.05 * lz(sp_te["pb"]) + 0.18 * zt_j11 + 0.15 * lz(eq13_te["pb"]) + 0.05 * lz(kn_te["pb"]) + 0.20 * zqt) + 0.03 * lz(sl_te["pb"])
    gt13 = 0.97 * (0.25 * gt_e4 + 0.32 * gt_ctx3 + 0.05 * np.asarray(sp_te["eg"], float) + 0.18 * gt_j11 + 0.15 * np.asarray(eq13_te["eg"], float) + 0.05 * np.asarray(kn_te["eg"], float) + 0.23 * gqt) + 0.03 * np.asarray(sl_te["eg"], float)

    ws_c = {"ctx_iw_e5_large": 0.25, "ctx_iw_bge_m3": 0.25, "ctx_iw_specter2": 0.25, "ctx_iw_scibert": 0.125, "ctx_iw_bge_large": 0.125}
    _, g_ciw, _, gt_ciw = avg_comp(ciw, ws_c)
    g_exp16 = 0.70 * g_ciw + 0.30 * jm3_df["eg"].to_numpy(float)
    gt_exp16 = 0.70 * gt_ciw + 0.30 * np.asarray(jm3_te["eg"], float)
    e17_rich_eq = avg_comp(e17)

    z17 = 0.85 * z13 + 0.15 * (0.65 * lz(ciw["ctx_iw_bge_m3"][0]["pb"]) + 0.35 * lz(jm3_df["pb"]))
    zt17 = 0.85 * zt13 + 0.15 * (0.65 * lz(ciw["ctx_iw_bge_m3"][1]["pb"]) + 0.35 * lz(jm3_te["pb"]))
    g16 = 0.65 * g13 + 0.35 * g_exp16
    gt16 = 0.65 * gt13 + 0.35 * gt_exp16
    g17 = 0.65 * g16 + 0.35 * e17_rich_eq[1]
    gt17 = 0.65 * gt16 + 0.35 * e17_rich_eq[3]

    off_e5 = float((lz(j18_e5_df["pb"]) - z17).mean())
    off_sp2 = float((lz(j18_sp2_df["pb"]) - z17).mean())
    zv3 = np.where(ha_mask, 0.85 * z17 + 0.10 * (lz(j18_e5_df["pb"]) - off_e5) + 0.05 * (lz(j18_sp2_df["pb"]) - off_sp2), z17)
    ztv3 = np.where(te_ha_mask, 0.85 * zt17 + 0.10 * (lz(j18_e5_te["pb"]) - off_e5) + 0.05 * (lz(j18_sp2_te["pb"]) - off_sp2), zt17)
    gv3 = 0.90 * g17 + 0.10 * j18_gte_df["eg"].to_numpy(float)
    gtv3 = 0.90 * gt17 + 0.10 * np.asarray(j18_gte_te["eg"], float)

    # Mandatory Sanity Gate: exp017_v1, exp018_v3, exp018_v4
    old17 = pd.read_csv(ROOT / "submissions" / "exp017_v1.csv")
    oldv3 = pd.read_csv(ROOT / "submissions" / "exp018_v3.csv")
    oldv4 = pd.read_csv(ROOT / "submissions" / "exp018_v4.csv")
    assert np.array_equal(old17["id"].to_numpy(int), te_ids)
    assert np.array_equal(oldv3["id"].to_numpy(int), te_ids)
    assert np.array_equal(oldv4["id"].to_numpy(int), te_ids)

    diff17 = float(np.abs(to_priority_notie(gt17, _prob(zt17) >= 0.54, check_notie=True) - old17["priority"].to_numpy()).max())
    diffv3 = float(np.abs(to_priority_notie(gtv3, _prob(ztv3) >= 0.54, check_notie=True) - oldv3["priority"].to_numpy()).max())
    diffv4 = float(np.abs(to_priority_notie(gt17, _prob(ztv3) >= 0.54, check_notie=True) - oldv4["priority"].to_numpy()).max())
    print(f"[SANITY] exp017_v1={diff17:.2e} | exp018_v3={diffv3:.2e} | exp018_v4={diffv4:.2e}", flush=True)
    assert diff17 < 1e-5 and diffv3 < 1e-5 and diffv4 < 1e-5, f"Sanity reproduction failed: {diff17}, {diffv3}, {diffv4}"

    pbv3, pbtv3 = _prob(zv3), _prob(ztv3)
    priov3 = oldv3["priority"].to_numpy(float)
    selv3 = priov3 > 0
    _, _, _, arrv3 = _eval_qr_t(pbv3, gv3, sa, fa, ia, ya, 0.54)
    arrv3_s = arrv3.reshape(3, 5).mean(axis=1)
    dfv3_sh = E4.copy()
    dfv3_sh["pb"] = np.clip(pbv3 + 0.01, 1e-6, 1.0 - 1e-6)
    dfv3_sh["eg"] = gv3

    # Build zero-leakage nested alignments for kNN19 & j18_v3sub
    k19_packs = {k: (lz(k19[k][0]["pb"]), k19[k][0]["eg"].to_numpy(float), lz(k19[k][1]["pb"]), np.asarray(k19[k][1]["eg"], float)) for k in KNN19_ALL}
    sub_packs = {
        "knn19_W": avg_comp(k19, KNN19_W),
        "knn19_core4": avg_comp({k: k19[k] for k in KNN19_CORE4}),
        "knn19_top3": avg_comp({k: k19[k] for k in KNN19_TOP3}),
        "knn19_top2": avg_comp({k: k19[k] for k in KNN19_TOP2}),
        "knn19_div3": avg_comp({k: k19[k] for k in KNN19_DIV3}),
        "knn19_all6": avg_comp(k19),
    }
    all_k19_packs = {**k19_packs, **sub_packs}

    k19_off = {}
    k19_std = {}
    for pname, (zk, _, ztk, _) in all_k19_packs.items():
        k19_off[pname] = nested_offset_by_abs(zk, ztk, z17, sa, fa, ha_mask, te_ha_mask)
        k19_std[pname] = nested_align_by_abs(zk, ztk, z17, sa, fa, ha_mask, te_ha_mask)

    j18_e5_off = nested_offset_by_abs(lz(j18_e5_df["pb"]), lz(j18_e5_te["pb"]), z17, sa, fa, ha_mask, te_ha_mask)
    j18_sp2_off = nested_offset_by_abs(lz(j18_sp2_df["pb"]), lz(j18_sp2_te["pb"]), z17, sa, fa, ha_mask, te_ha_mask)
    z_e18_v3sub = (2.0 / 3.0) * j18_e5_off[0] + (1.0 / 3.0) * j18_sp2_off[0]
    zt_e18_v3sub = (2.0 / 3.0) * j18_e5_off[1] + (1.0 / 3.0) * j18_sp2_off[1]

    # =====================================================================
    # PART 1: Standalone + Sub-ensembles + Calibration Shift + Corr Matrices
    # =====================================================================
    print("\n=== PART 1: EXP-019 STANDALONE + SUB-ENSEMBLES + CALIBRATION SHIFT ===")
    p1_packs = (
        [(k, k19_packs[k]) for k in KNN19_ALL]
        + [(k, sub_packs[k]) for k in ("knn19_core4", "knn19_top3", "knn19_top2", "knn19_div3", "knn19_all6", "knn19_W")]
        + [
            ("BASE_exp018_v3", (zv3, gv3, ztv3, gtv3)),
            ("BASE_exp018_v4", (zv3, g17, ztv3, gt17)),
            ("REF_exp017_v1", (z17, g17, zt17, gt17)),
        ]
    )
    p1_rows = {}
    for sname, (z, g, zt, gt) in p1_packs:
        pb, pbt = _prob(z), _prob(zt)
        h55, _, _, _ = _eval_qr_t(pb, g, sa, fa, ia, ya, 0.55)
        h54, _, _, _ = _eval_qr_t(pb, g, sa, fa, ia, ya, 0.54)
        twn = _eval_testw_nokr24_t(ia, ya, sa, fa, va, nokr24, pb, g, 0.54)
        auc = float(roc_auc_score(yb, pb))
        n24a = float(roc_auc_score(yb[nokr24], pb[nokr24]))
        a1 = float(roc_auc_score(yb[ha_mask], pb[ha_mask]))
        a0 = float(roc_auc_score(yb[~ha_mask], pb[~ha_mask]))
        lics = float(roc_auc_score(yb[va == "lics"], pb[va == "lics"]))
        cav = float(roc_auc_score(yb[va == "cav"], pb[va == "cav"]))
        oa1, oa0 = float(pb[ha_mask].mean()), float(pb[~ha_mask].mean())
        ta1, ta0 = float(pbt[te_ha_mask].mean()), float(pbt[~te_ha_mask].mean())
        print(
            f"  {sname:18s} | AUC={auc:.4f} N24A={n24a:.4f} (a1={a1:.4f} a0={a0:.4f} lics={lics:.4f} cav={cav:.4f}) "
            f"| T55={h55:.5f} T54={h54:.5f} TWN54={twn:.5f} | pb(a1/a0) oof={oa1:.3f}/{oa0:.3f} te={ta1:.3f}/{ta0:.3f}"
        )
        p1_rows[sname] = {
            "auc": round(auc, 5), "n24_auc": round(n24a, 5), "abs1_auc": round(a1, 5), "abs0_auc": round(a0, 5),
            "lics": round(lics, 5), "cav": round(cav, 5), "t55": round(h55, 5), "t54": round(h54, 5), "twn54": round(twn, 5),
            "oof_pb_a1": round(oa1, 4), "oof_pb_a0": round(oa0, 4), "te_pb_a1": round(ta1, 4), "te_pb_a0": round(ta0, 4),
        }

    print("\n=== CORRELATION MATRIX 1: NoKR24 OOF `pb` LOGITS ===")
    corr_pb = {
        "z17": z17,
        "zv3": zv3,
        "j18_e5": lz(j18_e5_df["pb"]),
        "j18_sp2": lz(j18_sp2_df["pb"]),
        "e17_r5": e17_rich_eq[0],
        "oa_knn": lz(kn_df["pb"]),
        "k_arc": k19_packs["knn19_arctic_l_v2"][0],
        "k_sp2": k19_packs["knn19_specter2"][0],
        "k_e5": k19_packs["knn19_e5_large"][0],
        "k_m3": k19_packs["knn19_bge_m3"][0],
        "k_me5": k19_packs["knn19_me5_large"][0],
        "k_sci": k19_packs["knn19_scibert"][0],
    }
    print(pd.DataFrame({k: v[nokr24] for k, v in corr_pb.items()}).corr().round(3).to_string())

    print("\n=== CORRELATION MATRIX 2: NoKR24 OOF `eg` RANKING ===")
    corr_eg = {
        "g17": g17,
        "gv3": gv3,
        "j18_gte": j18_gte_df["eg"].to_numpy(float),
        "k_arc": k19_packs["knn19_arctic_l_v2"][1],
        "k_sp2": k19_packs["knn19_specter2"][1],
        "k_e5": k19_packs["knn19_e5_large"][1],
        "k_m3": k19_packs["knn19_bge_m3"][1],
        "k_me5": k19_packs["knn19_me5_large"][1],
        "k_sci": k19_packs["knn19_scibert"][1],
    }
    print(pd.DataFrame({k: v[nokr24] for k, v in corr_eg.items()}).corr().round(3).to_string())

    # Helper to evaluate any candidate accurately (w298 computed on demand)
    def eval_cand(cname: str, family: str, pack, thr: float = 0.540, n_draws: int = 0, verbose: bool = False):
        z, g, zt, gt = pack
        pb, pbt = _prob(z), _prob(zt)
        h, q, r, arr = _eval_qr_t(pb, g, sa, fa, ia, ya, thr)
        sm = _eval_smootht_shift(pb, g, sa, fa, ia, ya, shift=thr - 0.55)
        n24 = _eval_nokr24_t(pb, g, sa, fa, ia, ya, nokr24, thr)
        twn = _eval_testw_nokr24_t(ia, ya, sa, fa, va, nokr24, pb, g, thr)
        auc = float(roc_auc_score(yb, pb))
        n24a = float(roc_auc_score(yb[nokr24], pb[nokr24]))
        a1 = float(roc_auc_score(yb[ha_mask], pb[ha_mask]))
        a0 = float(roc_auc_score(yb[~ha_mask], pb[~ha_mask]))
        lics = float(roc_auc_score(yb[va == "lics"], pb[va == "lics"]))
        cav = float(roc_auc_score(yb[va == "cav"], pb[va == "cav"]))

        swv3 = int((arr.reshape(3, 5).mean(axis=1) > arrv3_s).sum())
        fwv3 = int((arr > arrv3).sum())
        dv3 = float((arr - arrv3).mean())

        wrv3 = None
        if n_draws > 0:
            if np.allclose(pb, pbv3) and np.allclose(g, gv3) and abs(thr - 0.54) < 1e-9:
                wrv3 = 0.500
            else:
                dfc = E4.copy()
                dfc["pb"] = np.clip(pb + (0.55 - thr), 1e-6, 1.0 - 1e-6)
                dfc["eg"] = g
                wrv3, _ = subsample_298_win_rate(dfc, dfv3_sh, policy="FixedT55", n_draws=n_draws)

        prio = to_priority_notie(gt, pbt >= thr, check_notie=True)
        sel = prio > 0
        added = sorted([int(x) for x in te_ids[sel & ~selv3]])
        dropped = sorted([int(x) for x in te_ids[~sel & selv3]])
        sel_a1 = int((sel & te_ha_mask).sum())
        sel_a0 = int((sel & ~te_ha_mask).sum())
        sp_prio_v3 = float(spearmanr(priov3, prio).statistic)
        sp_eg_17 = float(spearmanr(gt17, gt).statistic)
        has1581 = bool(sel[te_ids == 1581][0])

        row = {
            "name": cname,
            "family": family,
            "thr": thr,
            "fixed_t": round(h, 5),
            "q": round(q, 5),
            "r": round(r, 5),
            "smooth_t": round(sm, 5),
            "nokr24": round(n24, 5),
            "testw_nokr24": round(twn, 5),
            "auc": round(auc, 5),
            "nokr24_auc": round(n24a, 5),
            "abs1_auc": round(a1, 5),
            "abs0_auc": round(a0, 5),
            "lics": round(lics, 5),
            "cav": round(cav, 5),
            "dv3": round(dv3, 5),
            "seed_wins_v3": swv3,
            "fold_wins_v3": fwv3,
            "w298_v3": None if wrv3 is None else round(wrv3, 4),
            "te_sel": int(sel.sum()),
            "te_sel_a1": sel_a1,
            "te_sel_a0": sel_a0,
            "added_v3": added,
            "dropped_v3": dropped,
            "has1581": has1581,
            "sp_prio_v3": round(sp_prio_v3, 5),
            "sp_eg_17": round(sp_eg_17, 5),
        }
        if verbose:
            w_str = f" wV3={wrv3*100:4.1f}%" if wrv3 is not None else ""
            print(
                f"  {cname:38s} | T={h:.5f} ({dv3:+.5f},{swv3}/3s,{fwv3:2d}/15f) Q={q:.5f} R={r:.5f} "
                f"Sm={sm:.5f} N24={n24:.5f} TWN={twn:.5f} | AUC={auc:.4f} N24A={n24a:.4f} a1={a1:.4f} a0={a0:.4f} lics={lics:.4f}{w_str} "
                f"| Te={int(sel.sum())} ({sel_a1}+{sel_a0}, +{len(added)}/-{len(dropped)})",
                flush=True,
            )
        return row

    # =====================================================================
    # PART 2: Individual +0.10 Marginal Lift on Top of BASE_v4 (zv3, g17)
    # =====================================================================
    print("\n=== PART 2: INDIVIDUAL +0.10 MARGINAL LIFT ON TOP OF BASE_v4 (zv3, g17) AT thr=0.540 ===")
    p2_rows = []
    for mode in ("eg_only", "pb_a1_off", "pb_all_std", "pb_a1_off+eg"):
        print(f"  -- Mode: {mode} --")
        p2_rows.append(eval_cand(f"BASE_v4__{mode}", "P2", (zv3, g17, ztv3, gt17), 0.54, verbose=True))
        for k in KNN19_ALL:
            _, gk, _, gtk = k19_packs[k]
            zko, ztko = k19_off[k]
            zks, ztks = k19_std[k]
            if mode == "eg_only":
                pack = (zv3, 0.90 * g17 + 0.10 * gk, ztv3, 0.90 * gt17 + 0.10 * gtk)
            elif mode == "pb_a1_off":
                zu = np.where(ha_mask, 0.90 * zv3 + 0.10 * zko, zv3)
                ztu = np.where(te_ha_mask, 0.90 * ztv3 + 0.10 * ztko, ztv3)
                pack = (zu, g17, ztu, gt17)
            elif mode == "pb_all_std":
                pack = (0.90 * zv3 + 0.10 * zks, g17, 0.90 * ztv3 + 0.10 * ztks, gt17)
            else:
                zu = np.where(ha_mask, 0.90 * zv3 + 0.10 * zko, zv3)
                ztu = np.where(te_ha_mask, 0.90 * ztv3 + 0.10 * ztko, ztv3)
                pack = (zu, 0.90 * g17 + 0.10 * gk, ztu, 0.90 * gt17 + 0.10 * gtk)
            p2_rows.append(eval_cand(f"{k}__{mode}", "P2", pack, 0.54, verbose=True))

    # =====================================================================
    # PART 3: Structured Low-DOF Zero-Leakage Ensemble Grid
    # =====================================================================
    print("\n=== PART 3: STRUCTURED ENSEMBLE GRID vs BASE_v3 (0.68086) & BASE_v4 (pure g17) ===")
    cand_packs = {}
    p3_rows = []

    def reg(cname: str, family: str, pack, thr: float = 0.540, verbose: bool = True):
        cand_packs[cname] = (pack, thr, family)
        r = eval_cand(cname, family, pack, thr=thr, verbose=verbose)
        p3_rows.append(r)
        return r

    reg("BASE_exp018_v3@540", "BASE", (zv3, gv3, ztv3, gtv3), 0.540)
    reg("BASE_exp018_v4@540", "BASE", (zv3, g17, ztv3, gt17), 0.540)

    # Family A: eg-only upgrade on g17 (exact 363/596 of exp018_v3) + gv3 comparison
    print("  -- Family A: eg-only upgrade on g17 (exact 363/596 selection) --")
    for pname in ("knn19_core4", "knn19_top3", "knn19_top2", "knn19_all6", "knn19_W", "knn19_arctic_l_v2"):
        _, gk, _, gtk = all_k19_packs[pname]
        for w in (0.05, 0.10, 0.15, 0.20, 0.25, 0.30):
            reg(
                f"A_g17_{pname}_eg{int(round(w*100)):02d}",
                "A",
                (zv3, (1.0 - w) * g17 + w * gk, ztv3, (1.0 - w) * gt17 + w * gtk),
                0.540,
            )
    _, g_w, _, gt_w = all_k19_packs["knn19_W"]
    for w in (0.10, 0.15, 0.20):
        reg(
            f"A_gv3_knn19_W_eg{int(round(w*100)):02d}",
            "A",
            (zv3, (1.0 - w) * gv3 + w * g_w, ztv3, (1.0 - w) * gtv3 + w * gt_w),
            0.540,
        )

    # Family B1: has_abs=1 pb upgrade blended onto zv3 (has_abs=0 locked to z17) + g17/k19 eg
    print("  -- Family B1: has_abs=1 pb on zv3 (nested offset; plus std for W/core4) + eg --")
    b_packs = (
        "knn19_W", "knn19_core4", "knn19_top3", "knn19_top2",
        "knn19_all6", "knn19_arctic_l_v2", "knn19_specter2", "knn19_bge_m3",
    )
    for pname in b_packs:
        _, gk, _, gtk = all_k19_packs[pname]
        methods = [("off", k19_off[pname])]
        if pname in ("knn19_W", "knn19_core4"):
            methods.append(("std", k19_std[pname]))
        for mtag, (zk_al, ztk_al) in methods:
            for w_pb in (0.05, 0.10, 0.15, 0.20, 0.25):
                zu = np.where(ha_mask, (1.0 - w_pb) * zv3 + w_pb * zk_al, zv3)
                ztu = np.where(te_ha_mask, (1.0 - w_pb) * ztv3 + w_pb * ztk_al, ztv3)
                for w_eg in (0.00, 0.10, 0.15, 0.20):
                    gu = (1.0 - w_eg) * g17 + w_eg * gk if w_eg > 0 else g17
                    gtu = (1.0 - w_eg) * gt17 + w_eg * gtk if w_eg > 0 else gt17
                    reg(
                        f"B1_{pname}_{mtag}_pb{int(round(w_pb*100)):02d}_eg{int(round(w_eg*100)):02d}",
                        "B",
                        (zu, gu, ztu, gtu),
                        0.540,
                        verbose=(w_eg in (0.0, 0.15)),
                    )

    # Family B2: Clean 3-pillar has_abs=1 replacement on z17: (1-w18-w19)*z17 + w18*z_e18_v3sub + w19*z_knn19
    print("  -- Family B2: Clean 3-pillar has_abs=1 replacement on z17 --")
    for pname in ("knn19_W", "knn19_top3"):
        _, gk, _, gtk = all_k19_packs[pname]
        zko, ztko = k19_off[pname]
        for w18, w19 in ((0.12, 0.12), (0.12, 0.16), (0.10, 0.15), (0.10, 0.20), (0.15, 0.15)):
            w17_a1 = 1.0 - w18 - w19
            zu = np.where(ha_mask, w17_a1 * z17 + w18 * z_e18_v3sub + w19 * zko, z17)
            ztu = np.where(te_ha_mask, w17_a1 * zt17 + w18 * zt_e18_v3sub + w19 * ztko, zt17)
            for w_eg in (0.00, 0.10, 0.15, 0.20):
                gu = (1.0 - w_eg) * g17 + w_eg * gk if w_eg > 0 else g17
                gtu = (1.0 - w_eg) * gt17 + w_eg * gtk if w_eg > 0 else gt17
                reg(
                    f"B2_{pname}_18_{int(w18*100)}_19_{int(w19*100)}_eg{int(w_eg*100):02d}",
                    "B",
                    (zu, gu, ztu, gtu),
                    0.540,
                    verbose=(w_eg in (0.0, 0.15)),
                )

    # Family C: Dual has_abs=1 + fold-safe (mean, std) aligned has_abs=0
    print("  -- Family C: Dual has_abs=1 + nested (mean, std) aligned has_abs=0 --")
    for pname in ("knn19_W", "knn19_core4", "knn19_arctic_l_v2"):
        _, gk, _, gtk = all_k19_packs[pname]
        zko, ztko = k19_off[pname]
        zks, ztks = k19_std[pname]
        # Best w_a1 from Family B1 off on this pack
        b1_pool = [r for r in p3_rows if r["name"].startswith(f"B1_{pname}_off_")]
        best_b1 = max(b1_pool, key=lambda r: (r["smooth_t"], r["testw_nokr24"], r["fixed_t"]))
        toks = best_b1["name"].split("_")
        w_a1 = int([t for t in toks if t.startswith("pb")][0][2:]) / 100.0
        w_eg = int([t for t in toks if t.startswith("eg")][0][2:]) / 100.0
        gu = (1.0 - w_eg) * g17 + w_eg * gk if w_eg > 0 else g17
        gtu = (1.0 - w_eg) * gt17 + w_eg * gtk if w_eg > 0 else gt17
        for w_a0 in (0.05, 0.10, 0.15):
            zu = np.where(ha_mask, (1.0 - w_a1) * zv3 + w_a1 * zko, (1.0 - w_a0) * z17 + w_a0 * zks)
            ztu = np.where(te_ha_mask, (1.0 - w_a1) * ztv3 + w_a1 * ztko, (1.0 - w_a0) * zt17 + w_a0 * ztks)
            reg(
                f"C_{pname}_a1_{int(w_a1*100)}_a0_{int(w_a0*100)}_eg{int(w_eg*100):02d}",
                "C",
                (zu, gu, ztu, gtu),
                0.540,
            )

    # Family D: Threshold sensitivity (0.535, 0.540, 0.545) on Top 5 bases across A/B/C
    print("  -- Family D: Threshold sensitivity on Top 5 bases from A/B/C --")
    abc_pool = [r for r in p3_rows if r["family"] in ("A", "B", "C") and 1581 not in r["added_v3"]]
    abc_sorted = sorted(abc_pool, key=lambda r: (r["smooth_t"] + r["fixed_t"] + r["testw_nokr24"]), reverse=True)
    top5_d = []
    seen_families_d = set()
    for r in abc_sorted:
        # Ensure A, B, C representation plus top overall distinct bases up to 5
        if len(top5_d) < 5:
            if r not in top5_d:
                top5_d.append(r)
                seen_families_d.add(r["family"])
    for fam in ("A", "B", "C"):
        if fam not in seen_families_d:
            f_best = next((r for r in abc_sorted if r["family"] == fam), None)
            if f_best is not None and f_best not in top5_d:
                top5_d[-1] = f_best

    for base_r in top5_d:
        bpack, _, bfam = cand_packs[base_r["name"]]
        print(f"    Base: {base_r['name']} (Fam {bfam})")
        for thr in (0.535, 0.540, 0.545):
            if abs(thr - 0.540) < 1e-9:
                continue
            reg(f"D_{base_r['name']}@t{int(round(thr*1000))}", f"D({bfam})", bpack, thr=thr, verbose=True)

    # =====================================================================
    # PART 4: Top-15 w298_v3 (500 draws) + Forensic Diff & eg Rank-Movers
    # =====================================================================
    all_cands = [r for r in p3_rows if r["family"] != "BASE"]
    # Composite ranking across (SmoothT, FixedT, TestW_NoKR24) via average percentile/rank
    n_tot = len(all_cands)
    for metric_key in ("smooth_t", "fixed_t", "testw_nokr24"):
        ordered = sorted(all_cands, key=lambda r: r[metric_key], reverse=True)
        for rank_i, rr in enumerate(ordered):
            rr.setdefault("_rank_sum", 0)
            rr["_rank_sum"] += rank_i

    safe_cands = [r for r in all_cands if 1581 not in r["added_v3"] and r["te_sel_a0"] >= 123 and r["te_sel_a0"] <= 129]
    top15_raw = sorted(safe_cands, key=lambda r: (r["_rank_sum"], -(r["smooth_t"] + r["fixed_t"] + r["testw_nokr24"])))[:15]

    # Ensure best of A, best of B, best of C are included in Top-15 evaluation
    eval_list = list(top15_raw)
    for fam in ("A", "B", "C"):
        fb = min((r for r in safe_cands if r["family"] == fam), key=lambda r: r["_rank_sum"], default=None)
        if fb is not None and fb not in eval_list:
            eval_list.append(fb)

    print(f"\n=== PART 4: TOP-{len(eval_list)} CANDIDATES WITH 500-DRAW w298_v3 vs BASE_exp018_v3 (0.68086) ===")
    top15_rows = []
    # Re-evaluate baselines with 500 draws too
    for bnm in ("BASE_exp018_v3@540", "BASE_exp018_v4@540"):
        bpack, bthr, bfam = cand_packs[bnm]
        top15_rows.append(eval_cand(bnm, bfam, bpack, thr=bthr, n_draws=500, verbose=True))

    top15_evaluated = {}
    for rr in eval_list:
        cpack, cthr, cfam = cand_packs[rr["name"]]
        full_r = eval_cand(rr["name"], cfam, cpack, thr=cthr, n_draws=500, verbose=True)
        top15_rows.append(full_r)
        top15_evaluated[rr["name"]] = full_r

    # Select Top 5 distinct candidates (best A, best B, best C, plus top overall distinct by paper signature)
    final5 = []
    seen_names = set()
    for fam in ("A", "B", "C"):
        f_pool = [top15_evaluated[r["name"]] for r in eval_list if r["family"] == fam or r["family"] == f"D({fam})"]
        if f_pool:
            best_f = max(f_pool, key=lambda r: (r["w298_v3"], r["smooth_t"], r["testw_nokr24"], r["fixed_t"]))
            if best_f["name"] not in seen_names:
                final5.append(best_f)
                seen_names.add(best_f["name"])

    rem_pool = sorted(
        top15_evaluated.values(),
        key=lambda r: (r["w298_v3"] * 0.01 + r["smooth_t"] + r["testw_nokr24"] + r["fixed_t"]),
        reverse=True,
    )
    for rr in rem_pool:
        if len(final5) >= 5:
            break
        if rr["name"] not in seen_names:
            final5.append(rr)
            seen_names.add(rr["name"])

    te_idx = te.set_index("id")
    _, _, _, gt_w19 = all_k19_packs["knn19_W"]
    pb_knn19_w_te = _prob(k19_off["knn19_W"][1])
    g17_rank_map = pd.Series(gt17, index=te_ids).rank(ascending=False, method="min").to_dict()

    print("\n=== PART 4B: FORENSIC DIFF & `eg` RANK-MOVER AUDIT FOR TOP-5 DISTINCT CANDIDATES ===")
    forensic = []
    for r in final5:
        cpack, cthr, _ = cand_packs[r["name"]]
        _, _, zt_u, gt_u = cpack
        pbt_u = _prob(zt_u)
        sel_u = pbt_u >= cthr

        print(
            f"\n--- {r['name']} (Fam={r['family']}, thr={r['thr']:.3f}) | FixedT={r['fixed_t']:.5f} (Q={r['q']:.5f}, R={r['r']:.5f}) "
            f"| dv3={r['dv3']:+.5f} ({r['seed_wins_v3']}/3s, {r['fold_wins_v3']}/15f) | SmT={r['smooth_t']:.5f} "
            f"| N24={r['nokr24']:.5f} | TWN={r['testw_nokr24']:.5f} | AUC={r['auc']:.4f} N24A={r['nokr24_auc']:.4f} "
            f"a1={r['abs1_auc']:.4f} a0={r['abs0_auc']:.4f} lics={r['lics']:.4f} cav={r['cav']:.4f} "
            f"| wV3={r['w298_v3']*100:.1f}% | Te={r['te_sel']}/596 ({r['te_sel_a1']}+{r['te_sel_a0']}) | Sp_v3={r['sp_prio_v3']:.5f} ---"
        )
        added_det = []
        print(f"  ADDED (+{len(r['added_v3'])} vs exp018_v3):")
        for pid in r["added_v3"]:
            rt = te_idx.loc[pid]
            pv3 = float(pbtv3[te_ids == pid][0])
            pnw = float(pbt_u[te_ids == pid][0])
            pk = float(pb_knn19_w_te[te_ids == pid][0])
            ttl = str(rt["title"])[:70]
            print(f"    + id={pid:4d} | {rt['venue']:5s} {int(rt['year'])} | abs={ha_map[pid]} | v3={pv3:.4f} new={pnw:.4f} k19W={pk:.4f} | {ttl}")
            added_det.append({"id": pid, "venue": str(rt["venue"]), "year": int(rt["year"]), "has_abs": ha_map[pid], "pb_v3": round(pv3, 4), "pb_new": round(pnw, 4), "pb_knn19W": round(pk, 4), "title": ttl})

        dropped_det = []
        print(f"  DROPPED (-{len(r['dropped_v3'])} vs exp018_v3):")
        for pid in r["dropped_v3"]:
            rt = te_idx.loc[pid]
            pv3 = float(pbtv3[te_ids == pid][0])
            pnw = float(pbt_u[te_ids == pid][0])
            pk = float(pb_knn19_w_te[te_ids == pid][0])
            ttl = str(rt["title"])[:70]
            print(f"    - id={pid:4d} | {rt['venue']:5s} {int(rt['year'])} | abs={ha_map[pid]} | v3={pv3:.4f} new={pnw:.4f} k19W={pk:.4f} | {ttl}")
            dropped_det.append({"id": pid, "venue": str(rt["venue"]), "year": int(rt["year"]), "has_abs": ha_map[pid], "pb_v3": round(pv3, 4), "pb_new": round(pnw, 4), "pb_knn19W": round(pk, 4), "title": ttl})

        # eg rank movers inside selected set vs g17
        new_rank_map = pd.Series(gt_u, index=te_ids).rank(ascending=False, method="min").to_dict()
        movers = []
        for pid in te_ids[sel_u]:
            r17 = int(g17_rank_map[int(pid)])
            rnw = int(new_rank_map[int(pid)])
            delta = r17 - rnw  # + = promoted, - = demoted
            rt = te_idx.loc[int(pid)]
            movers.append((delta, int(pid), str(rt["venue"]), int(rt["year"]), r17, rnw, str(rt["title"])[:60]))

        demoted = sorted(movers, key=lambda x: x[0])[:10]
        promoted = sorted(movers, key=lambda x: x[0], reverse=True)[:10]
        print("  TOP 10 `eg` DEMOTED (selected papers, rank_new > rank_g17):")
        for dlt, pid, ven, yr, r17, rnw, ttl in demoted:
            print(f"    v id={pid:4d} | {ven:5s} {yr} | r17={r17:3d} -> rNew={rnw:3d} ({dlt:+4d}) | {ttl}")
        print("  TOP 10 `eg` PROMOTED (selected papers, rank_new < rank_g17):")
        for dlt, pid, ven, yr, r17, rnw, ttl in promoted:
            print(f"    ^ id={pid:4d} | {ven:5s} {yr} | r17={r17:3d} -> rNew={rnw:3d} ({dlt:+4d}) | {ttl}")

        forensic.append({
            "candidate": r,
            "added": added_det,
            "dropped": dropped_det,
            "top10_demoted": [{"id": x[1], "venue": x[2], "year": x[3], "rank_g17": x[4], "rank_new": x[5], "delta": x[0], "title": x[6]} for x in demoted],
            "top10_promoted": [{"id": x[1], "venue": x[2], "year": x[3], "rank_g17": x[4], "rank_new": x[5], "delta": x[0], "title": x[6]} for x in promoted],
        })

    # Clean internal temporary keys before saving JSON
    for rr in p3_rows:
        rr.pop("_rank_sum", None)

    out_json = OUT / "exp019_local_audit.json"
    out_json.write_text(
        json.dumps(
            {
                "part1_standalone": p1_rows,
                "part2_marginal_010": p2_rows,
                "part3_grid": p3_rows,
                "part4_top15_w298": top15_rows,
                "part4_forensic_top5": forensic,
            },
            indent=2,
        ),
        encoding="utf-8",
        newline="\n",
    )
    print(f"\nSaved {out_json} in {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        raise SystemExit(main())
