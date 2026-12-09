"""Clean 15-Fold Zero-Leakage Local Audit for EXP-018:
Multi-Arch Retrieval Encoders on `joint_abs_text` (FULL Abstract + `| Abs: yes/no`,
0% S2-TLDR, 0% PL, IW iclp=0.35 / kr>=2024=0.50, Snapshot 0.35*ep3 + 0.65*ep4).

    .venv-gpu\\Scripts\\python.exe -m research.exp018_audit_local

Benchmarked strictly against BOTH `exp017_v1 (0.68027)` and `exp016_v1 (0.68012)`.
Anti-regression rules enforced: 0% S2-TLDR, 0% C&S, 0% 1-level OOF stacking, 0% negative weights.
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
from research.exp017_audit_local import EXP017_ALL, EXP017_RICH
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

warnings.filterwarnings("ignore", category=UserWarning)

EXP018_CORE5 = (
    "j18_me5_large",
    "j18_arctic_l_v2",
    "j18_gte_large",
    "j18_bge_m3",
    "j18_e5_large",
)
EXP018_ALL = EXP018_CORE5 + ("j18_specter2", "j18_scibert")
EXP018_NEW4 = ("j18_me5_large", "j18_arctic_l_v2", "j18_gte_large", "j18_bge_m3")
EXP018_XLMR3 = ("j18_me5_large", "j18_arctic_l_v2", "j18_bge_m3")
EXP018_ARCH_W = {
    "j18_arctic_l_v2": 0.22,
    "j18_gte_large": 0.22,
    "j18_bge_m3": 0.16,
    "j18_me5_large": 0.16,
    "j18_e5_large": 0.14,
    "j18_specter2": 0.06,
    "j18_scibert": 0.04,
}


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

    # Load baseline pillars (exp013 -> exp016 -> exp017) + EXP-018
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
    e17 = {k: ld_csv(k) for k in EXP017_ALL}
    e18 = {k: ld_csv(k) for k in EXP018_ALL}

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

    # Exact EXP-016 v1
    zm3_2 = 0.65 * lz(ciw["ctx_iw_bge_m3"][0]["pb"]) + 0.35 * lz(jm3_df["pb"])
    ztm3_2 = 0.65 * lz(ciw["ctx_iw_bge_m3"][1]["pb"]) + 0.35 * lz(jm3_te["pb"])
    ws_c = {"ctx_iw_e5_large": 0.25, "ctx_iw_bge_m3": 0.25, "ctx_iw_specter2": 0.25, "ctx_iw_scibert": 0.125, "ctx_iw_bge_large": 0.125}
    z_ciw, g_ciw, zt_ciw, gt_ciw = avg_comp(ciw, ws_c)
    g_exp16 = 0.70 * g_ciw + 0.30 * jm3_df["eg"].to_numpy(float)
    gt_exp16 = 0.70 * gt_ciw + 0.30 * np.asarray(jm3_te["eg"], float)

    z16 = 0.85 * z13 + 0.15 * zm3_2
    zt16 = 0.85 * zt13 + 0.15 * ztm3_2
    g16 = 0.65 * g13 + 0.35 * g_exp16
    gt16 = 0.65 * gt13 + 0.35 * gt_exp16

    # Exact EXP-017 v1 (D3_eg35_rich5_pb0@54 -> Public 0.68027)
    e17_rich_eq = avg_comp({k: e17[k] for k in EXP017_RICH})
    z17, g17 = z16.copy(), 0.65 * g16 + 0.35 * e17_rich_eq[1]
    zt17, gt17 = zt16.copy(), 0.65 * gt16 + 0.35 * e17_rich_eq[3]

    pb16, pbt16 = _prob(z16), _prob(zt16)
    pb17, pbt17 = _prob(z17), _prob(zt17)

    old13 = pd.read_csv(ROOT / "submissions" / "exp013_v1.csv")
    old16 = pd.read_csv(ROOT / "submissions" / "exp016_v1.csv")
    old17 = pd.read_csv(ROOT / "submissions" / "exp017_v1.csv")
    assert np.array_equal(old13["id"].to_numpy(int), te_ids)
    assert np.array_equal(old16["id"].to_numpy(int), te_ids)
    assert np.array_equal(old17["id"].to_numpy(int), te_ids)
    diff13 = float(np.abs(to_priority_notie(gt13, _prob(zt13) >= 0.55, check_notie=True) - old13["priority"].to_numpy()).max())
    diff16 = float(np.abs(to_priority_notie(gt16, pbt16 >= 0.54, check_notie=True) - old16["priority"].to_numpy()).max())
    diff17 = float(np.abs(to_priority_notie(gt17, pbt17 >= 0.54, check_notie=True) - old17["priority"].to_numpy()).max())
    print(f"[SANITY] exp013_v1={diff13:.2e} | exp016_v1={diff16:.2e} | exp017_v1={diff17:.2e}", flush=True)
    assert diff13 < 1e-5 and diff16 < 1e-5 and diff17 < 1e-5, f"Sanity reproduction mismatch: {diff13}, {diff16}, {diff17}"

    prio17 = old17["priority"].to_numpy(float)
    sel17 = prio17 > 0
    _, _, _, arr17 = _eval_qr_t(pb17, g17, sa, fa, ia, ya, 0.54)
    arr17_s = arr17.reshape(3, 5).mean(axis=1)

    # =====================================================================
    # PART 1: Standalone, has_abs=0/1 Calibration, Sub-Ensembles & Corr
    # =====================================================================
    print("\n=== PART 1: EXP-018 STANDALONE + CALIBRATION (has_abs 1/0) + SUB-ENSEMBLES ===")
    e18_xlmr3 = avg_comp({k: e18[k] for k in EXP018_XLMR3})
    e18_new4 = avg_comp({k: e18[k] for k in EXP018_NEW4})
    e18_core5 = avg_comp({k: e18[k] for k in EXP018_CORE5})
    e18_all7 = avg_comp(e18)
    e18_w = avg_comp(e18, EXP018_ARCH_W)

    sub_rows = {}
    ref_packs = (
        [(k, (lz(e18[k][0]["pb"]), e18[k][0]["eg"].to_numpy(float), lz(e18[k][1]["pb"]), np.asarray(e18[k][1]["eg"], float))) for k in EXP018_ALL]
        + [
            ("REF_exp017_v1", (z17, g17, zt17, gt17)),
            ("REF_exp017_rich5", e17_rich_eq),
            ("REF_ctx3_0PL", (z_ctx3, g_ctx3, zt_ctx3, gt_ctx3)),
            ("REF_j11_PL", (z_j11, g_j11, zt_j11, gt_j11)),
            ("exp018_xlmr3", e18_xlmr3),
            ("exp018_new4", e18_new4),
            ("exp018_core5", e18_core5),
            ("exp018_all7", e18_all7),
            ("exp018_archW", e18_w),
        ]
    )
    for sname, pack in ref_packs:
        z, g, zt, gt = pack
        pb, pbt = _prob(z), _prob(zt)
        h55, _, _, _ = _eval_qr_t(pb, g, sa, fa, ia, ya, 0.55)
        h54, _, _, _ = _eval_qr_t(pb, g, sa, fa, ia, ya, 0.54)
        n24 = _eval_nokr24_t(pb, g, sa, fa, ia, ya, nokr24, 0.54)
        twn = _eval_testw_nokr24_t(ia, ya, sa, fa, va, nokr24, pb, g, 0.54)
        auc = float(roc_auc_score(yb, pb))
        n24a = float(roc_auc_score(yb[nokr24], pb[nokr24]))
        abs1 = float(roc_auc_score(yb[ha_mask], pb[ha_mask]))
        abs0 = float(roc_auc_score(yb[~ha_mask], pb[~ha_mask]))
        lics = float(roc_auc_score(yb[va == "lics"], pb[va == "lics"]))
        cav = float(roc_auc_score(yb[va == "cav"], pb[va == "cav"]))
        oof_a1, oof_a0 = float(pb[ha_mask].mean()), float(pb[~ha_mask].mean())
        te_a1, te_a0 = float(pbt[te_ha_mask].mean()), float(pbt[~te_ha_mask].mean())
        print(
            f"  {sname:18s} | AUC={auc:.4f} N24A={n24a:.4f} (a1={abs1:.4f} a0={abs0:.4f} lics={lics:.4f} cav={cav:.4f}) "
            f"| T55={h55:.5f} T54={h54:.5f} TWN54={twn:.5f} | pb(a1/a0) oof={oof_a1:.3f}/{oof_a0:.3f} te={te_a1:.3f}/{te_a0:.3f}"
        )
        sub_rows[sname] = {
            "auc": round(auc, 5), "n24_auc": round(n24a, 5), "abs1_auc": round(abs1, 5), "abs0_auc": round(abs0, 5),
            "lics": round(lics, 5), "cav": round(cav, 5), "t55": round(h55, 5), "t54": round(h54, 5), "twn54": round(twn, 5),
            "oof_pb_a1": round(oof_a1, 4), "oof_pb_a0": round(oof_a0, 4), "te_pb_a1": round(te_a1, 4), "te_pb_a0": round(te_a0, 4),
        }

    print("\n=== CORRELATION MATRIX (NoKR24 OOF logits) ===")
    corr_fams = {
        "E4": z_e4,
        "ctx3": z_ctx3,
        "j11": z_j11,
        "ciw_m3": lz(ciw["ctx_iw_bge_m3"][0]["pb"]),
        "17_r5": e17_rich_eq[0],
        "18_me5": lz(e18["j18_me5_large"][0]["pb"]),
        "18_arc": lz(e18["j18_arctic_l_v2"][0]["pb"]),
        "18_gte": lz(e18["j18_gte_large"][0]["pb"]),
        "18_m3": lz(e18["j18_bge_m3"][0]["pb"]),
        "18_e5": lz(e18["j18_e5_large"][0]["pb"]),
        "18_sp2": lz(e18["j18_specter2"][0]["pb"]),
        "18_sci": lz(e18["j18_scibert"][0]["pb"]),
    }
    print(pd.DataFrame({k: v[nokr24] for k, v in corr_fams.items()}).corr().round(3).to_string())

    # =====================================================================
    # PART 2: Individual +0.10 Marginal Lift on Top of exp017_v1 (0.68027)
    # =====================================================================
    print("\n=== PART 2: INDIVIDUAL +0.10 MARGINAL LIFT ON TOP OF exp017_v1 (thr=0.54) ===")
    for mode in ("eg_only", "pb+eg"):
        print(f"  -- Mode: {mode} --")
        for label, d, t in [("BASE_exp017_v1", None, None)] + [(k, e18[k][0], e18[k][1]) for k in EXP018_ALL]:
            if d is None:
                z, g, zt = z17, g17, zt17
            elif mode == "eg_only":
                z, zt = z17, zt17
                g = 0.90 * g17 + 0.10 * d["eg"].to_numpy(float)
            else:
                z = 0.90 * z17 + 0.10 * lz(d["pb"])
                g = 0.90 * g17 + 0.10 * d["eg"].to_numpy(float)
                zt = 0.90 * zt17 + 0.10 * lz(t["pb"])
            pb, pbt = _prob(z), _prob(zt)
            h, _, _, _ = _eval_qr_t(pb, g, sa, fa, ia, ya, 0.54)
            n24 = _eval_nokr24_t(pb, g, sa, fa, ia, ya, nokr24, 0.54)
            twn = _eval_testw_nokr24_t(ia, ya, sa, fa, va, nokr24, pb, g, 0.54)
            auc = float(roc_auc_score(yb, pb))
            sel = pbt >= 0.54
            print(
                f"    {label:18s} | T54={h:.5f} N24={n24:.5f} TWN={twn:.5f} | AUC={auc:.4f} "
                f"| Te={int(sel.sum())} (+{int((sel&~sel17).sum())}/-{int((~sel&sel17).sum())})"
            )

    # =====================================================================
    # PART 3: Structured Ensemble Grid vs exp017_v1 (0.68027)
    # =====================================================================
    def _mix_j11_upgrade(rep_frac: float, e18_pack, e17_eg_w: float = 0.25, e18_eg_w: float = 0.30):
        # In z13: 0.97*(... + 0.18*z_j11 + ...) -> replace rep_frac of j11 with e18_pack inside z13
        z18, g18, zt18, gt18 = e18_pack
        z_jmix = (1.0 - rep_frac) * z_j11 + rep_frac * z18
        zt_jmix = (1.0 - rep_frac) * zt_j11 + rep_frac * zt18
        g_jmix = (1.0 - rep_frac) * g_j11 + rep_frac * g18
        gt_jmix = (1.0 - rep_frac) * gt_j11 + rep_frac * gt18

        z13_u = 0.97 * (0.25 * z_e4 + 0.32 * z_ctx3 + 0.05 * lz(sp_df["pb"]) + 0.18 * z_jmix + 0.15 * lz(eq13_df["pb"]) + 0.05 * lz(kn_df["pb"]) + 0.20 * zq) + 0.03 * lz(sl_df["pb"])
        g13_u = 0.97 * (0.25 * g_e4 + 0.32 * g_ctx3 + 0.05 * sp_df["eg"].to_numpy(float) + 0.18 * g_jmix + 0.15 * eq13_df["eg"].to_numpy(float) + 0.05 * kn_df["eg"].to_numpy(float) + 0.23 * gq) + 0.03 * sl_df["eg"].to_numpy(float)
        zt13_u = 0.97 * (0.25 * zt_e4 + 0.32 * zt_ctx3 + 0.05 * lz(sp_te["pb"]) + 0.18 * zt_jmix + 0.15 * lz(eq13_te["pb"]) + 0.05 * lz(kn_te["pb"]) + 0.20 * zqt) + 0.03 * lz(sl_te["pb"])
        gt13_u = 0.97 * (0.25 * gt_e4 + 0.32 * gt_ctx3 + 0.05 * np.asarray(sp_te["eg"], float) + 0.18 * gt_jmix + 0.15 * np.asarray(eq13_te["eg"], float) + 0.05 * np.asarray(kn_te["eg"], float) + 0.23 * gqt) + 0.03 * np.asarray(sl_te["eg"], float)

        z_u = 0.85 * z13_u + 0.15 * zm3_2
        zt_u = 0.85 * zt13_u + 0.15 * ztm3_2
        g16_w = 1.0 - e17_eg_w - e18_eg_w
        g16_u = 0.65 * g13_u + 0.35 * g_exp16
        gt16_u = 0.65 * gt13_u + 0.35 * gt_exp16
        g_u = g16_w * g16_u + e17_eg_w * e17_rich_eq[1] + e18_eg_w * g18
        gt_u = g16_w * gt16_u + e17_eg_w * e17_rich_eq[3] + e18_eg_w * gt18
        return z_u, g_u, zt_u, gt_u

    def _split_abs_blend(a1: float, a0: float, e18_pack, a_eg: float, blend_eg17_3p: bool = False):
        z18, g18, zt18, gt18 = e18_pack
        z_u = np.where(ha_mask, (1.0 - a1) * z17 + a1 * z18, (1.0 - a0) * z17 + a0 * z18)
        zt_u = np.where(te_ha_mask, (1.0 - a1) * zt17 + a1 * zt18, (1.0 - a0) * zt17 + a0 * zt18)
        if blend_eg17_3p:
            # 0.45*g16 + 0.25*e17_rich5 + 0.30*e18
            w16 = 0.45
            w17 = 1.0 - w16 - a_eg
            g_u = w16 * g16 + w17 * e17_rich_eq[1] + a_eg * g18
            gt_u = w16 * gt16 + w17 * e17_rich_eq[3] + a_eg * gt18
        else:
            g_u = (1.0 - a_eg) * g17 + a_eg * g18
            gt_u = (1.0 - a_eg) * gt17 + a_eg * gt18
        return z_u, g_u, zt_u, gt_u

    def _add17(a_pb: float, a_eg: float, e18_pack):
        z18, g18, zt18, gt18 = e18_pack
        return (
            (1.0 - a_pb) * z17 + a_pb * z18,
            (1.0 - a_eg) * g17 + a_eg * g18,
            (1.0 - a_pb) * zt17 + a_pb * zt18,
            (1.0 - a_eg) * gt17 + a_eg * gt18,
        )

    configs = [
        ("BASE_exp017_v1@54", (z17, g17, zt17, gt17), 0.54),
        ("BASE_exp016_v1@54", (z16, g16, zt16, gt16), 0.54),
        # Group A: Zero-selection-risk eg-only upgrades on exact exp017_v1 (358/596)
        ("A1_eg15_core5@54", _add17(0.0, 0.15, e18_core5), 0.54),
        ("A2_eg25_core5@54", _add17(0.0, 0.25, e18_core5), 0.54),
        ("A3_eg30_core5@54", _add17(0.0, 0.30, e18_core5), 0.54),
        ("A4_eg35_core5@54", _add17(0.0, 0.35, e18_core5), 0.54),
        ("A5_eg25_archW@54", _add17(0.0, 0.25, e18_w), 0.54),
        ("A6_eg30_archW@54", _add17(0.0, 0.30, e18_w), 0.54),
        ("A7_eg35_archW@54", _add17(0.0, 0.35, e18_w), 0.54),
        ("A8_eg30_all7@54", _add17(0.0, 0.30, e18_all7), 0.54),
        ("A9_3p_16_45_17_25_18_30@54", (z17, 0.45 * g16 + 0.25 * e17_rich_eq[1] + 0.30 * e18_w[1], zt17, 0.45 * gt16 + 0.25 * e17_rich_eq[3] + 0.30 * e18_w[3]), 0.54),
        ("A10_3p_16_40_17_25_18_35@54", (z17, 0.40 * g16 + 0.25 * e17_rich_eq[1] + 0.35 * e18_w[1], zt17, 0.40 * gt16 + 0.25 * e17_rich_eq[3] + 0.35 * e18_w[3]), 0.54),
        # Group B: Replace old j11_PL pillar inside z13/g13 + 3-pillar eg
        ("B1_rep50_j11_archW@54", _mix_j11_upgrade(0.50, e18_w, 0.25, 0.30), 0.54),
        ("B2_rep75_j11_archW@54", _mix_j11_upgrade(0.75, e18_w, 0.25, 0.30), 0.54),
        ("B3_rep100_j11_archW@54", _mix_j11_upgrade(1.00, e18_w, 0.25, 0.30), 0.54),
        ("B4_rep75_j11_core5@54", _mix_j11_upgrade(0.75, e18_core5, 0.25, 0.30), 0.54),
        ("B5_rep100_j11_core5@54", _mix_j11_upgrade(1.00, e18_core5, 0.25, 0.30), 0.54),
        ("B6_rep100_j11_archW@545", _mix_j11_upgrade(1.00, e18_w, 0.25, 0.30), 0.545),
        # Group C: has_abs-split pb upgrade (zero leakage!) + multi-arch eg
        ("C1_abs1_15_abs0_00_eg30W@54", _split_abs_blend(0.15, 0.00, e18_w, 0.30), 0.54),
        ("C2_abs1_20_abs0_00_eg30W@54", _split_abs_blend(0.20, 0.00, e18_w, 0.30), 0.54),
        ("C3_abs1_25_abs0_00_eg30W@54", _split_abs_blend(0.25, 0.00, e18_w, 0.30), 0.54),
        ("C4_abs1_30_abs0_00_eg35W@54", _split_abs_blend(0.30, 0.00, e18_w, 0.35), 0.54),
        ("C5_abs1_20_abs0_05_eg30W@54", _split_abs_blend(0.20, 0.05, e18_w, 0.30), 0.54),
        ("C6_abs1_25_abs0_00_eg30C5@54", _split_abs_blend(0.25, 0.00, e18_core5, 0.30), 0.54),
        ("C7_abs1_20_abs0_00_3p30W@54", _split_abs_blend(0.20, 0.00, e18_w, 0.30, True), 0.54),
        ("C8_abs1_25_abs0_00_eg30W@545", _split_abs_blend(0.25, 0.00, e18_w, 0.30), 0.545),
        # Group D: Additive pb+eg on exp017_v1
        ("D1_pb10_eg30_archW@54", _add17(0.10, 0.30, e18_w), 0.54),
        ("D2_pb15_eg30_archW@54", _add17(0.15, 0.30, e18_w), 0.54),
        ("D3_pb20_eg35_archW@54", _add17(0.20, 0.35, e18_w), 0.54),
        ("D4_pb15_eg30_core5@54", _add17(0.15, 0.30, e18_core5), 0.54),
        ("D5_pb15_eg30_archW@545", _add17(0.15, 0.30, e18_w), 0.545),
        ("D6_pb20_eg35_archW@545", _add17(0.20, 0.35, e18_w), 0.545),
    ]

    print("\n=== PART 3: STRUCTURED ENSEMBLE GRID (benchmarked vs exp017_v1 = 0.68027) ===")
    audit_rows = []
    cand_map = {}

    def eval_cand(cname: str, pack, thr: float, n_draws: int = 300):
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

        sw17 = int((arr.reshape(3, 5).mean(axis=1) > arr17_s).sum())
        fw17 = int((arr > arr17).sum())
        d17 = float((arr - arr17).mean())

        if cname == "BASE_exp017_v1@54":
            wr17 = 0.500
        else:
            dfc = E4.copy()
            dfc["pb"] = np.clip(pb + (0.55 - thr), 1e-6, 1.0 - 1e-6)
            dfc["eg"] = g
            df17_sh = E4.copy()
            df17_sh["pb"] = np.clip(pb17 + (0.55 - 0.54), 1e-6, 1.0 - 1e-6)
            df17_sh["eg"] = g17
            wr17, _ = subsample_298_win_rate(dfc, df17_sh, policy="FixedT55", n_draws=n_draws)

        prio = to_priority_notie(gt, pbt >= thr, check_notie=True)
        sel = prio > 0
        added17 = sorted([int(x) for x in te_ids[sel & ~sel17]])
        dropped17 = sorted([int(x) for x in te_ids[~sel & sel17]])
        add_a0 = int((sel & ~sel17 & ~te_ha_mask).sum())
        drp_a0 = int((~sel & sel17 & ~te_ha_mask).sum())
        sp_pb17 = float(spearmanr(pbt17, pbt).statistic)
        sp_eg17 = float(spearmanr(gt17, gt).statistic)
        sp_all17 = float(spearmanr(prio17, prio).statistic)

        row = {
            "name": cname,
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
            "d17": round(d17, 5),
            "seed_wins_17": sw17,
            "fold_wins_17": fw17,
            "w298_17": round(wr17, 4),
            "sp_pb_17": round(sp_pb17, 5),
            "sp_eg_17": round(sp_eg17, 5),
            "sp_prio_17": round(sp_all17, 5),
            "te_sel": int(sel.sum()),
            "added_17": added17,
            "dropped_17": dropped17,
            "add_a0": add_a0,
            "drp_a0": drp_a0,
        }
        print(
            f"{cname:29s} | T={h:.5f} ({d17:+.5f},{sw17}/3s,{fw17:2d}/15f) Sm={sm:.5f} N24={n24:.5f} TWN={twn:.5f} "
            f"| AUC={auc:.4f} lics={lics:.4f} cav={cav:.4f} | w17={wr17*100:4.1f}% Sp={sp_pb17:.4f}/{sp_eg17:.4f} "
            f"| Te={int(sel.sum())} (+{len(added17)}/-{len(dropped17)}, a0:+{add_a0}/-{drp_a0})",
            flush=True,
        )
        return row

    for cname, pack, thr in configs:
        audit_rows.append(eval_cand(cname, pack, thr))
        cand_map[cname] = pack

    # Threshold sweep on best diverse non-A models (B, C, D) in 0.535..0.550
    non_base_bcd = [r for r in audit_rows if r["name"][0] in ("B", "C", "D")]
    top_bcd = sorted(non_base_bcd, key=lambda r: (r["testw_nokr24"], r["nokr24"], r["fixed_t"]), reverse=True)[:4]
    seen_base = set()
    sweep_targets = []
    for r in top_bcd:
        bt = r["name"].split("@")[0]
        if bt not in seen_base:
            seen_base.add(bt)
            sweep_targets.append(r["name"])

    print(f"\n=== THRESHOLD SWEEP ON TOP B/C/D BASES: {sweep_targets} ===")
    sweep_rows = []
    for cname in sweep_targets:
        pack = cand_map[cname]
        bt = cname.split("@")[0]
        for thr in (0.535, 0.540, 0.545, 0.550):
            if f"{bt}@{int(round(thr*1000))}" in cand_map or f"{bt}@{int(round(thr*100))}" in cand_map:
                continue
            sweep_rows.append(eval_cand(f"{bt}@t{int(round(thr*1000))}", pack, thr))

    # =====================================================================
    # PART 4: Forensic Test Diff vs exp017_v1 for Top Finalists (by group)
    # =====================================================================
    all_cands = audit_rows + sweep_rows
    base_row = next(r for r in audit_rows if r["name"] == "BASE_exp017_v1@54")

    def best_of_prefix(pref: str):
        pool = [r for r in all_cands if r["name"].startswith(pref) and 1581 not in r["added_17"] and 354 <= r["te_sel"] <= 363]
        if not pool:
            pool = [r for r in all_cands if r["name"].startswith(pref)]
        return max(pool, key=lambda r: (r["testw_nokr24"], r["nokr24"], r["fixed_t"], r["auc"]))

    finalists = []
    for pref in ("A", "B", "C", "D"):
        best_r = best_of_prefix(pref)
        if best_r not in finalists:
            finalists.append(best_r)

    te_idx = te.set_index("id")
    print(f"\n=== PART 4: TEST DIFF AUDIT vs exp017_v1 (0.68027) FOR BEST OF EACH GROUP (A/B/C/D) ===")
    for r in finalists:
        bt = r["name"].split("@")[0]
        src_key = next(k for k in cand_map if k.split("@")[0] == bt)
        _, _, zt_u, _ = cand_map[src_key]
        pbt_u = _prob(zt_u)
        print(
            f"\n--- {r['name']} | T={r['fixed_t']:.5f} ({r['d17']:+.5f}, {r['seed_wins_17']}/3s, {r['fold_wins_17']}/15f) "
            f"| N24={r['nokr24']:.5f} ({r['nokr24']-base_row['nokr24']:+.5f}) | TWN={r['testw_nokr24']:.5f} ({r['testw_nokr24']-base_row['testw_nokr24']:+.5f}) "
            f"| AUC={r['auc']:.4f} ({r['auc']-base_row['auc']:+.4f}) | w17={r['w298_17']*100:.1f}% | Te={r['te_sel']}/596 (+{len(r['added_17'])}/-{len(r['dropped_17'])}) ---"
        )
        print("  ADDED (+ vs exp017_v1):")
        for pid in r["added_17"]:
            rt = te_idx.loc[pid]
            ha_v = ha_map[pid]
            print(f"    + id={pid:4d} | {rt['venue']:5s} {int(rt['year'])} | abs={ha_v} | pb17={pbt17[te_ids==pid][0]:.4f} -> new={pbt_u[te_ids==pid][0]:.4f} (t={r['thr']:.3f}) | {str(rt['title'])[:82]}")
        print("  DROPPED (- vs exp017_v1):")
        for pid in r["dropped_17"]:
            rt = te_idx.loc[pid]
            ha_v = ha_map[pid]
            print(f"    - id={pid:4d} | {rt['venue']:5s} {int(rt['year'])} | abs={ha_v} | pb17={pbt17[te_ids==pid][0]:.4f} -> new={pbt_u[te_ids==pid][0]:.4f} (t={r['thr']:.3f}) | {str(rt['title'])[:82]}")

    out_json = OUT / "exp018_local_audit.json"
    out_json.write_text(
        json.dumps(
            {
                "standalone_and_sub": sub_rows,
                "ablation": audit_rows,
                "threshold_sweep": sweep_rows,
                "finalists": finalists,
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
