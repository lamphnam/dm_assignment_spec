"""Clean 15-Fold Zero-Leakage Local Audit for EXP-017 (Multi-Arch Retrieval + `ctx_rich_text` + 0% PL + IW).

    .venv-gpu\\Scripts\\python.exe -m research.exp017_audit_local

Benchmarked strictly against BOTH `exp013_v1 (0.67799)` and `exp016_v1 (0.68012)`.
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

EXP017_RICH = (
    "rich_hard_bge_m3",
    "rich_hard_gte_large",
    "rich_hard_arctic_l_v2",
    "rich_hard_me5_large",
    "rich_hard_qwen3_06b",
)
EXP017_ALL = EXP017_RICH + ("ctx_hard_bge_m3",)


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

    df_txt17 = pd.read_csv(ROOT / "data" / "interim" / "exp017_texts.csv")
    ha_map = dict(zip(df_txt17["id"].astype(int), df_txt17["has_abs"].astype(int)))
    ha_mask = np.array([ha_map[int(i)] == 1 for i in ia], dtype=bool)

    def lz(v):
        return logit(np.clip(np.asarray(v, dtype=np.float64), 1e-6, 1.0 - 1e-6))

    def ld_pkl(s):
        return pd.read_pickle(OUT / f"{s}_oof.pkl").loc[idx], _align_test_dict(dict(np.load(OUT / f"test_pred_{s}.npz")), te_ids, s)

    def ld_csv(s):
        return pd.read_csv(OUT / f"{s}_oof.csv").set_index(["seed", "fold", "id"]).loc[idx], _align_test_dict(dict(np.load(OUT / f"test_pred_{s}.npz")), te_ids, s)

    # Load all baseline pillars
    e4_te = _align_test_dict(dict(np.load(ROOT / "outputs" / "exp004_ft_ens_v1" / "test_predictions.npz")), te_ids, "E4")
    ctx_old = {k: (d, _align_test_dict(t, te_ids, k)) for k, (d, t) in discover_ctx_models(idx, E4, require_test=True, min_oof_auc=0.78).items()}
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

    def avg_comp(pairs_dict: dict[str, tuple[pd.DataFrame, dict]], weights: dict[str, float] | None = None):
        keys = list(pairs_dict.keys())
        ws = {k: 1.0 / len(keys) for k in keys} if weights is None else {k: weights[k] / sum(weights[x] for x in keys) for k in keys}
        z = sum(ws[k] * lz(pairs_dict[k][0]["pb"]) for k in keys)
        g = sum(ws[k] * pairs_dict[k][0]["eg"].to_numpy(float) for k in keys)
        zt = sum(ws[k] * lz(pairs_dict[k][1]["pb"]) for k in keys)
        gt = sum(ws[k] * np.asarray(pairs_dict[k][1]["eg"], float) for k in keys)
        return z, g, zt, gt

    z_e4, g_e4, zt_e4, gt_e4 = lz(E4["pb"]), E4["eg"].to_numpy(float), lz(e4_te["pb"]), np.asarray(e4_te["eg"], float)
    z_ctx3, g_ctx3, zt_ctx3, gt_ctx3 = avg_comp(ctx_old)
    z_j11, g_j11, zt_j11, gt_j11 = avg_comp({"sp": (j11_sp, j11_spt), "bg": (j11_bg, j11_bgt), "e5": (j11_e5, j11_e5t)}, {"sp": 0.4, "bg": 0.4, "e5": 0.2})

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

    pb13, pbt13 = _prob(z13), _prob(zt13)
    pb16, pbt16 = _prob(z16), _prob(zt16)

    old13 = pd.read_csv(ROOT / "submissions" / "exp013_v1.csv")
    old16 = pd.read_csv(ROOT / "submissions" / "exp016_v1.csv")
    assert np.array_equal(old13["id"].to_numpy(int), te_ids) and np.array_equal(old16["id"].to_numpy(int), te_ids)
    diff13 = float(np.abs(to_priority_notie(gt13, pbt13 >= 0.55, check_notie=True) - old13["priority"].to_numpy()).max())
    diff16 = float(np.abs(to_priority_notie(gt16, pbt16 >= 0.54, check_notie=True) - old16["priority"].to_numpy()).max())
    print(f"[SANITY] exp013_v1 max|diff|={diff13:.2e} | exp016_v1 max|diff|={diff16:.2e}", flush=True)
    assert diff13 < 1e-5 and diff16 < 1e-5, f"Reproduction mismatch: {diff13}, {diff16}"

    prio16 = old16["priority"].to_numpy(float)
    sel16 = prio16 > 0
    _, _, _, arr16 = _eval_qr_t(pb16, g16, sa, fa, ia, ya, 0.54)
    arr16_s = arr16.reshape(3, 5).mean(axis=1)
    df16 = E4.copy(); df16["pb"] = pb16; df16["eg"] = g16

    # =====================================================================
    # PART 1: Standalone, Sub-Ensembles & Correlation Matrix
    # =====================================================================
    print("\n=== PART 1: EXP-017 STANDALONE + MULTI-ARCH SUB-ENSEMBLES ===")
    e17_rich_eq = avg_comp({k: e17[k] for k in EXP017_RICH})
    e17_all_eq = avg_comp(e17)
    e17_rich_top4 = avg_comp({k: e17[k] for k in ("rich_hard_bge_m3", "rich_hard_gte_large", "rich_hard_arctic_l_v2", "rich_hard_me5_large")})
    e17_rich_w = avg_comp(
        e17,
        {
            "rich_hard_bge_m3": 0.24,
            "rich_hard_gte_large": 0.22,
            "rich_hard_arctic_l_v2": 0.20,
            "rich_hard_me5_large": 0.22,
            "rich_hard_qwen3_06b": 0.06,
            "ctx_hard_bge_m3": 0.06,
        },
    )
    e17_div_w = avg_comp(
        e17,
        {
            "rich_hard_bge_m3": 0.20,
            "rich_hard_gte_large": 0.25,
            "rich_hard_arctic_l_v2": 0.20,
            "rich_hard_me5_large": 0.25,
            "rich_hard_qwen3_06b": 0.10,
            "ctx_hard_bge_m3": 0.00,
        },
    )

    sub_rows = {}
    for sname, pack in (
        [(k, (lz(e17[k][0]["pb"]), e17[k][0]["eg"].to_numpy(float), lz(e17[k][1]["pb"]), np.asarray(e17[k][1]["eg"], float))) for k in EXP017_ALL]
        + [
            ("ctx3_old (0% PL)", (z_ctx3, g_ctx3, zt_ctx3, gt_ctx3)),
            ("ctx_iw_w5 (EXP-016)", (z_ciw, g_ciw, zt_ciw, gt_ciw)),
            ("exp017_rich_top4", e17_rich_top4),
            ("exp017_rich_5 (eq)", e17_rich_eq),
            ("exp017_all_6 (eq)", e17_all_eq),
            ("exp017_rich_w", e17_rich_w),
            ("exp017_div_w", e17_div_w),
        ]
    ):
        z, g, zt, gt = pack
        pb, pbt = _prob(z), _prob(zt)
        h55, _, _, _ = _eval_qr_t(pb, g, sa, fa, ia, ya, 0.55)
        h54, _, _, _ = _eval_qr_t(pb, g, sa, fa, ia, ya, 0.54)
        n24 = _eval_nokr24_t(pb, g, sa, fa, ia, ya, nokr24, 0.54)
        twn = _eval_testw_nokr24_t(ia, ya, sa, fa, va, nokr24, pb, g, 0.54)
        auc = float(roc_auc_score(yb, pb))
        n24_auc = float(roc_auc_score(yb[nokr24], pb[nokr24]))
        abs1 = float(roc_auc_score(yb[ha_mask], pb[ha_mask]))
        lics = float(roc_auc_score(yb[va == "lics"], pb[va == "lics"]))
        cav = float(roc_auc_score(yb[va == "cav"], pb[va == "cav"]))
        print(
            f"  {sname:22s} | AUC={auc:.4f} N24A={n24_auc:.4f} (abs1={abs1:.4f}, lics={lics:.4f}, cav={cav:.4f}) "
            f"| T55={h55:.5f} T54={h54:.5f} TWN54={twn:.5f} | oof={pb.mean():.3f} te={pbt.mean():.3f}"
        )
        sub_rows[sname] = {"auc": round(auc, 5), "n24_auc": round(n24_auc, 5), "lics": round(lics, 5), "cav": round(cav, 5), "t55": round(h55, 5), "t54": round(h54, 5), "twn54": round(twn, 5)}

    print("\n=== CORRELATION MATRIX (NoKR24 OOF logits: 0% PL vs PL vs New Architectures) ===")
    corr_fams = {
        "E4": z_e4,
        "ctx3_0PL": z_ctx3,
        "j11_PL": z_j11,
        "eq13": lz(eq13_df["pb"]),
        "ciw_m3": lz(ciw["ctx_iw_bge_m3"][0]["pb"]),
        "17_m3": lz(e17["rich_hard_bge_m3"][0]["pb"]),
        "17_gte": lz(e17["rich_hard_gte_large"][0]["pb"]),
        "17_arc": lz(e17["rich_hard_arctic_l_v2"][0]["pb"]),
        "17_me5": lz(e17["rich_hard_me5_large"][0]["pb"]),
        "17_qwn": lz(e17["rich_hard_qwen3_06b"][0]["pb"]),
        "17_ctx": lz(e17["ctx_hard_bge_m3"][0]["pb"]),
    }
    C = pd.DataFrame({k: v[nokr24] for k, v in corr_fams.items()}).corr().round(3)
    print(C.to_string())

    # =====================================================================
    # PART 2: Individual +0.10 Marginal Lift on Top of exp016_v1 (0.68012)
    # =====================================================================
    print("\n=== PART 2: +0.10 MARGINAL LIFT ON TOP OF exp016_v1 (t=0.54) ===")
    for label, d, t in [("BASE_exp016_v1", None, None)] + [(k, e17[k][0], e17[k][1]) for k in EXP017_ALL]:
        if d is None:
            z, g, zt = z16, g16, zt16
        else:
            z = 0.90 * z16 + 0.10 * lz(d["pb"])
            g = 0.90 * g16 + 0.10 * d["eg"].to_numpy(float)
            zt = 0.90 * zt16 + 0.10 * lz(t["pb"])
        pb, pbt = _prob(z), _prob(zt)
        h, _, _, _ = _eval_qr_t(pb, g, sa, fa, ia, ya, 0.54)
        n24 = _eval_nokr24_t(pb, g, sa, fa, ia, ya, nokr24, 0.54)
        twn = _eval_testw_nokr24_t(ia, ya, sa, fa, va, nokr24, pb, g, 0.54)
        sm = _eval_smootht_shift(pb, g, sa, fa, ia, ya, shift=-0.01)
        auc = float(roc_auc_score(yb, pb))
        n24a = float(roc_auc_score(yb[nokr24], pb[nokr24]))
        lics = float(roc_auc_score(yb[va == "lics"], pb[va == "lics"]))
        cav = float(roc_auc_score(yb[va == "cav"], pb[va == "cav"]))
        sel = pbt >= 0.54
        print(
            f"  {label:22s} | T54={h:.5f} Sm={sm:.5f} N24={n24:.5f} TWN={twn:.5f} "
            f"| AUC={auc:.4f} N24A={n24a:.4f} lics={lics:.4f} cav={cav:.4f} | Te={int(sel.sum())} (+{int((sel&~sel16).sum())}/-{int((~sel&sel16).sum())})"
        )

    # =====================================================================
    # PART 3: Clean Multi-Architecture Ensemble Grid vs exp016_v1
    # =====================================================================
    def _mix13_base(w_e4, w_ctx3, w_ciw, w_17, pack_17, w_j, j_pack):
        z17, g17, zt17, gt17 = pack_17
        zj, gj, ztj, gtj = j_pack
        z = 0.97 * (w_e4 * z_e4 + w_ctx3 * z_ctx3 + w_ciw * z_ciw + w_17 * z17 + 0.05 * lz(sp_df["pb"]) + w_j * zj + 0.15 * lz(eq13_df["pb"]) + 0.05 * lz(kn_df["pb"]) + 0.20 * zq) + 0.03 * lz(sl_df["pb"])
        g = 0.97 * (w_e4 * g_e4 + w_ctx3 * g_ctx3 + w_ciw * g_ciw + w_17 * g17 + 0.05 * sp_df["eg"].to_numpy(float) + w_j * gj + 0.15 * eq13_df["eg"].to_numpy(float) + 0.05 * kn_df["eg"].to_numpy(float) + 0.23 * gq) + 0.03 * sl_df["eg"].to_numpy(float)
        zt = 0.97 * (w_e4 * zt_e4 + w_ctx3 * zt_ctx3 + w_ciw * zt_ciw + w_17 * zt17 + 0.05 * lz(sp_te["pb"]) + w_j * ztj + 0.15 * lz(eq13_te["pb"]) + 0.05 * lz(kn_te["pb"]) + 0.20 * zqt) + 0.03 * lz(sl_te["pb"])
        gt = 0.97 * (w_e4 * gt_e4 + w_ctx3 * gt_ctx3 + w_ciw * gt_ciw + w_17 * gt17 + 0.05 * np.asarray(sp_te["eg"], float) + w_j * gtj + 0.15 * np.asarray(eq13_te["eg"], float) + 0.05 * np.asarray(kn_te["eg"], float) + 0.23 * gqt) + 0.03 * np.asarray(sl_te["eg"], float)
        return z, g, zt, gt

    z_j16_m3 = 0.85 * z_j11 + 0.15 * lz(jm3_df["pb"])
    zt_j16_m3 = 0.85 * zt_j11 + 0.15 * lz(jm3_te["pb"])
    g_j16_m3 = 0.70 * g_j11 + 0.30 * jm3_df["eg"].to_numpy(float)
    gt_j16_m3 = 0.70 * gt_j11 + 0.30 * np.asarray(jm3_te["eg"], float)

    def _add16(a_pb, a_eg, pack_17):
        z17, g17, zt17, gt17 = pack_17
        return (1 - a_pb) * z16 + a_pb * z17, (1 - a_eg) * g16 + a_eg * g17, (1 - a_pb) * zt16 + a_pb * zt17, (1 - a_eg) * gt16 + a_eg * gt17

    configs = [
        ("BASE_exp016_v1@54", (z16, g16, zt16, gt16), 0.54),
        # Group A: Additive on exp016_v1
        ("A1_16+15pct_rich5@54", _add16(0.15, 0.15, e17_rich_eq), 0.54),
        ("A2_16+20pct_rich5@54", _add16(0.20, 0.20, e17_rich_eq), 0.54),
        ("A3_16+25pct_rich5@54", _add16(0.25, 0.25, e17_rich_eq), 0.54),
        ("A4_16+20pct_all6@54", _add16(0.20, 0.20, e17_all_eq), 0.54),
        ("A5_16+20pct_richW@54", _add16(0.20, 0.20, e17_rich_w), 0.54),
        ("A6_16+25pct_richW@54", _add16(0.25, 0.25, e17_rich_w), 0.54),
        ("A7_16+30pct_richW@54", _add16(0.30, 0.30, e17_rich_w), 0.54),
        ("A8_16+20pct_divW@54", _add16(0.20, 0.20, e17_div_w), 0.54),
        ("A9_16+25pct_divW@54", _add16(0.25, 0.25, e17_div_w), 0.54),
        ("A10_16_pb15_eg25_rW@54", _add16(0.15, 0.25, e17_rich_w), 0.54),
        ("A11_16_pb20_eg30_rW@54", _add16(0.20, 0.30, e17_rich_w), 0.54),
        # Group B: Core Pillar Upgrade (keep ctx3_0PL + trim E4 + add EXP-017 + keep BGE-M3)
        ("B1_E12_c24_ciw08_17_13_j18", _mix13_base(0.12, 0.24, 0.08, 0.13, e17_rich_w, 0.18, (z_j16_m3, g_j16_m3, zt_j16_m3, gt_j16_m3)), 0.54),
        ("B2_E15_c25_ciw05_17_12_j18", _mix13_base(0.15, 0.25, 0.05, 0.12, e17_rich_w, 0.18, (z_j16_m3, g_j16_m3, zt_j16_m3, gt_j16_m3)), 0.54),
        ("B3_E12_c22_ciw10_17_13_j18", _mix13_base(0.12, 0.22, 0.10, 0.13, e17_rich_w, 0.18, (z_j16_m3, g_j16_m3, zt_j16_m3, gt_j16_m3)), 0.54),
        ("B4_E10_c25_ciw08_17_14_j18", _mix13_base(0.10, 0.25, 0.08, 0.14, e17_div_w, 0.18, (z_j16_m3, g_j16_m3, zt_j16_m3, gt_j16_m3)), 0.54),
        ("B5_E15_c28_ciw00_17_14_j18", _mix13_base(0.15, 0.28, 0.00, 0.14, e17_rich_w, 0.18, (z_j16_m3, g_j16_m3, zt_j16_m3, gt_j16_m3)), 0.54),
    ]

    print("\n=== PART 3: CLEAN MULTI-ARCH ENSEMBLE GRID (benchmarked vs exp016_v1 = 0.68012) ===")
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
        lics = float(roc_auc_score(yb[va == "lics"], pb[va == "lics"]))
        cav = float(roc_auc_score(yb[va == "cav"], pb[va == "cav"]))

        sw16 = int((arr.reshape(3, 5).mean(axis=1) > arr16_s).sum())
        fw16 = int((arr > arr16).sum())
        d16 = float((arr - arr16).mean())

        if cname == "BASE_exp016_v1@54":
            wr16 = 0.500
        else:
            dfc = E4.copy(); dfc["pb"] = np.clip(pb + (0.55 - thr), 1e-6, 1.0 - 1e-6); dfc["eg"] = g
            df16_sh = E4.copy(); df16_sh["pb"] = np.clip(pb16 + (0.55 - 0.54), 1e-6, 1.0 - 1e-6); df16_sh["eg"] = g16
            wr16, _ = subsample_298_win_rate(dfc, df16_sh, policy="FixedT55", n_draws=n_draws)

        prio = to_priority_notie(gt, pbt >= thr, check_notie=True)
        sel = prio > 0
        added16 = sorted([int(x) for x in te_ids[sel & ~sel16]])
        dropped16 = sorted([int(x) for x in te_ids[~sel & sel16]])
        sp_pb16 = float(spearmanr(pbt16, pbt).statistic)
        sp_eg16 = float(spearmanr(gt16, gt).statistic)
        sp_all16 = float(spearmanr(prio16, prio).statistic)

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
            "lics": round(lics, 5),
            "cav": round(cav, 5),
            "d16": round(d16, 5),
            "seed_wins_16": sw16,
            "fold_wins_16": fw16,
            "w298_16": round(wr16, 4),
            "sp_pb_16": round(sp_pb16, 5),
            "sp_eg_16": round(sp_eg16, 5),
            "sp_prio_16": round(sp_all16, 5),
            "te_sel": int(sel.sum()),
            "added_16": added16,
            "dropped_16": dropped16,
        }
        print(
            f"{cname:28s} | T={h:.5f} ({d16:+.5f}, {sw16}/3s,{fw16:2d}/15f) Sm={sm:.5f} N24={n24:.5f} TWN={twn:.5f} "
            f"| AUC={auc:.4f} N24A={n24a:.4f} lics={lics:.4f} cav={cav:.4f} | w16={wr16*100:4.1f}% Sp={sp_pb16:.4f}/{sp_eg16:.4f} "
            f"| Te={int(sel.sum())} (+{len(added16)}/-{len(dropped16)})",
            flush=True,
        )
        return row

    for cname, pack, thr in configs:
        audit_rows.append(eval_cand(cname, pack, thr))
        cand_map[cname] = pack

    # Group C: Threshold sweep on Top 4 diverse candidates (ranked by TestW_NoKR24 + NoKR24 + AUC)
    non_base = [r for r in audit_rows if r["name"] != "BASE_exp016_v1@54"]
    top4 = sorted(non_base, key=lambda r: (r["testw_nokr24"], r["nokr24"], r["fixed_t"]), reverse=True)[:4]
    top4_names = [r["name"] for r in top4]
    print(f"\n=== GROUP C: THRESHOLD SWEEP (Top 4: {top4_names}) ===")
    sweep_rows = []
    for cname in top4_names:
        pack = cand_map[cname]
        base_tag = cname.split("@")[0]
        for thr in (0.530, 0.535, 0.540, 0.545, 0.550):
            sweep_rows.append(eval_cand(f"{base_tag}@t{int(round(thr*1000))}", pack, thr))

    # =====================================================================
    # PART 4: Detailed Test Diff vs exp016_v1 for Top 3 Finalists
    # =====================================================================
    all_cands = [r for r in audit_rows + sweep_rows if r["name"] != "BASE_exp016_v1@54"]
    base_twn = next(r["testw_nokr24"] for r in audit_rows if r["name"] == "BASE_exp016_v1@54")
    base_n24 = next(r["nokr24"] for r in audit_rows if r["name"] == "BASE_exp016_v1@54")
    base_t = next(r["fixed_t"] for r in audit_rows if r["name"] == "BASE_exp016_v1@54")
    base_auc = next(r["auc"] for r in audit_rows if r["name"] == "BASE_exp016_v1@54")

    # Select top diverse non-identical finalists (different added/dropped sets, zero 1581 Invited Talk)
    ranked = sorted(
        [r for r in all_cands if 1581 not in r["added_16"] and r["testw_nokr24"] > base_twn and r["auc"] > base_auc],
        key=lambda r: (r["testw_nokr24"], r["nokr24"], r["fixed_t"]),
        reverse=True,
    )
    if not ranked:
        ranked = sorted(all_cands, key=lambda r: (r["testw_nokr24"], r["nokr24"], r["auc"]), reverse=True)

    finalists = []
    seen_diffs = set()
    for r in ranked:
        sig = (tuple(r["added_16"]), tuple(r["dropped_16"]), r["name"].split("@")[0])
        if sig in seen_diffs:
            continue
        # prefer distinct model families or distinct diff signatures
        if (tuple(r["added_16"]), tuple(r["dropped_16"])) not in {(x[0], x[1]) for x in seen_diffs} or len(finalists) < 3:
            seen_diffs.add((tuple(r["added_16"]), tuple(r["dropped_16"])))
            finalists.append(r)
            if len(finalists) >= 4:
                break

    te_idx = te.set_index("id")
    print(f"\n=== PART 4: TEST DIFF AUDIT vs exp016_v1 (0.68012) FOR TOP FINALISTS ({len(finalists)}) ===")
    for r in finalists:
        # Resolve base pack name
        bname = r["name"].split("@")[0]
        src_key = next(k for k in cand_map if k.split("@")[0] == bname)
        _, _, zt_u, _ = cand_map[src_key]
        pbt_u = _prob(zt_u)
        print(
            f"\n--- {r['name']} | T={r['fixed_t']:.5f} ({r['fixed_t']-base_t:+.5f}, {r['seed_wins_16']}/3s) "
            f"| N24={r['nokr24']:.5f} ({r['nokr24']-base_n24:+.5f}) | TWN={r['testw_nokr24']:.5f} ({r['testw_nokr24']-base_twn:+.5f}) "
            f"| AUC={r['auc']:.4f} (+{r['auc']-base_auc:.4f}) | Te={r['te_sel']}/596 (+{len(r['added_16'])}/-{len(r['dropped_16'])}) ---"
        )
        print("  ADDED (+ vs exp016_v1):")
        for pid in r["added_16"]:
            rt = te_idx.loc[pid]
            print(f"    + id={pid:4d} | {rt['venue']:5s} {int(rt['year'])} | pb16={pbt16[te_ids==pid][0]:.4f} -> new={pbt_u[te_ids==pid][0]:.4f} (t={r['thr']:.3f}) | {str(rt['title'])[:85]}")
        print("  DROPPED (- vs exp016_v1):")
        for pid in r["dropped_16"]:
            rt = te_idx.loc[pid]
            print(f"    - id={pid:4d} | {rt['venue']:5s} {int(rt['year'])} | pb16={pbt16[te_ids==pid][0]:.4f} -> new={pbt_u[te_ids==pid][0]:.4f} (t={r['thr']:.3f}) | {str(rt['title'])[:85]}")

    out_json = OUT / "exp017_local_audit.json"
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
