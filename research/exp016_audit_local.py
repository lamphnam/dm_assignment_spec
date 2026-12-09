"""Clean 15-Fold Local CV Audit for EXP-016 (`ctx_iw_*` + `joint_iw_bge_m3`).

    .venv-gpu\\Scripts\\python.exe -m research.exp016_audit_local

Strict anti-regression rules enforced:
  - NO S2-TLDR fill-in
  - NO C&S graph residual propagation
  - NO 1-level OOF `eg` stacking
  - NO negative blend weights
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
from research.exp012a_s2_tabular_cv import _venue_reweighted_t55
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
from src.metric import score_arrays
from src.models import CompactQ10Residual
from src.validation import SEEDS

warnings.filterwarnings("ignore", category=UserWarning)

CTX_IW_ALL = (
    "ctx_iw_e5_large",
    "ctx_iw_bge_large",
    "ctx_iw_specter2",
    "ctx_iw_scibert",
    "ctx_iw_bge_m3",
)


def _eval_qr_t(
    pb: np.ndarray, eg: np.ndarray, sa: np.ndarray, fa: np.ndarray, ia: np.ndarray, ya: np.ndarray, thr: float = 0.55
) -> tuple[float, float, float, np.ndarray]:
    hs, qs, rs = [], [], []
    for s in SEEDS:
        ms = sa == s
        for f in range(5):
            mv = ms & (fa == f)
            prio = to_priority_notie(eg[mv], pb[mv] >= thr)
            h, q, r = score_arrays(ia[mv], prio, ya[mv])
            hs.append(h)
            qs.append(q)
            rs.append(r)
    return float(np.mean(hs)), float(np.mean(qs)), float(np.mean(rs)), np.asarray(hs, dtype=np.float64)


def _eval_nokr24_t(
    pb: np.ndarray,
    eg: np.ndarray,
    sa: np.ndarray,
    fa: np.ndarray,
    ia: np.ndarray,
    ya: np.ndarray,
    keep_mask: np.ndarray,
    thr: float = 0.55,
) -> float:
    sc = []
    for s in SEEDS:
        ms = (sa == s) & keep_mask
        for f in range(5):
            mv = ms & (fa == f)
            prio = to_priority_notie(eg[mv], pb[mv] >= thr)
            sc.append(score_arrays(ia[mv], prio, ya[mv])[0])
    return float(np.mean(sc))


def _eval_testw_t(df_oof: pd.DataFrame, thr: float = 0.55) -> float:
    if abs(thr - 0.55) < 1e-12:
        return _venue_reweighted_t55(df_oof)
    idx_df = df_oof.index.to_frame(index=False)
    seeds_a = idx_df["seed"].to_numpy(int)
    folds_a = idx_df["fold"].to_numpy(int)
    ids_a = idx_df["id"].to_numpy(int)
    y_a = df_oof["label"].to_numpy(int)
    v_a = df_oof["venue"].astype(str).to_numpy()
    pb_a, eg_a = df_oof["pb"].to_numpy(float), df_oof["eg"].to_numpy(float)

    rng = np.random.default_rng(123)
    target_counts = {"cav": 110, "lics": 94, "kr": 76, "lpnmr": 18}
    sc_list = []
    for s in SEEDS:
        ms = seeds_a == s
        for f in range(5):
            mv = ms & (folds_a == f)
            v_f = v_a[mv]
            ids_f, y_f = ids_a[mv], y_a[mv]
            pr_f = to_priority_notie(eg_a[mv], pb_a[mv] >= thr)
            v_pos = {v: np.where(v_f == v)[0] for v in target_counts}
            for _ in range(20):
                picks = np.concatenate(
                    [rng.choice(v_pos[v], size=min(cnt, len(v_pos[v])), replace=len(v_pos[v]) < cnt) for v, cnt in target_counts.items()]
                )
                sc_list.append(score_arrays(ids_f[picks], pr_f[picks], y_f[picks])[0])
    return float(np.mean(sc_list))


def _eval_smootht_shift(pb: np.ndarray, eg: np.ndarray, sa: np.ndarray, fa: np.ndarray, ia: np.ndarray, ya: np.ndarray, shift: float = 0.0) -> float:
    return _eval_smooth_t(np.clip(pb - shift, 1e-6, 1.0 - 1e-6), eg, sa, fa, ia, ya)


def _fold_nested_rate_match(
    z_cand: np.ndarray,
    p_ref: np.ndarray,
    zt_cand: np.ndarray,
    sa: np.ndarray,
    fa: np.ndarray,
    ref_thr: float = 0.55,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Shift candidate logits per fold to match reference selection rate on mt=(sa==s)&(fa!=f) >= ref_thr."""
    z_cal = np.empty_like(z_cand)
    biases = []
    for s in SEEDS:
        ms = sa == s
        for f in range(5):
            mt = ms & (fa != f)
            mv = ms & (fa == f)
            rate_ref = float((p_ref[mt] >= ref_thr).mean())
            q_val = float(np.quantile(z_cand[mt], 1.0 - rate_ref))
            bias = logit(ref_thr) - q_val
            biases.append(bias)
            z_cal[mv] = z_cand[mv] + bias
    mean_bias = float(np.mean(biases))
    return _prob(z_cal), _prob(zt_cand + mean_bias), mean_bias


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
    nokr24_mask = np.array([not (tr_ven_map[int(i)] == "kr" and tr_yr_map[int(i)] >= 2024) for i in ia], dtype=bool)

    ha_map = dict(zip(pd.read_csv(ROOT / "data" / "interim" / "exp016_texts.csv")["id"].astype(int), pd.read_csv(ROOT / "data" / "interim" / "exp016_texts.csv")["has_abs"].astype(int)))
    ha_mask = np.array([ha_map[int(i)] == 1 for i in ia], dtype=bool)

    def lz(v):
        return logit(np.clip(np.asarray(v, dtype=np.float64), 1e-6, 1.0 - 1e-6))

    def ld_pkl(s):
        return pd.read_pickle(OUT / f"{s}_oof.pkl").loc[idx], _align_test_dict(dict(np.load(OUT / f"test_pred_{s}.npz")), te_ids, s)

    def ld_csv(s):
        return pd.read_csv(OUT / f"{s}_oof.csv").set_index(["seed", "fold", "id"]).loc[idx], _align_test_dict(dict(np.load(OUT / f"test_pred_{s}.npz")), te_ids, s)

    # Load all pillars (exact parity with build_exp015_submission.py)
    e4_te = _align_test_dict(dict(np.load(ROOT / "outputs" / "exp004_ft_ens_v1" / "test_predictions.npz")), te_ids, "E4")
    ctx_old = {k: (d, _align_test_dict(t, te_ids, k)) for k, (d, t) in discover_ctx_models(idx, E4, require_test=True, min_oof_auc=0.78).items()}
    sp_df, sp_te = discover_kaggle_abs_models(idx, require_test=True, min_auc=0.75)["exp007_abs_specter2"]
    sp_te = _align_test_dict(sp_te, te_ids, "sp2")
    kn_df, kn_te = load_local_exp007_models(idx, require_test=True)["exp007_oa_ref_knn"]
    kn_te = _align_test_dict(kn_te, te_ids, "knn")

    eq12_df, eq12_te = ld_pkl("exp012b_embed_q10_s2_iw")
    eq13_df, eq13_te = ld_pkl("exp013_embed_q10_s2_v2_iw")
    sl_df, sl_te = ld_pkl("exp012a_s2_text_lin")
    zq, gq = strict_nested_q10_residual(tr, all_meta, idf, ya)
    gqt, zqt = CompactQ10Residual(all_meta).fit(tr).predict(te)

    j11_sp, j11_spt = ld_csv("joint_pl_specter2")
    j11_bg, j11_bgt = ld_csv("joint_pl_bge_large")
    j11_e5, j11_e5t = ld_csv("joint_e5_large")
    x15_sp, x15_spt = ld_csv("xf_pl_specter2")
    x15_bg, x15_bgt = ld_csv("xf_pl_bge_large")
    x15_e5, x15_e5t = ld_csv("xf_pl_e5_large")
    x15_sc, x15_sct = ld_csv("xf_pl_scibert")

    # Load EXP-016 models
    ctx_iw = {k: ld_csv(k) for k in CTX_IW_ALL}
    jm3_df, jm3_te = ld_csv("joint_iw_bge_m3")

    # Component helpers
    def avg_comp(pairs_dict: dict[str, tuple[pd.DataFrame, dict]], weights: dict[str, float] | None = None):
        keys = list(pairs_dict.keys())
        if weights is None:
            ws = {k: 1.0 / len(keys) for k in keys}
        else:
            s_w = sum(weights[k] for k in keys)
            ws = {k: weights[k] / s_w for k in keys}
        z = sum(ws[k] * lz(pairs_dict[k][0]["pb"]) for k in keys)
        g = sum(ws[k] * pairs_dict[k][0]["eg"].to_numpy(float) for k in keys)
        zt = sum(ws[k] * lz(pairs_dict[k][1]["pb"]) for k in keys)
        gt = sum(ws[k] * np.asarray(pairs_dict[k][1]["eg"], float) for k in keys)
        return z, g, zt, gt

    z_e4, g_e4, zt_e4, gt_e4 = lz(E4["pb"]), E4["eg"].to_numpy(float), lz(e4_te["pb"]), np.asarray(e4_te["eg"], float)
    z_ctx3, g_ctx3, zt_ctx3, gt_ctx3 = avg_comp(ctx_old)
    z_sp, g_sp, zt_sp, gt_sp = lz(sp_df["pb"]), sp_df["eg"].to_numpy(float), lz(sp_te["pb"]), np.asarray(sp_te["eg"], float)
    z_kn, g_kn, zt_kn, gt_kn = lz(kn_df["pb"]), kn_df["eg"].to_numpy(float), lz(kn_te["pb"]), np.asarray(kn_te["eg"], float)
    z_eq12, g_eq12, zt_eq12, gt_eq12 = lz(eq12_df["pb"]), eq12_df["eg"].to_numpy(float), lz(eq12_te["pb"]), np.asarray(eq12_te["eg"], float)
    z_eq13, g_eq13, zt_eq13, gt_eq13 = lz(eq13_df["pb"]), eq13_df["eg"].to_numpy(float), lz(eq13_te["pb"]), np.asarray(eq13_te["eg"], float)
    z_sl, g_sl, zt_sl, gt_sl = lz(sl_df["pb"]), sl_df["eg"].to_numpy(float), lz(sl_te["pb"]), np.asarray(sl_te["eg"], float)

    # Exact baseline check: exp011_v2 and exp013_v1
    def _mix_weighted(comps_z, comps_g, z_q=zq, g_q=gq, zt_q=zqt, gt_q=gqt):
        z = 0.97 * (sum(w * v for w, (v, _, _, _) in comps_z) + 0.20 * z_q) + 0.03 * z_sl
        g = 0.97 * (sum(w * v for w, (_, v, _, _) in comps_g) + 0.23 * g_q) + 0.03 * g_sl
        zt = 0.97 * (sum(w * v for w, (_, _, v, _) in comps_z) + 0.20 * zt_q) + 0.03 * zt_sl
        gt = 0.97 * (sum(w * v for w, (_, _, _, v) in comps_g) + 0.23 * gt_q) + 0.03 * gt_sl
        return z, g, zt, gt

    j11_pack = avg_comp({"sp": (j11_sp, j11_spt), "bg": (j11_bg, j11_bgt), "e5": (j11_e5, j11_e5t)}, {"sp": 0.4, "bg": 0.4, "e5": 0.2})

    def _build_base(w_e4, w_ctx, ctx_pack, w_j, j_pack, eq_pack):
        comps = [
            (w_e4, (z_e4, g_e4, zt_e4, gt_e4)),
            (w_ctx, ctx_pack),
            (0.05, (z_sp, g_sp, zt_sp, gt_sp)),
            (w_j, j_pack),
            (0.15, eq_pack),
            (0.05, (z_kn, g_kn, zt_kn, gt_kn)),
        ]
        return _mix_weighted(comps, comps)

    z11, g11, zt11, gt11 = _build_base(0.25, 0.32, (z_ctx3, g_ctx3, zt_ctx3, gt_ctx3), 0.18, j11_pack, (z_eq12, g_eq12, zt_eq12, gt_eq12))
    z13, g13, zt13, gt13 = _build_base(0.25, 0.32, (z_ctx3, g_ctx3, zt_ctx3, gt_ctx3), 0.18, j11_pack, (z_eq13, g_eq13, zt_eq13, gt_eq13))
    pb11, pbt11 = _prob(z11), _prob(zt11)
    pb13, pbt13 = _prob(z13), _prob(zt13)

    old11 = pd.read_csv(ROOT / "submissions" / "exp011_v2.csv")
    old13 = pd.read_csv(ROOT / "submissions" / "exp013_v1.csv")
    assert np.array_equal(old11["id"].to_numpy(int), te_ids) and np.array_equal(old13["id"].to_numpy(int), te_ids)
    diff11 = float(np.abs(to_priority_notie(gt11, pbt11 >= 0.55, check_notie=True) - old11["priority"].to_numpy()).max())
    diff13 = float(np.abs(to_priority_notie(gt13, pbt13 >= 0.55, check_notie=True) - old13["priority"].to_numpy()).max())
    print(f"[SANITY] exp011_v2 max|diff|={diff11:.2e} | exp013_v1 max|diff|={diff13:.2e}", flush=True)
    assert diff11 < 1e-5 and diff13 < 1e-5, f"Reproduction mismatch: {diff11}, {diff13}"

    _, _, _, arr13 = _eval_qr_t(pb13, g13, sa, fa, ia, ya, 0.55)
    df13 = E4.copy(); df13["pb"] = pb13; df13["eg"] = g13
    prio13 = old13["priority"].to_numpy(float)
    sel13 = prio13 > 0

    def report_sub(name: str, z: np.ndarray, g: np.ndarray, zt: np.ndarray, gt: np.ndarray, thr: float = 0.55) -> dict:
        pb, pbt = _prob(z), _prob(zt)
        h, q, r, arr = _eval_qr_t(pb, g, sa, fa, ia, ya, thr)
        auc = float(roc_auc_score(yb, pb))
        abs1 = float(roc_auc_score(yb[ha_mask], pb[ha_mask]))
        lics = float(roc_auc_score(yb[va == "lics"], pb[va == "lics"]))
        cav = float(roc_auc_score(yb[va == "cav"], pb[va == "cav"]))
        dfc = E4.copy(); dfc["pb"] = pb; dfc["eg"] = g
        tw = _eval_testw_t(dfc, thr)
        nkr = _eval_nokr24_t(pb, g, sa, fa, ia, ya, nokr24_mask, thr)
        sel_te = pbt >= thr
        print(
            f"  {name:24s} | AUC={auc:.4f} (abs1={abs1:.4f}, lics={lics:.4f}, cav={cav:.4f}) "
            f"| T{int(round(thr*100))}={h:.5f} TestW={tw:.5f} NoKR24={nkr:.5f} "
            f"| oof_pb={pb.mean():.3f} te_pb={pbt.mean():.3f} Te={int(sel_te.sum())}/596"
        )
        return {"AUC": auc, "T55": h, "TestW": tw, "NoKR24": nkr, "oof_pb": float(pb.mean()), "te_pb": float(pbt.mean()), "te_sel": int(sel_te.sum())}

    # =====================================================================
    # PART 1: Sub-ensemble comparison (ctx3 old vs ctx_iw new, j11 vs j_new)
    # =====================================================================
    print("\n=== PART 1: SUB-ENSEMBLE COMPARISON ===")
    ctx_iw_4 = avg_comp({k: ctx_iw[k] for k in ("ctx_iw_e5_large", "ctx_iw_bge_large", "ctx_iw_specter2", "ctx_iw_scibert")})
    ctx_iw_all = avg_comp(ctx_iw)
    ctx_iw_top3 = avg_comp({k: ctx_iw[k] for k in ("ctx_iw_e5_large", "ctx_iw_bge_m3", "ctx_iw_specter2")})
    ctx_iw_w5 = avg_comp(
        ctx_iw,
        {"ctx_iw_e5_large": 0.25, "ctx_iw_bge_m3": 0.25, "ctx_iw_specter2": 0.25, "ctx_iw_scibert": 0.125, "ctx_iw_bge_large": 0.125},
    )

    sub_results = {}
    for sname, pack in [
        ("ctx3_old (EXP-006)", (z_ctx3, g_ctx3, zt_ctx3, gt_ctx3)),
        ("ctx_iw_4 (no bge-m3)", ctx_iw_4),
        ("ctx_iw_5 (equal all)", ctx_iw_all),
        ("ctx_iw_top3 (e5/m3/sp2)", ctx_iw_top3),
        ("ctx_iw_w5 (25/25/25/12.5)", ctx_iw_w5),
        ("j11_old (EXP-011)", j11_pack),
        ("xf_pl_e5+sp2+bg (EXP-015)", avg_comp({"e5": (x15_e5, x15_e5t), "sp": (x15_sp, x15_spt), "bg": (x15_bg, x15_bgt)})),
        ("joint_iw_bge_m3 (EXP-016)", (lz(jm3_df["pb"]), jm3_df["eg"].to_numpy(float), lz(jm3_te["pb"]), np.asarray(jm3_te["eg"], float))),
    ]:
        sub_results[sname] = report_sub(sname, *pack, thr=0.55)

    # j_new mixes (zero S2-TLDR, zero C&S, zero OOF stacking)
    j16_mix1 = avg_comp(
        {
            "j11_sp": (j11_sp, j11_spt),
            "j11_bg": (j11_bg, j11_bgt),
            "x15_e5": (x15_e5, x15_e5t),
            "x15_sp": (x15_sp, x15_spt),
            "x15_bg": (x15_bg, x15_bgt),
            "jm3": (jm3_df, jm3_te),
        },
        {"j11_sp": 0.20, "j11_bg": 0.15, "x15_e5": 0.25, "x15_sp": 0.10, "x15_bg": 0.10, "jm3": 0.20},
    )
    j16_mix2 = avg_comp(
        {
            "j11_sp": (j11_sp, j11_spt),
            "j11_bg": (j11_bg, j11_bgt),
            "j11_e5": (j11_e5, j11_e5t),
            "x15_e5": (x15_e5, x15_e5t),
            "x15_bg": (x15_bg, x15_bgt),
            "jm3": (jm3_df, jm3_te),
        },
        {"j11_sp": 0.18, "j11_bg": 0.18, "j11_e5": 0.09, "x15_e5": 0.25, "x15_bg": 0.10, "jm3": 0.20},
    )
    sub_results["j16_mix1"] = report_sub("j16_mix1", *j16_mix1, thr=0.55)
    sub_results["j16_mix2"] = report_sub("j16_mix2", *j16_mix2, thr=0.55)

    # =====================================================================
    # PART 2 & 3: Ablation Grid (Clean, Non-Negative Linear/Logit Blends)
    # =====================================================================
    eq13_pack = (z_eq13, g_eq13, zt_eq13, gt_eq13)
    eq_blend = avg_comp({"eq12": (eq12_df, eq12_te), "eq13": (eq13_df, eq13_te)})

    ctx_blend50 = tuple(0.5 * a + 0.5 * b for a, b in zip((z_ctx3, g_ctx3, zt_ctx3, gt_ctx3), ctx_iw_all))
    ctx_blend70 = tuple(0.3 * a + 0.7 * b for a, b in zip((z_ctx3, g_ctx3, zt_ctx3, gt_ctx3), ctx_iw_all))
    ctx_blend70_w5 = tuple(0.3 * a + 0.7 * b for a, b in zip((z_ctx3, g_ctx3, zt_ctx3, gt_ctx3), ctx_iw_w5))

    configs = [
        ("BASE_exp013_v1", _build_base(0.25, 0.32, (z_ctx3, g_ctx3, zt_ctx3, gt_ctx3), 0.18, j11_pack, eq13_pack)),
        ("A1_swap_ctx_iw5", _build_base(0.25, 0.32, ctx_iw_all, 0.18, j11_pack, eq13_pack)),
        ("A1b_swap_ctx_iw_w5", _build_base(0.25, 0.32, ctx_iw_w5, 0.18, j11_pack, eq13_pack)),
        ("A2_ctx_50_50", _build_base(0.25, 0.32, ctx_blend50, 0.18, j11_pack, eq13_pack)),
        ("A2b_ctx_30_70", _build_base(0.25, 0.32, ctx_blend70, 0.18, j11_pack, eq13_pack)),
        ("B1_j16m1_oldctx", _build_base(0.25, 0.32, (z_ctx3, g_ctx3, zt_ctx3, gt_ctx3), 0.18, j16_mix1, eq13_pack)),
        ("B2_ctx5_j16m1", _build_base(0.25, 0.32, ctx_iw_all, 0.18, j16_mix1, eq13_pack)),
        ("B2b_ctx70_j16m1", _build_base(0.25, 0.32, ctx_blend70, 0.18, j16_mix1, eq13_pack)),
        ("B2c_ctx70w5_j16m2", _build_base(0.25, 0.32, ctx_blend70_w5, 0.18, j16_mix2, eq13_pack)),
        ("C1_E15_ctx37_j23_w5", _build_base(0.15, 0.37, ctx_iw_w5, 0.23, j16_mix1, eq13_pack)),
        ("C1b_E15_ctx70_37_j23", _build_base(0.15, 0.37, ctx_blend70_w5, 0.23, j16_mix1, eq13_pack)),
        ("C2_E12_ctx38_j25_w5", _build_base(0.12, 0.38, ctx_iw_w5, 0.25, j16_mix1, eq13_pack)),
        ("C2b_E12_ctx70_38_j25", _build_base(0.12, 0.38, ctx_blend70_w5, 0.25, j16_mix1, eq13_pack)),
        ("C3_E10_ctx40_j25_w5", _build_base(0.10, 0.40, ctx_iw_w5, 0.25, j16_mix1, eq13_pack)),
        ("C4_E18_ctx35_j22_w5", _build_base(0.18, 0.35, ctx_iw_w5, 0.22, j16_mix1, eq13_pack)),
        ("C4b_E18_ctx70_35_j22", _build_base(0.18, 0.35, ctx_blend70_w5, 0.22, j16_mix1, eq13_pack)),
        ("C5_E15_ctx37_j23_eqm", _build_base(0.15, 0.37, ctx_iw_w5, 0.23, j16_mix1, eq_blend)),
        ("C5b_E15_ctx70_37_j23_eqm", _build_base(0.15, 0.37, ctx_blend70_w5, 0.23, j16_mix1, eq_blend)),
    ]

    print("\n=== PART 2: CLEAN ENSEMBLE ABLATION GRID (FixedT55 + AUC + TestW + NoKR24) ===")
    audit_rows = []
    cand_tensors = {}

    def eval_and_log(cname: str, z: np.ndarray, g: np.ndarray, zt: np.ndarray, gt: np.ndarray, thr: float = 0.55, w298_draws: int = 300):
        pb, pbt = _prob(z), _prob(zt)
        h, q, r, arr = _eval_qr_t(pb, g, sa, fa, ia, ya, thr)
        sm = _eval_smootht_shift(pb, g, sa, fa, ia, ya, shift=thr - 0.55)
        dfc = E4.copy(); dfc["pb"] = pb; dfc["eg"] = g
        tw = _eval_testw_t(dfc, thr)
        nkr = _eval_nokr24_t(pb, g, sa, fa, ia, ya, nokr24_mask, thr)
        auc = float(roc_auc_score(yb, pb))
        abs1 = float(roc_auc_score(yb[ha_mask], pb[ha_mask]))
        lics = float(roc_auc_score(yb[va == "lics"], pb[va == "lics"]))
        cav = float(roc_auc_score(yb[va == "cav"], pb[va == "cav"]))

        arr_s = arr.reshape(3, 5).mean(axis=1)
        arr13_s = arr13.reshape(3, 5).mean(axis=1)
        seed_wins = int((arr_s > arr13_s).sum())
        fold_wins = int((arr > arr13).sum())
        d13 = float((arr - arr13).mean())
        if cname == "BASE_exp013_v1" and abs(thr - 0.55) < 1e-12:
            wr13 = 0.500
        else:
            # Evaluate 298-win rate at matched threshold on candidate vs FixedT55 baseline
            if abs(thr - 0.55) < 1e-12:
                wr13, _ = subsample_298_win_rate(dfc, df13, policy="FixedT55", n_draws=w298_draws)
            else:
                # Shift candidate pb by (0.55 - thr) so subsample_298_win_rate's >=0.55 compares thr vs base 0.55
                dfc_sh = dfc.copy()
                dfc_sh["pb"] = np.clip(pb + (0.55 - thr), 1e-6, 1.0 - 1e-6)
                wr13, _ = subsample_298_win_rate(dfc_sh, df13, policy="FixedT55", n_draws=w298_draws)

        prio = to_priority_notie(gt, pbt >= thr, check_notie=True)
        sel = prio > 0
        added = [int(x) for x in te_ids[sel & ~sel13]]
        dropped = [int(x) for x in te_ids[~sel & sel13]]
        sp_pb = float(spearmanr(pb13, pb).statistic) if False else float(spearmanr(pbt13, pbt).statistic)
        sp_eg = float(spearmanr(gt13, gt).statistic)
        sp_all = float(spearmanr(prio13, prio).statistic)

        row = {
            "name": cname,
            "thr": thr,
            "fixed_t": round(h, 5),
            "q": round(q, 5),
            "r": round(r, 5),
            "smooth_t": round(sm, 5),
            "test_w": round(tw, 5),
            "nokr24": round(nkr, 5),
            "auc": round(auc, 5),
            "abs1": round(abs1, 5),
            "lics": round(lics, 5),
            "cav": round(cav, 5),
            "d13": round(d13, 5),
            "seed_wins": seed_wins,
            "fold_wins": fold_wins,
            "w298": round(wr13, 4),
            "sp_te_pb": round(sp_pb, 5),
            "sp_te_eg": round(sp_eg, 5),
            "sp_prio": round(sp_all, 5),
            "te_sel": int(sel.sum()),
            "added": added,
            "dropped": dropped,
        }
        print(
            f"{cname:25s} | t={thr:.2f} | T={h:.5f} ({d13:+.5f}, {seed_wins}/3s, {fold_wins:2d}/15f) "
            f"| SmT={sm:.5f} TW={tw:.5f} N24={nkr:.5f} | AUC={auc:.4f} abs1={abs1:.4f} lics={lics:.4f} "
            f"| w13={wr13*100:4.1f}% Sp={sp_pb:.4f}/{sp_eg:.4f} | Te={int(sel.sum()):3d} (+{len(added)}/-{len(dropped)})",
            flush=True,
        )
        return row, pb, pbt, g, gt, prio

    for cname, (z, g, zt, gt) in configs:
        row, pb, pbt, _, _, _ = eval_and_log(cname, z, g, zt, gt, thr=0.55)
        audit_rows.append(row)
        cand_tensors[cname] = (z, g, zt, gt)

    # =====================================================================
    # PART 3: Calibration & Threshold Sweep on Top 3 Upgraded Candidates
    # =====================================================================
    non_base = [r for r in audit_rows if r["name"] != "BASE_exp013_v1"]
    top3 = sorted(non_base, key=lambda r: (r["fixed_t"], r["test_w"], r["auc"]), reverse=True)[:3]
    top3_names = [r["name"] for r in top3]

    print(f"\n=== PART 3: THRESHOLD & RATE-MATCH CALIBRATION SWEEP (Top 3: {top3_names}) ===")
    cal_rows = []
    for cname in top3_names:
        z, g, zt, gt = cand_tensors[cname]
        for thr in (0.54, 0.55, 0.56, 0.57):
            row, _, _, _, _, _ = eval_and_log(f"{cname}@t{int(round(thr*100))}", z, g, zt, gt, thr=thr)
            cal_rows.append(row)
        # Strict fold-nested logit rate-matching to exp013_v1 selection rate
        pb_cal, pbt_cal, mean_bias = _fold_nested_rate_match(z, pb13, zt, sa, fa, ref_thr=0.55)
        row_cal, _, _, _, _, _ = eval_and_log(f"{cname}@ratematch({mean_bias:+.3f})", lz(pb_cal), g, lz(pbt_cal), gt, thr=0.55)
        row_cal["ratematch_bias"] = round(mean_bias, 5)
        cal_rows.append(row_cal)

    # =====================================================================
    # PART 4: Inspect exact Test paper changes (+/-) for cleanest finalists
    # =====================================================================
    te_idx = te.set_index("id")
    base_TW = next(r["test_w"] for r in audit_rows if r["name"] == "BASE_exp013_v1")
    base_Sm = next(r["smooth_t"] for r in audit_rows if r["name"] == "BASE_exp013_v1")
    base_N24 = next(r["nokr24"] for r in audit_rows if r["name"] == "BASE_exp013_v1")

    all_t55 = [r for r in audit_rows + cal_rows if r["name"] != "BASE_exp013_v1"]
    clean_pool = [
        r for r in all_t55
        if r["fixed_t"] >= 0.6390 and r["smooth_t"] > base_Sm and r["nokr24"] > base_N24 and r["auc"] >= 0.8280 and r["seed_wins"] == 3
    ]
    if not clean_pool:
        clean_pool = sorted(all_t55, key=lambda r: (r["fixed_t"], r["test_w"], r["auc"]), reverse=True)[:3]
    else:
        clean_pool = sorted(clean_pool, key=lambda r: (r["test_w"], r["nokr24"], r["fixed_t"]), reverse=True)[:3]

    print(f"\n=== PART 4: DETAILED TEST DIFF AUDIT FOR TOP FINALISTS ({len(clean_pool)}) ===")
    for r in clean_pool:
        base_cname = r["name"].split("@")[0]
        z, g, zt, gt = cand_tensors[base_cname]
        if "@ratematch" in r["name"]:
            _, pbt_u, _ = _fold_nested_rate_match(z, pb13, zt, sa, fa, ref_thr=0.55)
        else:
            pbt_u = _prob(zt)
        thr = r["thr"]
        print(
            f"\n--- {r['name']} | T={r['fixed_t']:.5f} ({r['d13']:+.5f}), TestW={r['test_w']:.5f} ({r['test_w']-base_TW:+.5f}), "
            f"NoKR24={r['nokr24']:.5f} ({r['nokr24']-base_N24:+.5f}), AUC={r['auc']:.4f}, Te={r['te_sel']}/596 (+{len(r['added'])}/-{len(r['dropped'])}) ---"
        )
        print("  ADDED (+):")
        for pid in r["added"]:
            row_t = te_idx.loc[pid]
            print(f"    + id={pid:4d} | {row_t['venue']:5s} {int(row_t['year'])} | pb13={pbt13[te_ids == pid][0]:.4f} -> new={pbt_u[te_ids == pid][0]:.4f} (thr={thr:.2f}) | {str(row_t['title'])[:90]}")
        print("  DROPPED (-):")
        for pid in r["dropped"]:
            row_t = te_idx.loc[pid]
            print(f"    - id={pid:4d} | {row_t['venue']:5s} {int(row_t['year'])} | pb13={pbt13[te_ids == pid][0]:.4f} -> new={pbt_u[te_ids == pid][0]:.4f} (thr={thr:.2f}) | {str(row_t['title'])[:90]}")

    out_json = OUT / "exp016_local_audit.json"
    out_json.write_text(
        json.dumps(
            {
                "sub_ensembles": sub_results,
                "ablation_t55": audit_rows,
                "calibration_sweep": cal_rows,
                "finalists": clean_pool,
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
