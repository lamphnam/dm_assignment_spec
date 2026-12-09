"""Bước 0 (0h GPU): Zero-Leakage Nested (mean, std) Logit Calibration by `has_abs` + Clean `eg` + `(thr_a1, thr_a0)` Audit.

    .venv-gpu\\Scripts\\python.exe -m research.exp018_step0_calib_audit

Benchmarked strictly against `exp018_v3 (0.68086)` AND `exp017_v1 (0.68027)`.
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
from research.exp018_audit_local import EXP018_ALL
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


def nested_align_by_abs(
    zm: np.ndarray,
    ztm: np.ndarray,
    z_ref: np.ndarray,
    sa: np.ndarray,
    fa: np.ndarray,
    ha: np.ndarray,
    te_ha: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Strictly zero-leakage per-fold (mean, std) alignment inside each `has_abs` group."""
    z_out = np.empty_like(zm, dtype=np.float64)
    for s in SEEDS:
        ms = sa == s
        for k in range(5):
            mt = ms & (fa != k)
            mv = ms & (fa == k)
            for grp in (True, False):
                mtr = mt & (ha == grp)
                mva = mv & (ha == grp)
                mu_m, sd_m = float(zm[mtr].mean()), max(float(zm[mtr].std()), 1e-6)
                mu_r, sd_r = float(z_ref[mtr].mean()), float(z_ref[mtr].std())
                z_out[mva] = mu_r + (zm[mva] - mu_m) * (sd_r / sd_m)

    zt_out = np.empty_like(ztm, dtype=np.float64)
    for grp in (True, False):
        mo = ha == grp
        mte = te_ha == grp
        mu_m, sd_m = float(zm[mo].mean()), max(float(zm[mo].std()), 1e-6)
        mu_r, sd_r = float(z_ref[mo].mean()), float(z_ref[mo].std())
        zt_out[mte] = mu_r + (ztm[mte] - mu_m) * (sd_r / sd_m)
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
    ha = np.array([ha_map[int(i)] == 1 for i in ia], dtype=bool)
    te_ha = np.array([ha_map[int(i)] == 1 for i in te_ids], dtype=bool)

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
    e18 = {k: ld_csv(k) for k in EXP018_ALL}

    z_e4, g_e4, zt_e4, gt_e4 = lz(E4["pb"]), E4["eg"].to_numpy(float), lz(e4_te["pb"]), np.asarray(e4_te["eg"], float)
    z_ctx3 = np.mean([lz(d["pb"]) for d, _ in ctx_old.values()], 0)
    g_ctx3 = np.mean([d["eg"].to_numpy(float) for d, _ in ctx_old.values()], 0)
    zt_ctx3 = np.mean([lz(t["pb"]) for _, t in ctx_old.values()], 0)
    gt_ctx3 = np.mean([np.asarray(t["eg"], float) for _, t in ctx_old.values()], 0)

    z_j11 = 0.4 * lz(j11_sp["pb"]) + 0.4 * lz(j11_bg["pb"]) + 0.2 * lz(j11_e5["pb"])
    g_j11 = 0.4 * j11_sp["eg"].to_numpy(float) + 0.4 * j11_bg["eg"].to_numpy(float) + 0.2 * j11_e5["eg"].to_numpy(float)
    zt_j11 = 0.4 * lz(j11_spt["pb"]) + 0.4 * lz(j11_bgt["pb"]) + 0.2 * lz(j11_e5t["pb"])
    gt_j11 = 0.4 * np.asarray(j11_spt["eg"], float) + 0.4 * np.asarray(j11_bgt["eg"], float) + 0.2 * np.asarray(j11_e5t["eg"], float)

    z13 = 0.97 * (0.25 * z_e4 + 0.32 * z_ctx3 + 0.05 * lz(sp_df["pb"]) + 0.18 * z_j11 + 0.15 * lz(eq13_df["pb"]) + 0.05 * lz(kn_df["pb"]) + 0.20 * zq) + 0.03 * lz(sl_df["pb"])
    g13 = 0.97 * (0.25 * g_e4 + 0.32 * g_ctx3 + 0.05 * sp_df["eg"].to_numpy(float) + 0.18 * g_j11 + 0.15 * eq13_df["eg"].to_numpy(float) + 0.05 * kn_df["eg"].to_numpy(float) + 0.23 * gq) + 0.03 * sl_df["eg"].to_numpy(float)
    zt13 = 0.97 * (0.25 * zt_e4 + 0.32 * zt_ctx3 + 0.05 * lz(sp_te["pb"]) + 0.18 * zt_j11 + 0.15 * lz(eq13_te["pb"]) + 0.05 * lz(kn_te["pb"]) + 0.20 * zqt) + 0.03 * lz(sl_te["pb"])
    gt13 = 0.97 * (0.25 * gt_e4 + 0.32 * gt_ctx3 + 0.05 * np.asarray(sp_te["eg"], float) + 0.18 * gt_j11 + 0.15 * np.asarray(eq13_te["eg"], float) + 0.05 * np.asarray(kn_te["eg"], float) + 0.23 * gqt) + 0.03 * np.asarray(sl_te["eg"], float)

    ws_c = {"ctx_iw_e5_large": 0.25, "ctx_iw_bge_m3": 0.25, "ctx_iw_specter2": 0.25, "ctx_iw_scibert": 0.125, "ctx_iw_bge_large": 0.125}
    g_ciw = sum(ws_c[k] * ciw[k][0]["eg"].to_numpy(float) for k in CTX_IW_ALL)
    gt_ciw = sum(ws_c[k] * np.asarray(ciw[k][1]["eg"], float) for k in CTX_IW_ALL)

    z17 = 0.85 * z13 + 0.15 * (0.65 * lz(ciw["ctx_iw_bge_m3"][0]["pb"]) + 0.35 * lz(jm3_df["pb"]))
    zt17 = 0.85 * zt13 + 0.15 * (0.65 * lz(ciw["ctx_iw_bge_m3"][1]["pb"]) + 0.35 * lz(jm3_te["pb"]))
    g16 = 0.65 * g13 + 0.35 * (0.70 * g_ciw + 0.30 * jm3_df["eg"].to_numpy(float))
    gt16 = 0.65 * gt13 + 0.35 * (0.70 * gt_ciw + 0.30 * np.asarray(jm3_te["eg"], float))
    g17 = 0.65 * g16 + 0.35 * np.mean([e17[k][0]["eg"].to_numpy(float) for k in EXP017_RICH], 0)
    gt17 = 0.65 * gt16 + 0.35 * np.mean([np.asarray(e17[k][1]["eg"], float) for k in EXP017_RICH], 0)

    # Exact exp018_v3 (0.68086)
    off_e5 = float((lz(e18["j18_e5_large"][0]["pb"]) - z17).mean())
    off_sp2 = float((lz(e18["j18_specter2"][0]["pb"]) - z17).mean())
    zv3 = np.where(ha, 0.85 * z17 + 0.10 * (lz(e18["j18_e5_large"][0]["pb"]) - off_e5) + 0.05 * (lz(e18["j18_specter2"][0]["pb"]) - off_sp2), z17)
    ztv3 = np.where(te_ha, 0.85 * zt17 + 0.10 * (lz(e18["j18_e5_large"][1]["pb"]) - off_e5) + 0.05 * (lz(e18["j18_specter2"][1]["pb"]) - off_sp2), zt17)
    gv3 = 0.90 * g17 + 0.10 * e18["j18_gte_large"][0]["eg"].to_numpy(float)
    gtv3 = 0.90 * gt17 + 0.10 * np.asarray(e18["j18_gte_large"][1]["eg"], float)

    old17 = pd.read_csv(ROOT / "submissions" / "exp017_v1.csv")
    oldv3 = pd.read_csv(ROOT / "submissions" / "exp018_v3.csv")
    assert np.array_equal(old17["id"].to_numpy(int), te_ids) and np.array_equal(oldv3["id"].to_numpy(int), te_ids)
    diff17 = float(np.abs(to_priority_notie(gt17, _prob(zt17) >= 0.54, check_notie=True) - old17["priority"].to_numpy()).max())
    diffv3 = float(np.abs(to_priority_notie(gtv3, _prob(ztv3) >= 0.54, check_notie=True) - oldv3["priority"].to_numpy()).max())
    print(f"[SANITY] exp017_v1={diff17:.2e} | exp018_v3={diffv3:.2e}", flush=True)
    assert diff17 < 1e-5 and diffv3 < 1e-5, f"Reproduction mismatch: {diff17}, {diffv3}"

    pbv3, pbtv3 = _prob(zv3), _prob(ztv3)
    priov3 = oldv3["priority"].to_numpy(float)
    selv3 = priov3 > 0
    _, _, _, arrv3 = _eval_qr_t(pbv3, gv3, sa, fa, ia, ya, 0.54)
    arrv3_s = arrv3.reshape(3, 5).mean(axis=1)
    dfv3_sh = E4.copy()
    dfv3_sh["pb"] = np.clip(pbv3 + 0.01, 1e-6, 1.0 - 1e-6)
    dfv3_sh["eg"] = gv3

    # =====================================================================
    # DIAGNOSTIC: Logit (mean, std) mismatch by has_abs
    # =====================================================================
    print("\n=== DIAGNOSTIC: LOGIT (mean, std) BY has_abs=1 / has_abs=0 ===")
    print(f"  {'Model':20s} | {'OOF a1 (mu, sd)':18s} | {'OOF a0 (mu, sd)':18s} | {'Test a1 (mu, sd)':18s} | {'Test a0 (mu, sd)':18s}")
    z_r5 = np.mean([lz(e17[k][0]["pb"]) for k in EXP017_RICH], 0)
    zt_r5 = np.mean([lz(e17[k][1]["pb"]) for k in EXP017_RICH], 0)
    diag_items = [("z17 (ref)", z17, zt17), ("EXP017_rich5", z_r5, zt_r5)] + [
        (k, lz(e18[k][0]["pb"]), lz(e18[k][1]["pb"])) for k in EXP018_ALL
    ]
    for nm, zo, zt in diag_items:
        print(
            f"  {nm:20s} | ({zo[ha].mean():+.3f}, {zo[ha].std():.3f})    | ({zo[~ha].mean():+.3f}, {zo[~ha].std():.3f})    "
            f"| ({zt[te_ha].mean():+.3f}, {zt[te_ha].std():.3f})    | ({zt[~te_ha].mean():+.3f}, {zt[~te_ha].std():.3f})"
        )

    # Pre-align EXP-018 and EXP-017_rich5 strictly zero-leakage per fold & has_abs group
    z_al, zt_al = {}, {}
    g18, gt18 = {}, {}
    for k in EXP018_ALL:
        za, zta = nested_align_by_abs(lz(e18[k][0]["pb"]), lz(e18[k][1]["pb"]), z17, sa, fa, ha, te_ha)
        z_al[k], zt_al[k] = za, zta
        g18[k] = e18[k][0]["eg"].to_numpy(float)
        gt18[k] = np.asarray(e18[k][1]["eg"], float)
    z_al["exp017_rich5"], zt_al["exp017_rich5"] = nested_align_by_abs(z_r5, zt_r5, z17, sa, fa, ha, te_ha)

    def eval_cand(cname: str, z: np.ndarray, g: np.ndarray, zt: np.ndarray, gt: np.ndarray, thr_a1: float = 0.54, thr_a0: float = 0.54, n_draws: int = 300):
        pb, pbt = _prob(z), _prob(zt)
        thr_oof = np.where(ha, thr_a1, thr_a0)
        thr_te = np.where(te_ha, thr_a1, thr_a0)
        pb_ref54 = np.clip(pb + (0.54 - thr_oof), 1e-6, 1.0 - 1e-6)
        pb_ref55 = np.clip(pb + (0.55 - thr_oof), 1e-6, 1.0 - 1e-6)
        pbt_ref54 = np.clip(pbt + (0.54 - thr_te), 1e-6, 1.0 - 1e-6)

        h, q, r, arr = _eval_qr_t(pb_ref54, g, sa, fa, ia, ya, 0.54)
        sm = _eval_smootht_shift(pb_ref54, g, sa, fa, ia, ya, shift=-0.01)
        n24 = _eval_nokr24_t(pb_ref54, g, sa, fa, ia, ya, nokr24, 0.54)
        twn = _eval_testw_nokr24_t(ia, ya, sa, fa, va, nokr24, pb_ref54, g, 0.54)
        auc = float(roc_auc_score(yb, pb))
        n24a = float(roc_auc_score(yb[nokr24], pb[nokr24]))
        lics = float(roc_auc_score(yb[va == "lics"], pb[va == "lics"]))
        cav = float(roc_auc_score(yb[va == "cav"], pb[va == "cav"]))

        swv3 = int((arr.reshape(3, 5).mean(axis=1) > arrv3_s).sum())
        fwv3 = int((arr > arrv3).sum())
        dv3 = float((arr - arrv3).mean())

        if cname == "BASE_exp018_v3@540_540":
            wrv3 = 0.500
        else:
            dfc = E4.copy()
            dfc["pb"] = pb_ref55
            dfc["eg"] = g
            wrv3, _ = subsample_298_win_rate(dfc, dfv3_sh, policy="FixedT55", n_draws=n_draws)

        prio = to_priority_notie(gt, pbt_ref54 >= 0.54, check_notie=True)
        sel = prio > 0
        added = sorted([int(x) for x in te_ids[sel & ~selv3]])
        dropped = sorted([int(x) for x in te_ids[~sel & selv3]])
        sel_a1, sel_a0 = int((sel & te_ha).sum()), int((sel & ~te_ha).sum())
        sp_prio = float(spearmanr(priov3, prio).statistic)
        has1581 = bool(sel[te_ids == 1581][0])

        row = {
            "name": cname,
            "thr_a1": thr_a1,
            "thr_a0": thr_a0,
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
            "dv3": round(dv3, 5),
            "seed_wins_v3": swv3,
            "fold_wins_v3": fwv3,
            "w298_v3": round(wrv3, 4),
            "te_sel": int(sel.sum()),
            "te_sel_a1": sel_a1,
            "te_sel_a0": sel_a0,
            "added_v3": added,
            "dropped_v3": dropped,
            "has1581": has1581,
            "sp_prio_v3": round(sp_prio, 5),
        }
        print(
            f"{cname:32s} | T={h:.5f} ({dv3:+.5f},{swv3}/3s,{fwv3:2d}/15f) Q={q:.5f} R={r:.5f} Sm={sm:.5f} "
            f"N24={n24:.5f} TWN={twn:.5f} | AUC={auc:.4f} lics={lics:.4f} | wV3={wrv3*100:4.1f}% "
            f"| Te={int(sel.sum())} ({sel_a1}+{sel_a0}, +{len(added)}/-{len(dropped)}, 1581={int(has1581)})",
            flush=True,
        )
        return row

    # =====================================================================
    # PART 1: Clean `eg` Audit on exact exp018_v3 selection (WITHOUT j18_gte_large!)
    # =====================================================================
    print("\n=== PART 1: CLEAN `eg` (RANKING Q) WITHOUT `j18_gte_large` ON EXACT exp018_v3 (363/596) ===")
    eg_specs = [
        ("BASE_exp018_v3@540_540", gv3, gtv3),
        ("EG0_pure_g17", g17, gt17),
        ("EG1_g17_10sp2", 0.90 * g17 + 0.10 * g18["j18_specter2"], 0.90 * gt17 + 0.10 * gt18["j18_specter2"]),
        ("EG2_g17_10arc", 0.90 * g17 + 0.10 * g18["j18_arctic_l_v2"], 0.90 * gt17 + 0.10 * gt18["j18_arctic_l_v2"]),
        ("EG3_g17_10e5", 0.90 * g17 + 0.10 * g18["j18_e5_large"], 0.90 * gt17 + 0.10 * gt18["j18_e5_large"]),
        ("EG4_g17_15_sp2_arc_e5", 0.85 * g17 + 0.05 * g18["j18_specter2"] + 0.05 * g18["j18_arctic_l_v2"] + 0.05 * g18["j18_e5_large"], 0.85 * gt17 + 0.05 * gt18["j18_specter2"] + 0.05 * gt18["j18_arctic_l_v2"] + 0.05 * gt18["j18_e5_large"]),
        ("EG5_g17_20_sp2_arc_e5_me5", 0.80 * g17 + 0.06 * g18["j18_specter2"] + 0.06 * g18["j18_arctic_l_v2"] + 0.04 * g18["j18_e5_large"] + 0.04 * g18["j18_me5_large"], 0.80 * gt17 + 0.06 * gt18["j18_specter2"] + 0.06 * gt18["j18_arctic_l_v2"] + 0.04 * gt18["j18_e5_large"] + 0.04 * gt18["j18_me5_large"]),
        ("EG6_g17_15_sp2_arc", 0.85 * g17 + 0.08 * g18["j18_specter2"] + 0.07 * g18["j18_arctic_l_v2"], 0.85 * gt17 + 0.08 * gt18["j18_specter2"] + 0.07 * gt18["j18_arctic_l_v2"]),
    ]
    eg_rows = []
    eg_map = {}
    for enm, go, gt in eg_specs:
        eg_rows.append(eval_cand(enm, zv3, go, ztv3, gt, 0.54, 0.54))
        eg_map[enm] = (go, gt)

    best_eg_row = max([r for r in eg_rows if r["name"] != "BASE_exp018_v3@540_540"], key=lambda r: (r["testw_nokr24"], r["smooth_t"], r["fixed_t"]))
    best_eg_name = best_eg_row["name"]
    g_best, gt_best = eg_map[best_eg_name]
    print(f"\n[BEST CLEAN EG] {best_eg_name} (Sm={best_eg_row['smooth_t']:.5f}, TWN={best_eg_row['testw_nokr24']:.5f}, wV3={best_eg_row['w298_v3']*100:.1f}%)")

    # =====================================================================
    # PART 2: Strict Nested (mean, std)-Aligned has_abs=1 `pb` Grid (has_abs=0 locked to z17)
    # =====================================================================
    print(f"\n=== PART 2: NESTED (mean, std)-ALIGNED has_abs=1 MULTI-ARCH `pb` GRID (using {best_eg_name}) ===")
    def _a1_mix(w_dict: dict[str, float]):
        w_sum = sum(w_dict.values())
        assert w_sum < 1.0 - 1e-9
        za1 = (1.0 - w_sum) * z17 + sum(w * z_al[k] for k, w in w_dict.items())
        zta1 = (1.0 - w_sum) * zt17 + sum(w * zt_al[k] for k, w in w_dict.items())
        return np.where(ha, za1, z17), np.where(te_ha, zta1, zt17)

    s_specs = [
        ("S0_v3_clean_eg", (zv3, ztv3)),
        ("S1_a1_10e5_05sp2_std", _a1_mix({"j18_e5_large": 0.10, "j18_specter2": 0.05})),
        ("S2_a1_10e5_10sp2_std", _a1_mix({"j18_e5_large": 0.10, "j18_specter2": 0.10})),
        ("S3_a1_08e5_08sp2_08arc_std", _a1_mix({"j18_e5_large": 0.08, "j18_specter2": 0.08, "j18_arctic_l_v2": 0.08})),
        ("S4_a1_10e5_10sp2_10arc_std", _a1_mix({"j18_e5_large": 0.10, "j18_specter2": 0.10, "j18_arctic_l_v2": 0.10})),
        ("S5_a1_25_j18_4m_std", _a1_mix({"j18_e5_large": 0.075, "j18_specter2": 0.075, "j18_arctic_l_v2": 0.0625, "j18_me5_large": 0.0375})),
        ("S6_a1_30_j18_5m_std", _a1_mix({"j18_e5_large": 0.075, "j18_specter2": 0.075, "j18_arctic_l_v2": 0.075, "j18_me5_large": 0.045, "j18_bge_m3": 0.03})),
        ("S7_a1_10r5_15j18_std", _a1_mix({"exp017_rich5": 0.10, "j18_e5_large": 0.06, "j18_specter2": 0.0525, "j18_arctic_l_v2": 0.0375})),
        ("S8_a1_15r5_15j18_std", _a1_mix({"exp017_rich5": 0.15, "j18_e5_large": 0.06, "j18_specter2": 0.0525, "j18_arctic_l_v2": 0.0375})),
        ("S9_a1_12r5_18j18_std", _a1_mix({"exp017_rich5": 0.12, "j18_e5_large": 0.054, "j18_specter2": 0.063, "j18_arctic_l_v2": 0.045, "j18_me5_large": 0.018})),
        ("S10_a1_15r5_20j18_std", _a1_mix({"exp017_rich5": 0.15, "j18_e5_large": 0.06, "j18_specter2": 0.07, "j18_arctic_l_v2": 0.05, "j18_me5_large": 0.02})),
    ]
    s_rows = []
    s_map = {}
    for snm, (zo, zt) in s_specs:
        s_rows.append(eval_cand(snm, zo, g_best, zt, gt_best, 0.54, 0.54))
        s_map[snm] = (zo, zt)

    # =====================================================================
    # PART 3: Separate Threshold `(thr_a1, thr_a0)` Evaluation on Top 3 + V3
    # =====================================================================
    top3_s = sorted(
        [r for r in s_rows if r["name"] != "S0_v3_clean_eg"],
        key=lambda r: (r["smooth_t"], r["testw_nokr24"], r["auc"], r["fixed_t"]),
        reverse=True,
    )[:3]
    top_names = ["S0_v3_clean_eg"] + [r["name"] for r in top3_s]
    thr_pairs = [
        (0.540, 0.540),
        (0.535, 0.540),
        (0.530, 0.540),
        (0.535, 0.545),
        (0.530, 0.545),
        (0.540, 0.545),
        (0.545, 0.545),
        (0.535, 0.550),
    ]
    print(f"\n=== PART 3: SEPARATE THRESHOLDS (thr_a1, thr_a0) ON {top_names} ===")
    thr_rows = []
    thr_pack_map = {}
    for snm in top_names:
        zo, zt = s_map[snm]
        print(f"  -- {snm} --")
        for ta1, ta0 in thr_pairs:
            tag = f"{snm.split('_')[0]}_a{int(round(ta1*1000))}_{int(round(ta0*1000))}"
            thr_rows.append(eval_cand(tag, zo, g_best, zt, gt_best, ta1, ta0))
            thr_pack_map[tag] = (zo, g_best, zt, gt_best, ta1, ta0)

    # =====================================================================
    # PART 4: Paper-level Forensic Diff vs exp018_v3 (0.68086) for Top Finalists
    # =====================================================================
    pool = [r for r in s_rows + thr_rows if r["fixed_t"] >= 0.63850 and r["smooth_t"] >= 0.63788]
    if not pool:
        pool = s_rows + thr_rows
    pool_sorted = sorted(pool, key=lambda r: (r["smooth_t"], r["testw_nokr24"], r["auc"], r["fixed_t"]), reverse=True)
    finalists = []
    seen_sigs = set()
    for r in pool_sorted:
        sig = (tuple(r["added_v3"]), tuple(r["dropped_v3"]))
        if sig in seen_sigs:
            continue
        seen_sigs.add(sig)
        finalists.append(r)
        if len(finalists) >= 4:
            break

    te_idx = te.set_index("id")
    print(f"\n=== PART 4: TEST DIFF vs exp018_v3 (0.68086) FOR TOP {len(finalists)} FINALISTS ===")
    for r in finalists:
        print(
            f"\n--- {r['name']} (ta1={r['thr_a1']:.3f}, ta0={r['thr_a0']:.3f}) | T={r['fixed_t']:.5f} ({r['dv3']:+.5f}, {r['seed_wins_v3']}/3s, {r['fold_wins_v3']}/15f) "
            f"| Sm={r['smooth_t']:.5f} | N24={r['nokr24']:.5f} | TWN={r['testw_nokr24']:.5f} | AUC={r['auc']:.4f} lics={r['lics']:.4f} "
            f"| wV3={r['w298_v3']*100:.1f}% | Te={r['te_sel']}/596 ({r['te_sel_a1']}+{r['te_sel_a0']}, +{len(r['added_v3'])}/-{len(r['dropped_v3'])}) ---"
        )
        print("  ADDED (+ vs exp018_v3):")
        for pid in r["added_v3"]:
            rt = te_idx.loc[pid]
            print(f"    + id={pid:4d} | {rt['venue']:5s} {int(rt['year'])} | abs={ha_map[pid]} | pb_v3={pbtv3[te_ids==pid][0]:.4f} | {str(rt['title'])[:80]}")
        print("  DROPPED (- vs exp018_v3):")
        for pid in r["dropped_v3"]:
            rt = te_idx.loc[pid]
            print(f"    - id={pid:4d} | {rt['venue']:5s} {int(rt['year'])} | abs={ha_map[pid]} | pb_v3={pbtv3[te_ids==pid][0]:.4f} | {str(rt['title'])[:80]}")

    out_json = OUT / "exp018_step0_calib_audit.json"
    out_json.write_text(
        json.dumps(
            {
                "best_clean_eg": best_eg_name,
                "eg_audit": eg_rows,
                "s_grid": s_rows,
                "threshold_grid": thr_rows,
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
