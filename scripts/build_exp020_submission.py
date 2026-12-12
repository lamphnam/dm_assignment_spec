"""Build and validate submissions/exp020_v1.csv (`EG5c+L8_05`: Multi-Paradigm
EXP-020 final submission combining EXP-019 anchor, 5% zero-leakage nested-offset
4B-8B linear/MLP ensemble (`llm8b_3`) on `has_abs=1` selection @ 0.540, and 6-source
`eg` ranking integrating `exp020_embed_q10_8b_iw`, `j20_qwen3_06b_lora`, and
`sem20_arctic_l_v2`).

    .venv-gpu\\Scripts\\python.exe -m scripts.build_exp020_submission
"""
from __future__ import annotations

import json
import subprocess
import sys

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
from research.exp019_audit_local import nested_offset_by_abs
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
from src.data import ROOT, load_all, sha256
from src.models import CompactQ10Residual


def main() -> int:
    tr, te = load_all(check=True)
    te_ids = te["id"].to_numpy(np.int64)
    te_idx = te.set_index("id")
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

    df20t = pd.read_csv(ROOT / "data" / "interim" / "exp020_texts.csv")
    ha_map = dict(zip(df20t["id"].astype(int), df20t["has_abs"].astype(int)))
    ha_mask = np.array([ha_map[int(i)] == 1 for i in ia], dtype=bool)
    te_ha_mask = np.array([ha_map[int(i)] == 1 for i in te_ids], dtype=bool)

    def lz(v):
        return logit(np.clip(np.asarray(v, dtype=np.float64), 1e-6, 1.0 - 1e-6))

    def ld_pkl(s: str):
        return (
            pd.read_pickle(OUT / f"{s}_oof.pkl").loc[idx],
            _align_test_dict(dict(np.load(OUT / f"test_pred_{s}.npz")), te_ids, s),
        )

    def ld_csv(s: str):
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
    e5_df, e5_te = ld_csv("j18_e5_large")
    gte_df, gte_te = ld_csv("j18_gte_large")
    sp2_df, sp2_te = ld_csv("j18_specter2")
    k19_sp2_df, k19_sp2_te = ld_csv("knn19_specter2")

    # Reconstruct exact EXP-017 / EXP-018 v3 / EXP-019 v1 baselines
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

    off_e5 = float((lz(e5_df["pb"]) - z17).mean())
    off_sp2 = float((lz(sp2_df["pb"]) - z17).mean())
    zv3 = np.where(ha_mask, 0.85 * z17 + 0.10 * (lz(e5_df["pb"]) - off_e5) + 0.05 * (lz(sp2_df["pb"]) - off_sp2), z17)
    ztv3 = np.where(te_ha_mask, 0.85 * zt17 + 0.10 * (lz(e5_te["pb"]) - off_e5) + 0.05 * (lz(sp2_te["pb"]) - off_sp2), zt17)
    gv3 = 0.90 * g17 + 0.10 * gte_df["eg"].to_numpy(float)
    gtv3 = 0.90 * gt17 + 0.10 * np.asarray(gte_te["eg"], float)

    z19, zt19 = zv3, ztv3
    g19 = 0.90 * g17 + 0.10 * k19_sp2_df["eg"].to_numpy(float)
    gt19 = 0.90 * gt17 + 0.10 * np.asarray(k19_sp2_te["eg"], float)

    # Mandatory Sanity Checks against prior submitted baselines
    old17 = pd.read_csv(ROOT / "submissions" / "exp017_v1.csv")
    oldv3 = pd.read_csv(ROOT / "submissions" / "exp018_v3.csv")
    old19 = pd.read_csv(ROOT / "submissions" / "exp019_v1.csv")
    assert np.array_equal(old17["id"].to_numpy(int), te_ids)
    assert np.array_equal(oldv3["id"].to_numpy(int), te_ids)
    assert np.array_equal(old19["id"].to_numpy(int), te_ids)

    diff17 = float(np.abs(to_priority_notie(gt17, _prob(zt17) >= 0.54, check_notie=True) - old17["priority"].to_numpy()).max())
    diffv3 = float(np.abs(to_priority_notie(gtv3, _prob(ztv3) >= 0.54, check_notie=True) - oldv3["priority"].to_numpy()).max())
    diff19 = float(np.abs(to_priority_notie(gt19, _prob(zt19) >= 0.54, check_notie=True) - old19["priority"].to_numpy()).max())
    print(f"[SANITY] exp017_v1={diff17:.2e} | exp018_v3={diffv3:.2e} | exp019_v1={diff19:.2e}", flush=True)
    assert diff17 < 1e-5 and diffv3 < 1e-5 and diff19 < 1e-5, f"Reproduction mismatch: {diff17}, {diffv3}, {diff19}"

    # Load EXP-020 models needed for locked EG5c+L8_05 formula
    l8_sem_df, l8_sem_te = ld_pkl("exp020_llm8b_sem_lr")
    l8_jnt_df, l8_jnt_te = ld_pkl("exp020_llm8b_joint_lr")
    l8_mlp_df, l8_mlp_te = ld_pkl("exp020_llm8b_mlp")
    eq20_df, eq20_te = ld_pkl("exp020_embed_q10_8b_iw")
    qw20_df, qw20_te = ld_csv("j20_qwen3_06b_lora")
    arc20_df, arc20_te = ld_csv("sem20_arctic_l_v2")

    z_l8 = (lz(l8_sem_df["pb"]) + lz(l8_jnt_df["pb"]) + lz(l8_mlp_df["pb"])) / 3.0
    zt_l8 = (lz(l8_sem_te["pb"]) + lz(l8_jnt_te["pb"]) + lz(l8_mlp_te["pb"])) / 3.0
    off_l8_oof, off_l8_te = nested_offset_by_abs(z_l8, zt_l8, z17, sa, fa, ha_mask, te_ha_mask)

    # Locked Selection & Ranking: EG5c+L8_05 @ thr = 0.540
    thr = 0.540
    z = np.where(ha_mask, 0.95 * z19 + 0.05 * off_l8_oof, z19)
    zt = np.where(te_ha_mask, 0.95 * zt19 + 0.05 * off_l8_te, zt19)
    g = (
        0.62 * g17
        + 0.07 * k19_sp2_df["eg"].to_numpy(float)
        + 0.06 * gte_df["eg"].to_numpy(float)
        + 0.12 * eq20_df["eg"].to_numpy(float)
        + 0.07 * qw20_df["eg"].to_numpy(float)
        + 0.06 * arc20_df["eg"].to_numpy(float)
    )
    gt = (
        0.62 * gt17
        + 0.07 * np.asarray(k19_sp2_te["eg"], float)
        + 0.06 * np.asarray(gte_te["eg"], float)
        + 0.12 * np.asarray(eq20_te["eg"], float)
        + 0.07 * np.asarray(qw20_te["eg"], float)
        + 0.06 * np.asarray(arc20_te["eg"], float)
    )

    pb, pbt = _prob(z), _prob(zt)
    pb19, pbt19 = _prob(z19), _prob(zt19)
    h, q, r, arr = _eval_qr_t(pb, g, sa, fa, ia, ya, thr)
    sm = _eval_smootht_shift(pb, g, sa, fa, ia, ya, shift=thr - 0.55)
    n24 = _eval_nokr24_t(pb, g, sa, fa, ia, ya, nokr24_mask, thr)
    twn = _eval_testw_nokr24_t(ia, ya, sa, fa, va, nokr24_mask, pb, g, thr)
    auc = float(roc_auc_score(yb, pb))
    n24_auc = float(roc_auc_score(yb[nokr24_mask], pb[nokr24_mask]))
    abs1_auc = float(roc_auc_score(yb[ha_mask], pb[ha_mask]))
    abs0_auc = float(roc_auc_score(yb[~ha_mask], pb[~ha_mask]))
    lics_auc = float(roc_auc_score(yb[va == "lics"], pb[va == "lics"]))
    cav_auc = float(roc_auc_score(yb[va == "cav"], pb[va == "cav"]))

    _, _, _, arr19 = _eval_qr_t(pb19, g19, sa, fa, ia, ya, 0.54)
    arr19_s = arr19.reshape(3, 5).mean(axis=1)
    sw19 = int((arr.reshape(3, 5).mean(axis=1) > arr19_s).sum())
    fw19 = int((arr > arr19).sum())
    d19 = float((arr - arr19).mean())

    dfc = E4.copy()
    dfc["pb"] = np.clip(pb + 0.01, 1e-6, 1.0 - 1e-6)
    dfc["eg"] = g
    df19_sh = E4.copy()
    df19_sh["pb"] = np.clip(pb19 + 0.01, 1e-6, 1.0 - 1e-6)
    df19_sh["eg"] = g19
    wr19_500, _ = subsample_298_win_rate(dfc, df19_sh, policy="FixedT55", n_draws=500)

    prio = to_priority_notie(gt, pbt >= thr, check_notie=True)
    sel = prio > 0
    prio19 = old19["priority"].to_numpy(float)
    sel19 = prio19 > 0
    added = sorted([int(x) for x in te_ids[sel & ~sel19]])
    dropped = sorted([int(x) for x in te_ids[~sel & sel19]])
    sel_a1 = int((sel & te_ha_mask).sum())
    sel_a0 = int((sel & ~te_ha_mask).sum())
    has1032 = bool(sel[te_ids == 1032][0])
    has1581 = bool(sel[te_ids == 1581][0])
    sp_19 = float(spearmanr(prio19, prio).statistic)
    sp_gt19 = float(spearmanr(gt19, gt).statistic)

    # Plan verification assertions
    assert abs(h - 0.63897) < 2e-5, f"Expected FixedT54 ~0.63897, got {h:.5f}"
    assert abs(sm - 0.63815) < 2e-5, f"Expected SmT ~0.63815, got {sm:.5f}"
    assert abs(n24 - 0.63695) < 2e-5, f"Expected NoKR24 ~0.63695, got {n24:.5f}"
    assert abs(twn - 0.63818) < 2e-5, f"Expected TestW_NoKR24 ~0.63818, got {twn:.5f}"
    assert int(sel.sum()) == 368 and sel_a1 == 242 and sel_a0 == 126, (
        f"Expected Te=368 (242+126), got {int(sel.sum())} ({sel_a1}+{sel_a0})"
    )
    assert added == [1701, 1963, 2400, 2420, 2501, 2709, 2814], f"Unexpected added: {added}"
    assert dropped == [1894, 2292], f"Unexpected dropped: {dropped}"
    assert (not has1032) and has1581, f"Unexpected gates: has1032={has1032}, has1581={has1581}"

    fmt_pos = [f"{v:.6f}" for v in prio[sel]]
    assert len(set(fmt_pos)) == int(sel.sum()), "Tie detected after .6f priority formatting!"

    venue_breakdown = {}
    for ven in sorted(te["venue"].astype(str).unique()):
        vm = te["venue"].astype(str).to_numpy() == ven
        venue_breakdown[ven] = {
            "total": int(vm.sum()),
            "selected": int((sel & vm).sum()),
            "selected_exp019_v1": int((sel19 & vm).sum()),
        }

    pbt_l8 = _prob(off_l8_te)
    pbt_eq20 = _prob(lz(eq20_te["pb"]))
    pbt_qw = _prob(lz(qw20_te["pb"]))
    pbt_arc = _prob(lz(arc20_te["pb"]))

    added_details = []
    for pid in added:
        m = te_ids == pid
        rrow = te_idx.loc[pid]
        added_details.append(
            {
                "id": pid,
                "venue": str(rrow["venue"]),
                "year": int(rrow["year"]),
                "has_abs": int(ha_map[pid]),
                "pb_19v1": round(float(pbt19[m][0]), 4),
                "pb_20v1": round(float(pbt[m][0]), 4),
                "pb_l8": round(float(pbt_l8[m][0]), 4),
                "pb_eq20": round(float(pbt_eq20[m][0]), 4),
                "pb_qw06": round(float(pbt_qw[m][0]), 4),
                "pb_arc": round(float(pbt_arc[m][0]), 4),
                "title": str(rrow["title"]),
            }
        )

    dropped_details = []
    for pid in dropped:
        m = te_ids == pid
        rrow = te_idx.loc[pid]
        dropped_details.append(
            {
                "id": pid,
                "venue": str(rrow["venue"]),
                "year": int(rrow["year"]),
                "has_abs": int(ha_map[pid]),
                "pb_19v1": round(float(pbt19[m][0]), 4),
                "pb_20v1": round(float(pbt[m][0]), 4),
                "pb_l8": round(float(pbt_l8[m][0]), 4),
                "pb_eq20": round(float(pbt_eq20[m][0]), 4),
                "pb_qw06": round(float(pbt_qw[m][0]), 4),
                "pb_arc": round(float(pbt_arc[m][0]), 4),
                "title": str(rrow["title"]),
            }
        )

    g19_rmap = pd.Series(gt19, index=te_ids).rank(ascending=False, method="min").to_dict()
    g20_rmap = pd.Series(gt, index=te_ids).rank(ascending=False, method="min").to_dict()
    movers = []
    for pid in te_ids[sel]:
        r19 = int(g19_rmap[int(pid)])
        r20 = int(g20_rmap[int(pid)])
        rrow = te_idx.loc[int(pid)]
        movers.append(
            {
                "id": int(pid),
                "venue": str(rrow["venue"]),
                "year": int(rrow["year"]),
                "rank_19": r19,
                "rank_20": r20,
                "delta": r19 - r20,
                "title": str(rrow["title"]),
            }
        )
    top10_promoted = sorted(movers, key=lambda x: x["delta"], reverse=True)[:10]
    top10_demoted = sorted(movers, key=lambda x: x["delta"])[:10]

    print(
        f"[exp020_v1 | EG5c+L8_05] thr={thr:.3f} | FixedT={h:.5f} (Q={q:.5f}, R={r:.5f})\n"
        f"  vs exp019_v1: d={d19:+.5f} ({sw19}/3s, {fw19}/15f) w298_500={wr19_500*100:.1f}% Sp_prio={sp_19:.5f} Sp_gt19={sp_gt19:.5f}\n"
        f"  SmT={sm:.5f} | NoKR24={n24:.5f} | TestW_NoKR24={twn:.5f} | AUC={auc:.5f} a1={abs1_auc:.5f} a0={abs0_auc:.5f} lics={lics_auc:.5f} cav={cav_auc:.5f}\n"
        f"  Te={int(sel.sum())}/596 ({sel_a1}+{sel_a0}, +{len(added)}/-{len(dropped)}, 1032={int(has1032)}, 1581={int(has1581)})",
        flush=True,
    )

    sub_p = ROOT / "submissions" / "exp020_v1.csv"
    assert not sub_p.exists(), f"{sub_p} already exists!"
    with open(sub_p, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("id,priority\n")
        for pid, val in zip(te_ids, prio):
            fh.write(f"{int(pid)},{val:.6f}\n")

    od = ROOT / "outputs" / "exp020_v1"
    od.mkdir(parents=True, exist_ok=True)
    np.savez(od / "test_predictions.npz", id=te_ids, pb=pbt, eg=gt, sel=sel.astype(np.int8))

    rc = subprocess.call(
        [sys.executable, str(ROOT / "tools" / "validate_submission.py"), str(sub_p), "--test", str(ROOT / "data" / "raw" / "Test.csv")]
    )
    assert rc == 0, f"Validator failed for {sub_p}"

    digest = sha256(sub_p)
    desc = (
        f"EXP-020 v1 (EG5c+L8_05) | 0.95*z19 + 0.05*nested_off(llm8b_3) on abs1 @ 0.540 (368/596: 242 abs1 + 126 abs0), "
        f"0.62*g17 + 0.07*k19_sp2 + 0.06*j18_gte + 0.12*eq20_8b + 0.07*qw06_lora + 0.06*sem20_arctic | "
        f"FixedT54={h:.5f} SmT={sm:.5f} TWN={twn:.5f}"
    )
    rep = {
        "name": "exp020_v1",
        "formula": "EG5c+L8_05",
        "sha256": digest,
        "thr": thr,
        "fixed_t": round(h, 5),
        "q": round(q, 5),
        "r": round(r, 5),
        "smooth_t": round(sm, 5),
        "nokr24": round(n24, 5),
        "testw_nokr24": round(twn, 5),
        "auc": round(auc, 5),
        "nokr24_auc": round(n24_auc, 5),
        "abs1_auc": round(abs1_auc, 5),
        "abs0_auc": round(abs0_auc, 5),
        "lics": round(lics_auc, 5),
        "cav": round(cav_auc, 5),
        "d19": round(d19, 5),
        "seed_wins_19v1": sw19,
        "fold_wins_19v1": fw19,
        "w298_500_19v1": round(wr19_500, 4),
        "te_sel": int(sel.sum()),
        "te_sel_a1": sel_a1,
        "te_sel_a0": sel_a0,
        "added_19v1": added,
        "dropped_19v1": dropped,
        "has1032": has1032,
        "has1581": has1581,
        "zero_ties": True,
        "sp_prio_19v1": round(sp_19, 5),
        "sp_gt_19v1": round(sp_gt19, 5),
        "venue_breakdown": venue_breakdown,
        "added_details": added_details,
        "dropped_details": dropped_details,
        "top10_eg_promoted": top10_promoted,
        "top10_eg_demoted": top10_demoted,
        "kaggle_description": desc,
    }
    rep_json = json.dumps(rep, indent=2)
    (od / "report.json").write_text(rep_json, encoding="utf-8", newline="\n")
    (OUT / "exp020_submission_report.json").write_text(rep_json, encoding="utf-8", newline="\n")
    print(f"Saved {sub_p} (sha256={digest})", flush=True)
    print(f"Saved report -> {OUT / 'exp020_submission_report.json'}", flush=True)
    print(f"Kaggle description: {desc}", flush=True)
    return 0


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        raise SystemExit(main())
