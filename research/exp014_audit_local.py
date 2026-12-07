"""Zero-Leakage Local CPU Twin & Ensemble Audit for EXP-014 (`s2fill_*` vs EXP-011 & `exp011_v2`).

    .venv-gpu\\Scripts\\python.exe -m research.exp014_audit_local
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from research.ens_compare import exp004
from research.exp005_ensemble import _prob
from research.exp008_llm_emb_cv import INTERIM, _eval_split_auc, subsample_298_win_rate
from research.exp010_audit_local import eval_top_policies, fast_t55_eval
from research.exp012a_s2_tabular_cv import _venue_reweighted_t55
from research.finetune_cv import OUT, logit
from scripts.blend_exp006_local import discover_ctx_models, fit_full_embed_q10
from scripts.blend_exp007_local import (
    discover_kaggle_abs_models,
    load_local_exp007_models,
    strict_nested_q10_residual,
    to_priority_notie,
)
from scripts.build_exp011_submission import _align_test_dict, _eval_smooth_t
from src.data import ROOT, load_all
from src.models import CompactQ10Residual
from src.validation import SEEDS

PRESETS_14 = [
    "joint_specter2",
    "joint_bge_large",
    "joint_e5_large",
    "joint_pl_specter2",
    "joint_pl_bge_large",
]


def _lz(v) -> np.ndarray:
    return logit(np.clip(np.asarray(v, dtype=np.float64), 1e-6, 1.0 - 1e-6))


def _load_csv_pair(stem: str, idx: pd.MultiIndex, te_ids: np.ndarray) -> tuple[pd.DataFrame, dict]:
    df = pd.read_csv(OUT / f"{stem}_oof.csv").set_index(["seed", "fold", "id"]).loc[idx]
    td = _align_test_dict(dict(np.load(OUT / f"test_pred_{stem}.npz")), te_ids, stem)
    return df, td


def _load_pkl_pair(stem: str, idx: pd.MultiIndex, te_ids: np.ndarray) -> tuple[pd.DataFrame, dict]:
    df = pd.read_pickle(OUT / f"{stem}_oof.pkl").loc[idx]
    td = _align_test_dict(dict(np.load(OUT / f"test_pred_{stem}.npz")), te_ids, stem)
    return df, td


def _pair_to_tuple(df: pd.DataFrame, td: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    return (
        _lz(df["pb"]),
        df["eg"].to_numpy(float),
        _lz(td["pb"]),
        np.asarray(td["eg"], float),
    )


def main() -> int:
    t0 = time.time()
    tr, te = load_all(check=True)
    te_ids = te["id"].to_numpy(np.int64)
    all_meta = pd.concat(
        [tr[["id", "venue", "year", "title", "authors", "doi"]], te[["id", "venue", "year", "title", "authors", "doi"]]],
        ignore_index=True,
    )
    _, E4 = exp004()
    idx = E4.index
    idf = idx.to_frame(index=False)
    sa, fa, ia, ya = idf["seed"].to_numpy(int), idf["fold"].to_numpy(int), idf["id"].to_numpy(int), E4["label"].to_numpy(int)
    yb = (ya > 1).astype(int)

    txt08 = pd.read_csv(INTERIM / "exp008_texts.csv")
    ha_map = dict(zip(txt08["id"].to_numpy(int), txt08["has_abs"].to_numpy(int)))
    ha = np.array([ha_map[int(i)] for i in ia], dtype=int) == 1

    # Load baseline pillars + Test predictions
    e4_te = _align_test_dict(dict(np.load(ROOT / "outputs" / "exp004_ft_ens_v1" / "test_predictions.npz")), te_ids, "E4")
    p_e4 = _pair_to_tuple(E4, e4_te)

    ctx_models = discover_ctx_models(idx, E4, require_test=True, min_oof_auc=0.78)
    ctx_models = {k: (d, _align_test_dict(t, te_ids, k)) for k, (d, t) in ctx_models.items()}
    p_ctx = (
        np.mean([_lz(d["pb"]) for d, _ in ctx_models.values()], axis=0),
        np.mean([d["eg"].to_numpy(float) for d, _ in ctx_models.values()], axis=0),
        np.mean([_lz(t["pb"]) for _, t in ctx_models.values()], axis=0),
        np.mean([np.asarray(t["eg"], float) for _, t in ctx_models.values()], axis=0),
    )

    sp_df, sp_te = discover_kaggle_abs_models(idx, require_test=True, min_auc=0.75)["exp007_abs_specter2"]
    p_sp2 = _pair_to_tuple(sp_df, _align_test_dict(sp_te, te_ids, "sp2"))

    kn_df, kn_te = load_local_exp007_models(idx, require_test=True)["exp007_oa_ref_knn"]
    p_knn = _pair_to_tuple(kn_df, _align_test_dict(kn_te, te_ids, "knn"))

    eq10_df = pd.read_pickle(OUT / "exp005_embed_q10_oof.pkl").loc[idx]
    g_eq10_te, pb_eq10_te = fit_full_embed_q10(tr, te)
    p_eq10 = (_lz(eq10_df["pb"]), eq10_df["eg"].to_numpy(float), _lz(pb_eq10_te), np.asarray(g_eq10_te, float))

    p_eq12 = _pair_to_tuple(*_load_pkl_pair("exp012b_embed_q10_s2_iw", idx, te_ids))
    p_eq13 = _pair_to_tuple(*_load_pkl_pair("exp013_embed_q10_s2_v2_iw", idx, te_ids))
    p_eq12_13 = tuple(0.5 * a + 0.5 * b for a, b in zip(p_eq12, p_eq13))
    p_s2l = _pair_to_tuple(*_load_pkl_pair("exp012a_s2_text_lin", idx, te_ids))

    z_q10, g_q10 = strict_nested_q10_residual(tr, all_meta, idf, ya)
    g_q10_te, z_q10_te = CompactQ10Residual(all_meta).fit(tr).predict(te)

    # Load EXP-011 and EXP-014 twin pairs
    twin11: dict[str, tuple[pd.DataFrame, dict]] = {}
    twin14: dict[str, tuple[pd.DataFrame, dict]] = {}
    for p in PRESETS_14:
        twin11[p] = _load_csv_pair(p, idx, te_ids)
        twin14[p] = _load_csv_pair(f"s2fill_{p}", idx, te_ids)

    p11 = {k: _pair_to_tuple(*v) for k, v in twin11.items()}
    p14 = {k: _pair_to_tuple(*v) for k, v in twin14.items()}

    # Baseline EXP007_v2 and exp011_v2
    def _wsum(w_e4, w_ctx, w_sp2, w_j, p_j, w_eq, p_eq, w_knn, s2_w):
        zo = w_e4 * p_e4[0] + w_ctx * p_ctx[0] + w_sp2 * p_sp2[0] + w_j * p_j[0] + w_eq * p_eq[0] + w_knn * p_knn[0] + 0.20 * z_q10
        go = w_e4 * p_e4[1] + w_ctx * p_ctx[1] + w_sp2 * p_sp2[1] + w_j * p_j[1] + w_eq * p_eq[1] + w_knn * p_knn[1] + 0.23 * g_q10
        zt = w_e4 * p_e4[2] + w_ctx * p_ctx[2] + w_sp2 * p_sp2[2] + w_j * p_j[2] + w_eq * p_eq[2] + w_knn * p_knn[2] + 0.20 * z_q10_te
        gt = w_e4 * p_e4[3] + w_ctx * p_ctx[3] + w_sp2 * p_sp2[3] + w_j * p_j[3] + w_eq * p_eq[3] + w_knn * p_knn[3] + 0.23 * g_q10_te
        if s2_w > 0.0:
            zo = (1.0 - s2_w) * zo + s2_w * p_s2l[0]
            go = (1.0 - s2_w) * go + s2_w * p_s2l[1]
            zt = (1.0 - s2_w) * zt + s2_w * p_s2l[2]
            gt = (1.0 - s2_w) * gt + s2_w * p_s2l[3]
        return (_prob(zo), go, _prob(zt), gt)

    def _lin3(a, b, c, wa=0.40, wb=0.40, wc=0.20):
        return tuple(wa * x + wb * y + wc * z for x, y, z in zip(a, b, c))

    p_j3_11 = _lin3(p11["joint_pl_specter2"], p11["joint_pl_bge_large"], p11["joint_e5_large"])
    p_j3_14 = _lin3(p14["joint_pl_specter2"], p14["joint_pl_bge_large"], p14["joint_e5_large"])

    pb_007, g_007, pbt_007, gt_007 = _wsum(0.30, 0.32, 0.18, 0.00, p_j3_11, 0.15, p_eq10, 0.05, 0.00)
    pb_011v2, g_011v2, pbt_011v2, gt_011v2 = _wsum(0.25, 0.32, 0.05, 0.18, p_j3_11, 0.15, p_eq12, 0.05, 0.03)
    z_011v2 = _lz(pb_011v2)

    # Sanity check against shipped exp011_v2.csv
    shipped_11v2 = pd.read_csv(ROOT / "submissions" / "exp011_v2.csv")
    assert np.array_equal(shipped_11v2["id"].to_numpy(int), te_ids)
    prio_ref_check = to_priority_notie(gt_011v2, pbt_011v2 >= 0.55, check_notie=True)
    max_diff_11v2 = float(np.abs(prio_ref_check - shipped_11v2["priority"].to_numpy()).max())
    assert max_diff_11v2 < 1e-5, f"exp011_v2 reconstruction drift: {max_diff_11v2}"
    print(f"[SANITY] exp011_v2 test priority reconstruction max|diff|={max_diff_11v2:.2e}", flush=True)

    # -----------------------------------------------------------------------
    # TABLE 1: Head-to-Head Twin Audit (EXP-014 s2fill_* vs EXP-011 joint_*)
    # -----------------------------------------------------------------------
    print("\n=== TABLE 1: HEAD-TO-HEAD TWIN AUDIT (EXP-014 s2fill vs EXP-011 joint) ===")
    twin_rows = []
    for p in PRESETS_14:
        df11, _ = twin11[p]
        df14, _ = twin14[p]
        r11 = _eval_split_auc(df11, ha_map)
        r14 = _eval_split_auc(df14, ha_map)
        t55_11, _ = fast_t55_eval(df11["pb"].to_numpy(float), df11["eg"].to_numpy(float), sa, fa, ia, ya)
        t55_14, _ = fast_t55_eval(df14["pb"].to_numpy(float), df14["eg"].to_numpy(float), sa, fa, ia, ya)
        smt_11 = _eval_smooth_t(df11["pb"].to_numpy(float), df11["eg"].to_numpy(float), sa, fa, ia, ya)
        smt_14 = _eval_smooth_t(df14["pb"].to_numpy(float), df14["eg"].to_numpy(float), sa, fa, ia, ya)
        tw_11 = _venue_reweighted_t55(df11)
        tw_14 = _venue_reweighted_t55(df14)
        corr_twin = float(np.corrcoef(_lz(df14["pb"]), _lz(df11["pb"]))[0, 1])
        corr_11v2_11 = float(np.corrcoef(_lz(df11["pb"]), z_011v2)[0, 1])
        corr_11v2_14 = float(np.corrcoef(_lz(df14["pb"]), z_011v2)[0, 1])
        twin_rows.append({
            "preset": p,
            "exp011": {"aucs": {k: round(v, 4) for k, v in r11.items()}, "T55": round(t55_11, 5), "SmoothT": round(smt_11, 5), "TestW_T55": round(tw_11, 5), "corr_011v2": round(corr_11v2_11, 4)},
            "exp014": {"aucs": {k: round(v, 4) for k, v in r14.items()}, "T55": round(t55_14, 5), "SmoothT": round(smt_14, 5), "TestW_T55": round(tw_14, 5), "corr_011v2": round(corr_11v2_14, 4)},
            "delta_14_minus_11": {
                "auc": round(r14["all"] - r11["all"], 4),
                "has_abs_1": round(r14["has_abs_1"] - r11["has_abs_1"], 4),
                "has_abs_0": round(r14["has_abs_0"] - r11["has_abs_0"], 4),
                "T55": round(t55_14 - t55_11, 5),
                "SmoothT": round(smt_14 - smt_11, 5),
                "TestW_T55": round(tw_14 - tw_11, 5),
            },
            "corr_twin": round(corr_twin, 4),
        })
        print(
            f"  [EXP011] {p:18s} | AUC={r11['all']:.4f} (a1={r11['has_abs_1']:.4f} a0={r11['has_abs_0']:.4f}) "
            f"| cav={r11['cav']:.4f} kr={r11['kr']:.4f} lics={r11['lics']:.4f} lp={r11['lpnmr']:.4f} "
            f"| T55={t55_11:.5f} SmT={smt_11:.5f} TW={tw_11:.5f} c11v2={corr_11v2_11:.3f}"
        )
        print(
            f"  [EXP014] {p:18s} | AUC={r14['all']:.4f} (a1={r14['has_abs_1']:.4f} a0={r14['has_abs_0']:.4f}) "
            f"| cav={r14['cav']:.4f} kr={r14['kr']:.4f} lics={r14['lics']:.4f} lp={r14['lpnmr']:.4f} "
            f"| T55={t55_14:.5f} SmT={smt_14:.5f} TW={tw_14:.5f} c11v2={corr_11v2_14:.3f} | cTwin={corr_twin:.3f} "
            f"dAUC={r14['all']-r11['all']:+.4f} dA0={r14['has_abs_0']-r11['has_abs_0']:+.4f} dT55={t55_14-t55_11:+.5f}"
        )

    # -----------------------------------------------------------------------
    # TABLE 2: 15-Fold Ensemble Screen
    # -----------------------------------------------------------------------
    j_variants: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {
        "J3_14_full": p_j3_14,
        "J3_14_eq": _lin3(p14["joint_pl_specter2"], p14["joint_pl_bge_large"], p14["joint_e5_large"], 1 / 3, 1 / 3, 1 / 3),
        "J4_14_sp": tuple(
            0.35 * a + 0.35 * b + 0.20 * c + 0.10 * d
            for a, b, c, d in zip(p14["joint_pl_specter2"], p14["joint_pl_bge_large"], p14["joint_e5_large"], p14["joint_specter2"])
        ),
        "J4_14_bge": tuple(
            0.35 * a + 0.35 * b + 0.20 * c + 0.10 * d
            for a, b, c, d in zip(p14["joint_pl_specter2"], p14["joint_pl_bge_large"], p14["joint_e5_large"], p14["joint_bge_large"])
        ),
        "J3_mix25": tuple(0.75 * a + 0.25 * b for a, b in zip(p_j3_11, p_j3_14)),
        "J3_mix50": tuple(0.50 * a + 0.50 * b for a, b in zip(p_j3_11, p_j3_14)),
        "J3_mix75": tuple(0.25 * a + 0.75 * b for a, b in zip(p_j3_11, p_j3_14)),
        "J3_swap_plsp2": _lin3(p14["joint_pl_specter2"], p11["joint_pl_bge_large"], p11["joint_e5_large"]),
        "J3_swap_plbge": _lin3(p11["joint_pl_specter2"], p14["joint_pl_bge_large"], p11["joint_e5_large"]),
        "J3_swap_e5": _lin3(p11["joint_pl_specter2"], p11["joint_pl_bge_large"], p14["joint_e5_large"]),
        "J3_twin50": tuple(0.5 * a + 0.5 * b for a, b in zip(p_j3_11, p_j3_14)),  # linear equivalence check
    }
    # Explicitly compute per-backbone twin50 separately (same numerically as mix50, keep single clear key)
    j_variants.pop("J3_twin50")

    cands: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {
        "EXP007_v2": (pb_007, g_007, pbt_007, gt_007),
        "exp011_v2 (LB 0.67796)": (pb_011v2, g_011v2, pbt_011v2, gt_011v2),
    }

    eq_choices = [("eq12", p_eq12), ("eq12_13", p_eq12_13)]
    for jname, pj in j_variants.items():
        for eqk, peq in eq_choices:
            for s2w in (0.03, 0.00):
                tag = f"E25_Sp5_J18_{jname}_{eqk}_s{int(s2w*100)}"
                cands[tag] = _wsum(0.25, 0.32, 0.05, 0.18, pj, 0.15, peq, 0.05, s2w)

    for wname, (we4, wctx, wsp, wj) in [
        ("E22_Sp3_J23", (0.22, 0.32, 0.03, 0.23)),
        ("E20_Sp3_J25", (0.20, 0.32, 0.03, 0.25)),
        ("E25_Sp0_J23", (0.25, 0.32, 0.00, 0.23)),
        ("E23_Sp2_J23", (0.23, 0.32, 0.02, 0.23)),
    ]:
        for jname in ("J3_14_full", "J3_mix50", "J3_mix75", "J3_14_eq"):
            for eqk, peq in eq_choices:
                for s2w in (0.03, 0.00):
                    tag = f"{wname}_{jname}_{eqk}_s{int(s2w*100)}"
                    cands[tag] = _wsum(we4, wctx, wsp, wj, j_variants[jname], 0.15, peq, 0.05, s2w)

    _, arr_11 = fast_t55_eval(pb_011v2, g_011v2, sa, fa, ia, ya)

    def _make_df(pb_v, eg_v):
        d = E4.copy()
        d["pb"] = np.clip(pb_v, 1e-6, 1.0 - 1e-6)
        d["eg"] = eg_v
        return d

    screen = []
    for cname, (pbo, ego, _, _) in cands.items():
        cv_c, arr_c = fast_t55_eval(pbo, ego, sa, fa, ia, ya)
        sm_c = _eval_smooth_t(pbo, ego, sa, fa, ia, ya)
        tw_c = _venue_reweighted_t55(_make_df(pbo, ego))
        auc_c = float(roc_auc_score(yb, pbo))
        auc_1 = float(roc_auc_score(yb[ha], pbo[ha]))
        auc_0 = float(roc_auc_score(yb[~ha], pbo[~ha]))
        d_11 = arr_c - arr_11
        sd_11 = {str(s): round(float(d_11[s * 5 : (s + 1) * 5].mean()), 5) for s in SEEDS}
        screen.append({
            "cand": cname,
            "T55": round(cv_c, 5),
            "SmoothT": round(sm_c, 5),
            "TestW_T55": round(tw_c, 5),
            "d_vs_011v2": round(float(d_11.mean()), 5),
            "wins_vs_011v2": int((d_11 > 0).sum()),
            "sd_vs_011v2": sd_11,
            "auc": round(auc_c, 4),
            "auc_abs1": round(auc_1, 4),
            "auc_abs0": round(auc_0, 4),
            "comp": 0.5 * cv_c + 0.5 * sm_c,
        })

    print(f"\n=== TABLE 2: 15-FOLD EXP-014 ENSEMBLE SCREEN ({len(screen)} cands, top 20) ===")
    for r in sorted(screen, key=lambda x: -x["comp"])[:20]:
        print(
            f"  {r['cand']:38s} | T55={r['T55']:.5f} SmT={r['SmoothT']:.5f} TestW={r['TestW_T55']:.5f} "
            f"| d11={r['d_vs_011v2']:+.5f} ({r['wins_vs_011v2']:2d}/15) | AUC={r['auc']:.4f} (a1={r['auc_abs1']:.4f} a0={r['auc_abs0']:.4f})"
        )

    # -----------------------------------------------------------------------
    # TABLE 3: Full Policy, 298-Paper Bootstrap & Test Diff Audit (Top 5)
    # -----------------------------------------------------------------------
    ranked_top5 = [
        r["cand"]
        for r in sorted(
            [r for r in screen if r["cand"] not in ("EXP007_v2", "exp011_v2 (LB 0.67796)")],
            key=lambda x: -x["comp"],
        )[:5]
    ]
    df_11 = _make_df(pb_011v2, g_011v2)
    df_007 = _make_df(pb_007, g_007)
    sel_shipped = shipped_11v2["priority"].to_numpy() > 0

    top_audit = []
    test_diff_rows = []
    print("\n=== TABLE 3: TOP 5 FULL POLICY, 298-PAPER BOOTSTRAP & TEST DIFF AUDIT ===")
    for cname in ["EXP007_v2", "exp011_v2 (LB 0.67796)"] + ranked_top5:
        pbo, ego, pb_te, eg_te = cands[cname]
        cdf = _make_df(pbo, ego)
        aucs = _eval_split_auc(cdf, ha_map)
        tw_c = _venue_reweighted_t55(cdf)
        pols = eval_top_policies(cdf)

        prio_te = to_priority_notie(eg_te, pb_te >= 0.55, check_notie=True)
        sel_te = prio_te > 0
        sp_corr = float(spearmanr(shipped_11v2["priority"].to_numpy(), prio_te).statistic)
        added_idx = np.where(sel_te & (~sel_shipped))[0]
        dropped_idx = np.where((~sel_te) & sel_shipped)[0]
        test_diff_rows.append({
            "cand": cname,
            "n_selected": int(sel_te.sum()),
            "overlap_vs_exp011v2": int((sel_te & sel_shipped).sum()),
            "added": int(len(added_idx)),
            "dropped": int(len(dropped_idx)),
            "spearman_vs_exp011v2": round(sp_corr, 5),
            "added_ids": te.iloc[added_idx]["id"].to_numpy(int).tolist(),
            "dropped_ids": te.iloc[dropped_idx]["id"].to_numpy(int).tolist(),
        })

        for pname in ("FixedT55", "P0_baseline", "P3_plugin_g1"):
            pr = pols[pname]
            d11 = pr["fold_scores"] - arr_11
            wr_007, _ = subsample_298_win_rate(cdf, df_007, policy=pname, n_draws=210)
            wr_11, _ = subsample_298_win_rate(cdf, df_11, policy=pname, n_draws=210)
            row3 = {
                "cand": cname,
                "policy": pname,
                "honest": round(pr["honest"], 5),
                "TestW_T55": round(tw_c, 5),
                "delta_011v2": round(float(d11.mean()), 5),
                "wins_011v2": int((d11 > 0).sum()),
                "win298_007": round(wr_007, 4),
                "win298_011v2": round(wr_11, 4),
                "auc": round(aucs["all"], 4),
                "auc_abs1": round(aucs["has_abs_1"], 4),
                "auc_abs0": round(aucs["has_abs_0"], 4),
                "venues": {v: round(aucs[v], 4) for v in ("cav", "kr", "lics", "lpnmr")},
            }
            top_audit.append(row3)
            print(
                f"  {cname:38s} + {pname:12s} | CV={pr['honest']:.5f} d11={d11.mean():+.5f} ({int((d11>0).sum()):2d}/15) "
                f"| w007={wr_007*100:5.1f}% w11={wr_11*100:5.1f}% | AUC={aucs['all']:.4f} cav={aucs['cav']:.4f} kr={aucs['kr']:.4f} lics={aucs['lics']:.4f}"
            )
        td_r = test_diff_rows[-1]
        print(
            f"    -> Test FixedT55 vs exp011_v2.csv: sel={td_r['n_selected']}/596 overlap={td_r['overlap_vs_exp011v2']} "
            f"(+{td_r['added']} / -{td_r['dropped']}) | spearman={td_r['spearman_vs_exp011v2']:.5f}"
        )

    out_json = OUT / "exp014_local_audit.json"
    out_json.write_text(
        json.dumps(
            {
                "twin_audit": twin_rows,
                "screen": sorted(screen, key=lambda x: -x["comp"]),
                "top_audit": top_audit,
                "test_diff": test_diff_rows,
                "elapsed_sec": round(time.time() - t0, 1),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved {out_json} in {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        raise SystemExit(main())
