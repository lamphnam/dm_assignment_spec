"""Step 3 (EXP-010): Fast Zero-Leakage Local 15-Fold CV & Blend Audit for TabPFN v2 + TabICL v2 + CatBoost.

    .venv-gpu\\Scripts\\python.exe -m research.exp010_audit_local
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from research.ens_compare import exp004
from research.exp005_ensemble import _prob
from research.exp006_policy_audit import P0_GRID, _calibrate_fold, plugin_select
from research.exp008_llm_emb_cv import INTERIM, _eval_split_auc, subsample_298_win_rate
from research.finetune_cv import OUT, logit
from scripts.blend_exp007_local import to_priority_notie
from src.data import load_all
from src.metric import score_arrays
from src.validation import SEEDS


def fast_t55_eval(
    pb: np.ndarray,
    eg: np.ndarray,
    seeds_a: np.ndarray,
    folds_a: np.ndarray,
    ids_a: np.ndarray,
    y_a: np.ndarray,
) -> tuple[float, np.ndarray]:
    sc = []
    for s in SEEDS:
        ms = seeds_a == s
        for f in range(5):
            mv = ms & (folds_a == f)
            prio = to_priority_notie(eg[mv], pb[mv] >= 0.55)
            sc.append(score_arrays(ids_a[mv], prio, y_a[mv])[0])
    arr = np.asarray(sc, dtype=np.float64)
    return float(arr.mean()), arr


def eval_top_policies(df_cand: pd.DataFrame) -> dict[str, dict]:
    """Evaluate FixedT55, P0_baseline, and P3_plugin_g1 cleanly (without unused P3_plugin_scaled grid)."""
    idx_df = df_cand.index.to_frame(index=False)
    seeds_a = idx_df["seed"].to_numpy(int)
    folds_a = idx_df["fold"].to_numpy(int)
    ids_a = idx_df["id"].to_numpy(int)
    y_a = df_cand["label"].to_numpy(int)
    pb_a = df_cand["pb"].to_numpy(float)
    eg_a = df_cand["eg"].to_numpy(float)

    res: dict[str, dict] = {}
    for pname in ("FixedT55", "P0_baseline", "P3_plugin_g1"):
        scores, qs, rs, shares = [], [], [], []
        for s in SEEDS:
            ms = seeds_a == s
            for k in range(5):
                mv = ms & (folds_a == k)
                mt = ms & (~mv)
                if pname == "FixedT55":
                    sel_va = pb_a[mv] >= 0.55
                    ord_va = eg_a[mv]
                elif pname == "P0_baseline":
                    t_opt = float(max(P0_GRID, key=lambda t: score_arrays(ids_a[mt], to_priority_notie(eg_a[mt], pb_a[mt] >= float(t)), y_a[mt])[0]))
                    sel_va = pb_a[mv] >= t_opt
                    ord_va = eg_a[mv]
                else:
                    _, p_cal_va, _, e_cal_va, _ = _calibrate_fold(pb_a[mt], eg_a[mt], y_a[mt], pb_a[mv], eg_a[mv])
                    sel_va = plugin_select(p_cal_va, e_cal_va, gamma=1.0)
                    ord_va = e_cal_va
                prio_va = to_priority_notie(ord_va, sel_va)
                sc, qv, rv = score_arrays(ids_a[mv], prio_va, y_a[mv])
                scores.append(sc)
                qs.append(qv)
                rs.append(rv)
                shares.append(float(sel_va.mean()))
        arr = np.asarray(scores, dtype=np.float64)
        res[pname] = {
            "honest": float(arr.mean()),
            "Q": float(np.mean(qs)),
            "R": float(np.mean(rs)),
            "share": float(np.mean(shares)),
            "fold_scores": arr,
        }
    return res


def main() -> int:
    t0 = time.time()
    load_all(check=True)
    _, E4 = exp004()
    idx = E4.index
    idx_df = idx.to_frame(index=False)
    seeds_a = idx_df["seed"].to_numpy(int)
    folds_a = idx_df["fold"].to_numpy(int)
    ids_a = idx_df["id"].to_numpy(int)
    y_a = E4["label"].to_numpy(int)
    yb = (y_a > 1).astype(int)

    pack = np.load(INTERIM / "exp010_tabpfn_pack.npz", allow_pickle=False)
    assert np.array_equal(pack["oof_seed"].astype(int), seeds_a)
    assert np.array_equal(pack["oof_fold"].astype(int), folds_a)
    assert np.array_equal(pack["oof_id"].astype(int), ids_a)
    ha_map = dict(zip(ids_a.tolist(), pack["oof_has_abs"].astype(int).tolist()))
    ha = pack["oof_has_abs"].astype(int) == 1

    v2_pb, v2_eg = pack["oof_v2_pb"].astype(np.float64), pack["oof_v2_eg"].astype(np.float64)
    v3_pb, v3_eg = pack["oof_v3_pb"].astype(np.float64), pack["oof_v3_eg"].astype(np.float64)
    z_v2, z_v3 = logit(np.clip(v2_pb, 1e-6, 1.0 - 1e-6)), logit(np.clip(v3_pb, 1e-6, 1.0 - 1e-6))

    cv_v2, arr_v2 = fast_t55_eval(v2_pb, v2_eg, seeds_a, folds_a, ids_a, y_a)

    def _make_df(pb_v: np.ndarray, eg_v: np.ndarray) -> pd.DataFrame:
        d = E4.copy()
        d["pb"] = np.clip(np.asarray(pb_v, dtype=np.float64), 1e-6, 1.0 - 1e-6)
        d["eg"] = np.asarray(eg_v, dtype=np.float64)
        return d

    models_order = [
        f"exp010_{fam}_{view}"
        for fam in ("tabpfn", "tabicl", "catboost")
        for view in ("feat_all", "feat_noq10", "meta")
    ]
    loaded: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    print("=== TABLE 1: EXP-010 STANDALONE 15-FOLD PERFORMANCE ===")
    standalone_rows = []
    for base_name, b_pb, b_eg in [("EXP007_v2", v2_pb, v2_eg), ("V3EqV2", v3_pb, v3_eg)]:
        bdf = _make_df(b_pb, b_eg)
        aucs = _eval_split_auc(bdf, ha_map)
        cv_b, _ = fast_t55_eval(b_pb, b_eg, seeds_a, folds_a, ids_a, y_a)
        print(
            f"  {base_name:24s} | AUC={aucs['all']:.4f} (abs1={aucs['has_abs_1']:.4f} abs0={aucs['has_abs_0']:.4f}) | "
            f"cav={aucs['cav']:.4f} kr={aucs['kr']:.4f} lics={aucs['lics']:.4f} lpnmr={aucs['lpnmr']:.4f} | T55={cv_b:.5f}"
        )

    for stem in models_order:
        df_m = pd.read_csv(OUT / f"{stem}_oof.csv").set_index(["seed", "fold", "id"]).loc[idx]
        pb_m = np.clip(df_m["pb"].to_numpy(np.float64), 1e-6, 1.0 - 1e-6)
        eg_m = df_m["eg"].to_numpy(np.float64)
        z_m = logit(pb_m)
        loaded[stem] = (pb_m, eg_m, z_m)
        aucs = _eval_split_auc(df_m, ha_map)
        cv_m, _ = fast_t55_eval(pb_m, eg_m, seeds_a, folds_a, ids_a, y_a)
        corr_v2 = float(np.corrcoef(z_m, z_v2)[0, 1])
        standalone_rows.append({"model": stem, "aucs": {k: round(v, 4) for k, v in aucs.items()}, "T55": round(cv_m, 5), "corr_v2": round(corr_v2, 4)})
        print(
            f"  {stem:24s} | AUC={aucs['all']:.4f} (abs1={aucs['has_abs_1']:.4f} abs0={aucs['has_abs_0']:.4f}) | "
            f"cav={aucs['cav']:.4f} kr={aucs['kr']:.4f} lics={aucs['lics']:.4f} lpnmr={aucs['lpnmr']:.4f} | "
            f"T55={cv_m:.5f} | corr={corr_v2:.3f}"
        )

    # Composite tabular ensembles
    z_fa_2 = 0.5 * loaded["exp010_tabpfn_feat_all"][2] + 0.5 * loaded["exp010_tabicl_feat_all"][2]
    g_fa_2 = 0.5 * loaded["exp010_tabpfn_feat_all"][1] + 0.5 * loaded["exp010_tabicl_feat_all"][1]
    z_fa_3 = 0.4 * loaded["exp010_tabpfn_feat_all"][2] + 0.4 * loaded["exp010_tabicl_feat_all"][2] + 0.2 * loaded["exp010_catboost_feat_all"][2]
    g_fa_3 = 0.4 * loaded["exp010_tabpfn_feat_all"][1] + 0.4 * loaded["exp010_tabicl_feat_all"][1] + 0.2 * loaded["exp010_catboost_feat_all"][1]

    z_me_2 = 0.5 * loaded["exp010_tabpfn_meta"][2] + 0.5 * loaded["exp010_tabicl_meta"][2]
    g_me_2 = 0.5 * loaded["exp010_tabpfn_meta"][1] + 0.5 * loaded["exp010_tabicl_meta"][1]
    z_me_3 = 0.4 * loaded["exp010_tabpfn_meta"][2] + 0.4 * loaded["exp010_tabicl_meta"][2] + 0.2 * loaded["exp010_catboost_meta"][2]
    g_me_3 = 0.4 * loaded["exp010_tabpfn_meta"][1] + 0.4 * loaded["exp010_tabicl_meta"][1] + 0.2 * loaded["exp010_catboost_meta"][1]

    cands: dict[str, tuple[np.ndarray, np.ndarray]] = {
        "EXP007_v2 (Baseline)": (v2_pb, v2_eg),
        "V3EqV2 (NoTab)": (v3_pb, v3_eg),
    }

    def _add_blend(name: str, zb: np.ndarray, gb: np.ndarray):
        cands[name] = (_prob(zb), gb)

    # Branch A blends onto V2
    for label, zm, gm in [
        ("TabPFN_FeatAll", loaded["exp010_tabpfn_feat_all"][2], loaded["exp010_tabpfn_feat_all"][1]),
        ("TabICL_FeatAll", loaded["exp010_tabicl_feat_all"][2], loaded["exp010_tabicl_feat_all"][1]),
        ("TabFeatEns2", z_fa_2, g_fa_2),
        ("TabFeatEns3", z_fa_3, g_fa_3),
    ]:
        for w in (0.05, 0.10, 0.15, 0.20):
            _add_blend(f"V2+{w:.2f}*{label}", (1.0 - w) * z_v2 + w * zm, (1.0 - w) * v2_eg + w * gm)

    # Branch B blends onto V2
    for label, zm, gm in [
        ("TabPFN_Meta", loaded["exp010_tabpfn_meta"][2], loaded["exp010_tabpfn_meta"][1]),
        ("TabICL_Meta", loaded["exp010_tabicl_meta"][2], loaded["exp010_tabicl_meta"][1]),
        ("TabMetaEns2", z_me_2, g_me_2),
        ("TabMetaEns3", z_me_3, g_me_3),
    ]:
        for w in (0.15, 0.25, 0.35, 0.50, 1.00):
            _add_blend(f"V2+{w:.2f}*{label}", (1.0 - w) * z_v2 + w * zm, (1.0 - w) * v2_eg + w * gm)

    # Combined A+B blends on V2 & V3EqV2
    for base_lbl, zb0, gb0 in [("V2", z_v2, v2_eg), ("V3", z_v3, v3_eg)]:
        for w_f, w_m in [(0.00, 0.25), (0.00, 0.35), (0.10, 0.20), (0.10, 0.30), (0.10, 0.40), (0.15, 0.25), (0.15, 0.35)]:
            w0 = 1.0 - w_f - w_m
            _add_blend(
                f"{w0:.2f}*{base_lbl}+{w_f:.2f}*Feat2+{w_m:.2f}*Meta2",
                w0 * zb0 + w_f * z_fa_2 + w_m * z_me_2,
                w0 * gb0 + w_f * g_fa_2 + w_m * g_me_2,
            )

    print("\n=== TABLE 2: FAST 15-FOLD FixedT55 BLEND SCREEN (VS EXP007_v2=0.63768) ===")
    screen_rows = []
    for cname, (pbc, egc) in cands.items():
        cv_c, arr_c = fast_t55_eval(pbc, egc, seeds_a, folds_a, ids_a, y_a)
        d = arr_c - arr_v2
        sd = {str(s): round(float(d[s * 5 : (s + 1) * 5].mean()), 5) for s in SEEDS}
        auc_all = float(roc_auc_score(yb, pbc))
        auc_abs1 = float(roc_auc_score(yb[ha], pbc[ha]))
        row = {
            "cand": cname,
            "T55": round(cv_c, 5),
            "delta_vs_v2": round(float(d.mean()), 5),
            "wins_15": int((d > 0).sum()),
            "seed_d": sd,
            "auc": round(auc_all, 4),
            "auc_abs1": round(auc_abs1, 4),
        }
        screen_rows.append(row)
        print(
            f"  {cname:34s} | CV={cv_c:.5f} d={d.mean():+.5f} ({int((d>0).sum()):2d}/15) {sd} | AUC={auc_all:.4f} (abs1={auc_abs1:.4f})"
        )

    # Full policy + 298-paper audit for baseline + top 6 candidates
    ranked = sorted([r for r in screen_rows if r["cand"] != "EXP007_v2 (Baseline)"], key=lambda r: -r["T55"])
    top_names = ["EXP007_v2 (Baseline)"] + [r["cand"] for r in ranked[:6]]
    base_df = _make_df(v2_pb, v2_eg)

    print("\n=== TABLE 3: TOP 6 FULL POLICY & 298-PAPER BOOTSTRAP AUDIT ===")
    top_audit = []
    for cname in top_names:
        cdf = _make_df(*cands[cname])
        aucs = _eval_split_auc(cdf, ha_map)
        pols = eval_top_policies(cdf)
        for pname in ("FixedT55", "P0_baseline", "P3_plugin_g1"):
            pr = pols[pname]
            d = pr["fold_scores"] - arr_v2
            sd = {str(s): round(float(d[s * 5 : (s + 1) * 5].mean()), 5) for s in SEEDS}
            win298, _ = subsample_298_win_rate(cdf, base_df, policy=pname, n_draws=210)
            row3 = {
                "cand": cname,
                "policy": pname,
                "honest": round(pr["honest"], 5),
                "delta_vs_v2": round(float(d.mean()), 5),
                "wins_15": int((d > 0).sum()),
                "seed_d": sd,
                "win_298": round(win298, 4),
                "auc": round(aucs["all"], 4),
                "auc_abs1": round(aucs["has_abs_1"], 4),
                "venues": {v: round(aucs[v], 4) for v in ("cav", "kr", "lics", "lpnmr")},
                "Q": round(pr["Q"], 4),
                "R": round(pr["R"], 4),
                "share": round(pr["share"], 3),
            }
            top_audit.append(row3)
            print(
                f"  {cname:34s} + {pname:12s} | CV={pr['honest']:.5f} d={d.mean():+.5f} ({int((d>0).sum()):2d}/15) {sd} | "
                f"w298={win298*100:5.1f}% | AUC={aucs['all']:.4f} (abs1={aucs['has_abs_1']:.4f} lics={aucs['lics']:.4f} cav={aucs['cav']:.4f})"
            )

    out_json = OUT / "exp010_local_audit.json"
    out_json.write_text(
        json.dumps({"standalone": standalone_rows, "screen": screen_rows, "top_audit": top_audit}, indent=2),
        encoding="utf-8",
    )
    print(f"\nSaved {out_json} in {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        raise SystemExit(main())
