"""Clean Keep-ctx Slot-Upgraded Ensemble & Validated Submission Builder for EXP-011 + S2.

    .venv-gpu\\Scripts\\python.exe -m scripts.build_exp011_submission
"""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import sklearn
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
from src.data import ROOT, load_all, sha256
from src.metric import score_arrays
from src.models import CompactQ10Residual
from src.validation import SEEDS


def _align_test_dict(td: dict, te_ids: np.ndarray, name: str) -> dict:
    src_ids = np.asarray(td["id"], dtype=np.int64)
    if np.array_equal(src_ids, te_ids):
        out = dict(td)
    else:
        assert set(src_ids.tolist()) == set(te_ids.tolist()), f"Test ID mismatch for {name}"
        pos = {int(pid): i for i, pid in enumerate(src_ids)}
        perm = np.array([pos[int(pid)] for pid in te_ids], dtype=np.int64)
        out = {}
        for k, v in td.items():
            arr = np.asarray(v)
            if arr.ndim == 1 and len(arr) == len(src_ids):
                out[k] = arr[perm]
            else:
                out[k] = arr
    assert np.isfinite(out["pb"]).all() and np.isfinite(out["eg"]).all(), f"Non-finite test preds in {name}"
    return out


def _eval_smooth_t(
    pb: np.ndarray,
    eg: np.ndarray,
    seeds_a: np.ndarray,
    folds_a: np.ndarray,
    ids_a: np.ndarray,
    y_a: np.ndarray,
    thresholds: tuple[float, ...] = (0.52, 0.53, 0.54, 0.55, 0.56, 0.57),
) -> float:
    fold_means = []
    for s in SEEDS:
        ms = seeds_a == s
        for f in range(5):
            mv = ms & (folds_a == f)
            t_scores = [
                score_arrays(ids_a[mv], to_priority_notie(eg[mv], pb[mv] >= thr), y_a[mv])[0]
                for thr in thresholds
            ]
            fold_means.append(float(np.mean(t_scores)))
    return float(np.mean(fold_means))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--name", default="exp011_v1")
    ap.add_argument("--cand", default="", help="Optional explicit candidate key to export")
    args = ap.parse_args()

    t0 = time.time()
    tr, te = load_all(check=True)
    te_ids = te["id"].to_numpy(np.int64)
    all_meta = pd.concat(
        [tr[["id", "venue", "year", "title", "authors", "doi"]], te[["id", "venue", "year", "title", "authors", "doi"]]],
        ignore_index=True,
    )
    _, E4 = exp004()
    idx = E4.index
    idx_df = idx.to_frame(index=False)
    seeds_a = idx_df["seed"].to_numpy(int)
    folds_a = idx_df["fold"].to_numpy(int)
    ids_a = idx_df["id"].to_numpy(int)
    y_a = E4["label"].to_numpy(int)
    yb = (y_a > 1).astype(int)

    txt08 = pd.read_csv(INTERIM / "exp008_texts.csv")
    ha_map = dict(zip(txt08["id"].to_numpy(int), txt08["has_abs"].to_numpy(int)))
    ha = np.array([ha_map[int(i)] for i in ids_a], dtype=int) == 1

    # Load all OOF & exact-aligned Test predictions
    e4_te = _align_test_dict(dict(np.load(ROOT / "outputs" / "exp004_ft_ens_v1" / "test_predictions.npz")), te_ids, "E4")
    ctx_models = discover_ctx_models(idx, E4, require_test=True, min_oof_auc=0.78)
    for k in list(ctx_models):
        df_k, td = ctx_models[k]
        ctx_models[k] = (df_k, _align_test_dict(td, te_ids, k))
    abs_sp2_df, abs_sp2_te_raw = discover_kaggle_abs_models(idx, require_test=True, min_auc=0.75)["exp007_abs_specter2"]
    abs_sp2_te = _align_test_dict(abs_sp2_te_raw, te_ids, "exp007_abs_specter2")
    knn_df, knn_te_raw = load_local_exp007_models(idx, require_test=True)["exp007_oa_ref_knn"]
    knn_te = _align_test_dict(knn_te_raw, te_ids, "exp007_oa_ref_knn")

    eq10_df = pd.read_pickle(OUT / "exp005_embed_q10_oof.pkl").loc[idx]
    g_eq10_te, pb_eq10_te = fit_full_embed_q10(tr, te)

    def _load_pkl(stem: str) -> tuple[pd.DataFrame, dict]:
        return pd.read_pickle(OUT / f"{stem}_oof.pkl").loc[idx], _align_test_dict(dict(np.load(OUT / f"test_pred_{stem}.npz")), te_ids, stem)

    def _load_csv(stem: str) -> tuple[pd.DataFrame, dict]:
        return pd.read_csv(OUT / f"{stem}_oof.csv").set_index(["seed", "fold", "id"]).loc[idx], _align_test_dict(dict(np.load(OUT / f"test_pred_{stem}.npz")), te_ids, stem)

    eq_v2_df, eq_v2_te = _load_pkl("exp008_embed_q10_v2")
    eq_s2_df, eq_s2_te = _load_pkl("exp012a_embed_q10_s2")
    eq_iw_df, eq_iw_te = _load_pkl("exp012b_embed_q10_s2_iw")
    s2_lin_df, s2_lin_te = _load_pkl("exp012a_s2_text_lin")

    jpl_sp2_df, jpl_sp2_te = _load_csv("joint_pl_specter2")
    jpl_bge_df, jpl_bge_te = _load_csv("joint_pl_bge_large")
    je5_df, je5_te = _load_csv("joint_e5_large")

    z_q10_cl, g_q10_cl = strict_nested_q10_residual(tr, all_meta, idx_df, y_a)
    g_q10_te, z_q10_te = CompactQ10Residual(all_meta).fit(tr).predict(te)

    def _lz(v) -> np.ndarray:
        return logit(np.clip(np.asarray(v, dtype=np.float64), 1e-6, 1.0 - 1e-6))

    p_e4 = (_lz(E4["pb"]), E4["eg"].to_numpy(float), _lz(e4_te["pb"]), np.asarray(e4_te["eg"], float))
    p_ctx = (
        np.mean([_lz(df["pb"]) for df, _ in ctx_models.values()], axis=0),
        np.mean([df["eg"].to_numpy(float) for df, _ in ctx_models.values()], axis=0),
        np.mean([_lz(td["pb"]) for _, td in ctx_models.values()], axis=0),
        np.mean([np.asarray(td["eg"], float) for _, td in ctx_models.values()], axis=0),
    )
    p_sp2 = (_lz(abs_sp2_df["pb"]), abs_sp2_df["eg"].to_numpy(float), _lz(abs_sp2_te["pb"]), np.asarray(abs_sp2_te["eg"], float))
    p_knn = (_lz(knn_df["pb"]), knn_df["eg"].to_numpy(float), _lz(knn_te["pb"]), np.asarray(knn_te["eg"], float))
    p_eq10 = (_lz(eq10_df["pb"]), eq10_df["eg"].to_numpy(float), _lz(pb_eq10_te), np.asarray(g_eq10_te, float))
    p_eq_v2 = (_lz(eq_v2_df["pb"]), eq_v2_df["eg"].to_numpy(float), _lz(eq_v2_te["pb"]), np.asarray(eq_v2_te["eg"], float))
    p_eq_s2 = (_lz(eq_s2_df["pb"]), eq_s2_df["eg"].to_numpy(float), _lz(eq_s2_te["pb"]), np.asarray(eq_s2_te["eg"], float))
    p_eq_iw = (_lz(eq_iw_df["pb"]), eq_iw_df["eg"].to_numpy(float), _lz(eq_iw_te["pb"]), np.asarray(eq_iw_te["eg"], float))
    p_s2_lin = (_lz(s2_lin_df["pb"]), s2_lin_df["eg"].to_numpy(float), _lz(s2_lin_te["pb"]), np.asarray(s2_lin_te["eg"], float))

    p_eq_mix = tuple(0.5 * a + 0.5 * b for a, b in zip(p_eq_v2, p_eq_iw))
    p_j3 = (
        0.40 * _lz(jpl_sp2_df["pb"]) + 0.40 * _lz(jpl_bge_df["pb"]) + 0.20 * _lz(je5_df["pb"]),
        0.40 * jpl_sp2_df["eg"].to_numpy(float) + 0.40 * jpl_bge_df["eg"].to_numpy(float) + 0.20 * je5_df["eg"].to_numpy(float),
        0.40 * _lz(jpl_sp2_te["pb"]) + 0.40 * _lz(jpl_bge_te["pb"]) + 0.20 * _lz(je5_te["pb"]),
        0.40 * np.asarray(jpl_sp2_te["eg"], float) + 0.40 * np.asarray(jpl_bge_te["eg"], float) + 0.20 * np.asarray(je5_te["eg"], float),
    )

    eq_map = {"eq_v2": p_eq_v2, "eq_s2": p_eq_s2, "eq_iw": p_eq_iw, "eq_mix_v2_iw": p_eq_mix}
    cands: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}

    def _build_cand(w_e4: float, w_ctx: float, w_sp2: float, w_j3: float, w_eq: float, w_knn: float, p_eq, s2_w: float = 0.0, j3_eg_boost: bool = False):
        zo = w_e4 * p_e4[0] + w_ctx * p_ctx[0] + w_sp2 * p_sp2[0] + w_j3 * p_j3[0] + w_eq * p_eq[0] + w_knn * p_knn[0] + 0.20 * z_q10_cl
        zt = w_e4 * p_e4[2] + w_ctx * p_ctx[2] + w_sp2 * p_sp2[2] + w_j3 * p_j3[2] + w_eq * p_eq[2] + w_knn * p_knn[2] + 0.20 * z_q10_te
        w_sp2_g, w_j3_g = (0.0, w_sp2 + w_j3) if j3_eg_boost else (w_sp2, w_j3)
        go = w_e4 * p_e4[1] + w_ctx * p_ctx[1] + w_sp2_g * p_sp2[1] + w_j3_g * p_j3[1] + w_eq * p_eq[1] + w_knn * p_knn[1] + 0.23 * g_q10_cl
        gt = w_e4 * p_e4[3] + w_ctx * p_ctx[3] + w_sp2_g * p_sp2[3] + w_j3_g * p_j3[3] + w_eq * p_eq[3] + w_knn * p_knn[3] + 0.23 * g_q10_te
        if s2_w > 0.0:
            zo = (1.0 - s2_w) * zo + s2_w * p_s2_lin[0]
            zt = (1.0 - s2_w) * zt + s2_w * p_s2_lin[2]
            go = (1.0 - s2_w) * go + s2_w * p_s2_lin[1]
            gt = (1.0 - s2_w) * gt + s2_w * p_s2_lin[3]
        return (_prob(zo), go, _prob(zt), gt)

    # Baseline EXP007_v2
    cands["EXP007_v2"] = _build_cand(0.30, 0.32, 0.18, 0.00, 0.15, 0.05, p_eq10, s2_w=0.0)

    # Keep-ctx Slot-Upgrade grid
    for w_sp2, w_j3 in [(0.09, 0.09), (0.06, 0.12), (0.04, 0.14), (0.00, 0.18)]:
        for eq_k in ("eq_v2", "eq_mix_v2_iw", "eq_iw"):
            cands[f"KeepCtx_Sp{int(w_sp2*100)}_J3_{int(w_j3*100)}_{eq_k}"] = _build_cand(0.30, 0.32, w_sp2, w_j3, 0.15, 0.05, eq_map[eq_k], s2_w=0.0)
            cands[f"KeepCtx_Sp{int(w_sp2*100)}_J3_{int(w_j3*100)}_{eq_k}_s2_03"] = _build_cand(0.30, 0.32, w_sp2, w_j3, 0.15, 0.05, eq_map[eq_k], s2_w=0.03)

    for eq_k in ("eq_v2", "eq_mix_v2_iw", "eq_iw"):
        cands[f"KeepCtx_E25_Sp5_J3_18_{eq_k}"] = _build_cand(0.25, 0.32, 0.05, 0.18, 0.15, 0.05, eq_map[eq_k], s2_w=0.0)
        cands[f"KeepCtx_E25_Sp5_J3_18_{eq_k}_s2_03"] = _build_cand(0.25, 0.32, 0.05, 0.18, 0.15, 0.05, eq_map[eq_k], s2_w=0.03)

    cands["KeepCtx_Sp9_J3_9_EqV2_SplitEg"] = _build_cand(0.30, 0.32, 0.09, 0.09, 0.15, 0.05, p_eq_v2, s2_w=0.0, j3_eg_boost=True)
    cands["KeepCtx_Sp9_J3_9_EqMix_SplitEg"] = _build_cand(0.30, 0.32, 0.09, 0.09, 0.15, 0.05, p_eq_mix, s2_w=0.0, j3_eg_boost=True)
    cands["KeepCtx_Sp9_J3_9_EqMix_s2_03_SplitEg"] = _build_cand(0.30, 0.32, 0.09, 0.09, 0.15, 0.05, p_eq_mix, s2_w=0.03, j3_eg_boost=True)

    pb_v2, g_v2, _, _ = cands["EXP007_v2"]
    cv_v2, arr_v2 = fast_t55_eval(pb_v2, g_v2, seeds_a, folds_a, ids_a, y_a)
    sm_v2 = _eval_smooth_t(pb_v2, g_v2, seeds_a, folds_a, ids_a, y_a)

    def _make_df(pb_v, eg_v):
        d = E4.copy()
        d["pb"] = np.clip(pb_v, 1e-6, 1.0 - 1e-6)
        d["eg"] = eg_v
        return d

    print(f"\n=== KEEP-CTX SCREEN (EXP007_v2: T55={cv_v2:.5f}, SmoothT={sm_v2:.5f}, TestW=0.63321, AUC=0.8249) ===")
    screen = []
    for cname, (pbo, ego, _, _) in cands.items():
        cv_c, arr_c = fast_t55_eval(pbo, ego, seeds_a, folds_a, ids_a, y_a)
        sm_c = _eval_smooth_t(pbo, ego, seeds_a, folds_a, ids_a, y_a)
        d = arr_c - arr_v2
        sd = {str(s): round(float(d[s * 5 : (s + 1) * 5].mean()), 5) for s in SEEDS}
        tw_c = _venue_reweighted_t55(_make_df(pbo, ego))
        auc_c = float(roc_auc_score(yb, pbo))
        auc_1 = float(roc_auc_score(yb[ha], pbo[ha]))
        pass_4 = (cv_c > cv_v2) and (sm_c > sm_v2) and (tw_c > 0.63321) and (auc_c >= 0.8255)
        screen.append({
            "cand": cname, "T55": round(cv_c, 5), "SmoothT": round(sm_c, 5), "TestW_T55": round(tw_c, 5),
            "delta_v2": round(float(d.mean()), 5), "wins_15": int((d > 0).sum()),
            "seed_d": sd, "auc": round(auc_c, 4), "auc_abs1": round(auc_1, 4), "pass_all4": pass_4,
            "comp": 0.5 * cv_c + 0.5 * sm_c,
        })
    for r in sorted(screen, key=lambda x: (-int(x["pass_all4"]), -x["comp"]))[:15]:
        flag = "PASS4" if r["pass_all4"] else "     "
        print(f"  [{flag}] {r['cand']:42s} | T55={r['T55']:.5f} SmT={r['SmoothT']:.5f} TestW={r['TestW_T55']:.5f} ({r['wins_15']:2d}/15) {r['seed_d']} | AUC={r['auc']:.4f}")

    # Full policy + 298-paper bootstrap audit on EXP007_v2 + Top 5
    ranked = [r["cand"] for r in sorted([r for r in screen if r["cand"] != "EXP007_v2"], key=lambda x: (-int(x["pass_all4"]), -x["comp"]))[:5]]
    base_df = _make_df(pb_v2, g_v2)
    top_audit = []
    print("\n=== TOP 5 FULL POLICY & 298-PAPER BOOTSTRAP AUDIT ===")
    for cname in ["EXP007_v2"] + ranked:
        pbo, ego, _, _ = cands[cname]
        cdf = _make_df(pbo, ego)
        aucs = _eval_split_auc(cdf, ha_map)
        tw_c = _venue_reweighted_t55(cdf)
        sm_c = next(r["SmoothT"] for r in screen if r["cand"] == cname)
        pols = eval_top_policies(cdf)
        for pname in ("FixedT55", "P0_baseline", "P3_plugin_g1"):
            pr = pols[pname]
            d = pr["fold_scores"] - arr_v2
            sd = {str(s): round(float(d[s * 5 : (s + 1) * 5].mean()), 5) for s in SEEDS}
            win298, _ = subsample_298_win_rate(cdf, base_df, policy=pname, n_draws=210)
            row3 = {
                "cand": cname, "policy": pname, "honest": round(pr["honest"], 5),
                "SmoothT": sm_c, "TestW_T55": round(tw_c, 5), "delta_v2": round(float(d.mean()), 5),
                "wins_15": int((d > 0).sum()), "seed_d": sd, "win_298": round(win298, 4),
                "auc": round(aucs["all"], 4), "auc_abs1": round(aucs["has_abs_1"], 4),
                "venues": {v: round(aucs[v], 4) for v in ("cav", "kr", "lics", "lpnmr")},
                "Q": round(pr["Q"], 4), "R": round(pr["R"], 4), "share": round(pr["share"], 3),
            }
            top_audit.append(row3)
            print(f"  {cname:42s} + {pname:12s} | CV={pr['honest']:.5f} d={d.mean():+.5f} ({int((d>0).sum()):2d}/15) {sd} | w298={win298*100:5.1f}% | AUC={aucs['all']:.4f} lics={aucs['lics']:.4f} cav={aucs['cav']:.4f}")

    qualifying = [r for r in screen if r["pass_all4"]]
    if args.cand:
        winner = next((r for r in screen if r["cand"] == args.cand), None)
        assert winner is not None, f"Unknown --cand {args.cand!r}"
    else:
        winner = max(qualifying, key=lambda x: (x["comp"], x["auc"])) if qualifying else None
    (OUT / "exp011_submission_audit.json").write_text(
        json.dumps({"screen": screen, "top_audit": top_audit, "winner": winner, "qualifying_count": len(qualifying)}, indent=2),
        encoding="utf-8",
    )

    if args.dry_run or not winner:
        print(f"\n[STOP] dry_run={args.dry_run} qualifying={len(qualifying)} -> no submission written.", flush=True)
        return 0 if (winner or args.dry_run) else 2

    win_name = winner["cand"]
    _, _, pb_te, eg_te = cands[win_name]
    sel_te = pb_te >= 0.55
    prio_te = to_priority_notie(eg_te, sel_te, check_notie=True)

    sub_path = ROOT / "submissions" / f"{args.name}.csv"
    sub_path.parent.mkdir(parents=True, exist_ok=True)
    with open(sub_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("id,priority\n")
        for pid, pv in zip(te_ids, prio_te):
            fh.write(f"{int(pid)},{pv:.6f}\n")

    out_dir = ROOT / "outputs" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(out_dir / "test_predictions.npz", id=te_ids, pb=pb_te, eg=eg_te, sel=sel_te.astype(np.int8))

    df_007 = pd.read_csv(ROOT / "submissions" / "exp007_v2.csv")
    df_new = pd.read_csv(sub_path)
    assert np.array_equal(df_007["id"].to_numpy(int), te_ids) and np.array_equal(df_new["id"].to_numpy(int), te_ids)
    sp_corr = float(spearmanr(df_007["priority"].to_numpy(), df_new["priority"].to_numpy()).statistic)
    sel_007 = df_007["priority"].to_numpy() > 0
    sel_new = df_new["priority"].to_numpy() > 0
    both_sel = int((sel_007 & sel_new).sum())
    added = te.loc[sel_new & (~sel_007), ["id", "venue", "year", "title"]].to_dict("records")
    dropped = te.loc[sel_007 & (~sel_new), ["id", "venue", "year", "title"]].to_dict("records")

    win_row = next(r for r in top_audit if r["cand"] == win_name and r["policy"] == "FixedT55")
    rep = {
        "name": args.name,
        "cand": win_name,
        "policy": "FixedT55",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "metrics": win_row,
        "test": {
            "n_selected": int(sel_te.sum()),
            "n_total": len(sel_te),
            "mean_pb": round(float(pb_te.mean()), 5),
            "selected_by_venue": te.loc[sel_te, "venue"].value_counts().to_dict(),
            "spearman_vs_exp007_v2": round(sp_corr, 5),
            "overlap_vs_exp007_v2": both_sel,
            "added_count": len(added),
            "dropped_count": len(dropped),
            "added_vs_007_v2": added,
            "dropped_vs_007_v2": dropped,
        },
        "submission": {"path": str(sub_path.relative_to(ROOT)).replace("\\", "/"), "sha256": sha256(sub_path)},
        "env": {"python": platform.python_version(), "numpy": np.__version__, "sklearn": sklearn.__version__},
    }
    (out_dir / "report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")

    print(f"\n=== GENERATED {sub_path.name} ({win_name} + FixedT55) ===")
    print(f"  SHA256={rep['submission']['sha256']} | selected={sel_te.sum()}/596 | overlap={both_sel} (+{len(added)} / -{len(dropped)}) | spearman={sp_corr:.5f}")
    print(f"  Selected by venue: {rep['test']['selected_by_venue']}")
    top10 = np.argsort(-prio_te)[:10]
    print("  Top-10 selected:")
    for rk, j in enumerate(top10, 1):
        print(f"    #{rk:2d} id={te.iloc[j]['id']:4d} {te.iloc[j]['venue']:5s} prio={prio_te[j]:.4f} pb={pb_te[j]:.3f} | {te.iloc[j]['title'][:52]}")

    rc_val = subprocess.call([sys.executable, str(ROOT / "tools" / "validate_submission.py"), str(sub_path), "--test", str(ROOT / "data" / "raw" / "Test.csv")])
    assert rc_val == 0, f"validate_submission.py failed with rc={rc_val}"
    print(f"Done in {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        raise SystemExit(main())
