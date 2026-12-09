"""Build and validate submissions/exp015_v1.csv and submissions/exp015_v2.csv.

    .venv-gpu\\Scripts\\python.exe -m scripts.build_exp015_submission [--dry-run]

Candidates:
  - exp015_v1 (C3_A2+CS08+eg_B4):
      pb = EXP-015 `A2` (`xf_pl_specter2` + `joint_pl_bge_large` + `xf_pl_e5_large`, `0.075*eq12 + 0.075*eq13`)
           + C&S residual prop (`W_full_OA_Proc`, lam=0.08, strictly masked per fold)
      eg = 0.50*(base_eg + 0.08*cs_rg) + 0.25*exp015_eg_meta + 0.25*(0.5*exp010_tabicl_meta + 0.5*exp010_tabpfn_meta)
  - exp015_v2 (C1_exp013_pb+eg_B4):
      pb = exact `exp013_v1` selection (`+0/-0` flip risk vs #2 LB `0.67799`)
      eg = 0.50*g_exp013 + 0.25*exp015_eg_meta + 0.25*(0.5*exp010_tabicl_meta + 0.5*exp010_tabpfn_meta)
"""
from __future__ import annotations

import argparse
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
from research.exp008_llm_emb_cv import INTERIM, subsample_298_win_rate
from research.exp012a_s2_tabular_cv import _venue_reweighted_t55
from research.exp015_audit_local import _cs_residual_prop, _eval_nokr24_t55, _eval_qr_t55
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
from src.data import ROOT, load_all, sha256
from src.features_openalex import OpenAlexIndex
from src.models import CompactQ10Residual


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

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
    sa, fa, ia, ya = idf["seed"].to_numpy(int), idf["fold"].to_numpy(int), idf["id"].to_numpy(int), E4["label"].to_numpy(int)
    yb = (ya > 1).astype(int)
    nokr24_mask = np.array([not (tr_ven_map[int(i)] == "kr" and tr_yr_map[int(i)] >= 2024) for i in ia], dtype=bool)

    def lz(v): return logit(np.clip(np.asarray(v, dtype=np.float64), 1e-6, 1.0 - 1e-6))
    def ld_pkl(s):
        return pd.read_pickle(OUT / f"{s}_oof.pkl").loc[idx], _align_test_dict(dict(np.load(OUT / f"test_pred_{s}.npz")), te_ids, s)
    def ld_csv(s):
        return pd.read_csv(OUT / f"{s}_oof.csv").set_index(["seed", "fold", "id"]).loc[idx], _align_test_dict(dict(np.load(OUT / f"test_pred_{s}.npz")), te_ids, s)

    e4_te = _align_test_dict(dict(np.load(ROOT / "outputs" / "exp004_ft_ens_v1" / "test_predictions.npz")), te_ids, "E4")
    ctx = {k: (d, _align_test_dict(t, te_ids, k)) for k, (d, t) in discover_ctx_models(idx, E4, require_test=True, min_oof_auc=0.78).items()}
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
    x15_e5, x15_e5t = ld_csv("xf_pl_e5_large")

    tab_icl_df, tab_icl_te = ld_csv("exp010_tabicl_meta")
    tab_pfn_df, tab_pfn_te = ld_csv("exp010_tabpfn_meta")
    egm_df, egm_te = ld_pkl("exp015_eg_meta")

    z_e4, g_e4, zt_e4, gt_e4 = lz(E4["pb"]), E4["eg"].to_numpy(float), lz(e4_te["pb"]), np.asarray(e4_te["eg"], float)
    z_ctx = np.mean([lz(d["pb"]) for d, _ in ctx.values()], 0)
    g_ctx = np.mean([d["eg"].to_numpy(float) for d, _ in ctx.values()], 0)
    zt_ctx = np.mean([lz(t["pb"]) for _, t in ctx.values()], 0)
    gt_ctx = np.mean([np.asarray(t["eg"], float) for _, t in ctx.values()], 0)

    def make_base(j_pairs, eq_pairs):
        z_j = sum(w * lz(d["pb"]) for w, (d, _) in j_pairs)
        g_j = sum(w * d["eg"].to_numpy(float) for w, (d, _) in j_pairs)
        zt_j = sum(w * lz(t["pb"]) for w, (_, t) in j_pairs)
        gt_j = sum(w * np.asarray(t["eg"], float) for w, (_, t) in j_pairs)

        z_eq = sum(w * lz(d["pb"]) for w, (d, _) in eq_pairs)
        g_eq = sum(w * d["eg"].to_numpy(float) for w, (d, _) in eq_pairs)
        zt_eq = sum(w * lz(t["pb"]) for w, (_, t) in eq_pairs)
        gt_eq = sum(w * np.asarray(t["eg"], float) for w, (_, t) in eq_pairs)

        z = 0.97 * (0.25 * z_e4 + 0.32 * z_ctx + 0.05 * lz(sp_df["pb"]) + 0.18 * z_j + 0.15 * z_eq + 0.05 * lz(kn_df["pb"]) + 0.20 * zq) + 0.03 * lz(sl_df["pb"])
        g = 0.97 * (0.25 * g_e4 + 0.32 * g_ctx + 0.05 * sp_df["eg"].to_numpy(float) + 0.18 * g_j + 0.15 * g_eq + 0.05 * kn_df["eg"].to_numpy(float) + 0.23 * gq) + 0.03 * sl_df["eg"].to_numpy(float)
        zt = 0.97 * (0.25 * zt_e4 + 0.32 * zt_ctx + 0.05 * lz(sp_te["pb"]) + 0.18 * zt_j + 0.15 * zt_eq + 0.05 * lz(kn_te["pb"]) + 0.20 * zqt) + 0.03 * lz(sl_te["pb"])
        gt = 0.97 * (0.25 * gt_e4 + 0.32 * gt_ctx + 0.05 * np.asarray(sp_te["eg"], float) + 0.18 * gt_j + 0.15 * gt_eq + 0.05 * np.asarray(kn_te["eg"], float) + 0.23 * gqt) + 0.03 * np.asarray(sl_te["eg"], float)
        return _prob(z), g, _prob(zt), gt

    # Sanity check exact reproduction of exp011_v2 and exp013_v1
    j11_pairs = [(0.4, (j11_sp, j11_spt)), (0.4, (j11_bg, j11_bgt)), (0.2, (j11_e5, j11_e5t))]
    pb11, g11, pbt11, gt11 = make_base(j11_pairs, [(1.0, (eq12_df, eq12_te))])
    pb13, g13, pbt13, gt13 = make_base(j11_pairs, [(1.0, (eq13_df, eq13_te))])

    old11 = pd.read_csv(ROOT / "submissions" / "exp011_v2.csv")
    old13 = pd.read_csv(ROOT / "submissions" / "exp013_v1.csv")
    assert np.array_equal(old11["id"].to_numpy(int), te_ids) and np.array_equal(old13["id"].to_numpy(int), te_ids)
    diff11 = float(np.abs(to_priority_notie(gt11, pbt11 >= 0.55, check_notie=True) - old11["priority"].to_numpy()).max())
    diff13 = float(np.abs(to_priority_notie(gt13, pbt13 >= 0.55, check_notie=True) - old13["priority"].to_numpy()).max())
    print(f"[SANITY] exp011_v2 max|diff|={diff11:.2e} | exp013_v1 max|diff|={diff13:.2e}", flush=True)
    assert diff11 < 1e-5 and diff13 < 1e-5, f"Reproduction mismatch! diff11={diff11}, diff13={diff13}"

    # Build EXP-015 v1 & v2
    oa_idx = OpenAlexIndex.build(all_meta)
    _, W_full = build_affinity_graphs(oa_idx)
    g_tab = 0.5 * tab_icl_df["eg"].to_numpy(float) + 0.5 * tab_pfn_df["eg"].to_numpy(float)
    gt_tab = 0.5 * np.asarray(tab_icl_te["eg"], float) + 0.5 * np.asarray(tab_pfn_te["eg"], float)
    g_em = egm_df["eg"].to_numpy(float)
    gt_em = np.asarray(egm_te["eg"], float)

    # v1: A2 + C&S(W_full, lam=0.08) + B4 eg
    j15_pairs = [(0.4, (x15_sp, x15_spt)), (0.4, (j11_bg, j11_bgt)), (0.2, (x15_e5, x15_e5t))]
    pb_a2, g_a2, pbt_a2, gt_a2 = make_base(j15_pairs, [(0.5, (eq12_df, eq12_te)), (0.5, (eq13_df, eq13_te))])
    rp, rg, rpt, rgt = _cs_residual_prop(W_full, oa_idx, pb_a2, g_a2, sa, fa, ia, ya, tr, te, pbt_a2, gt_a2)
    pb_v1 = _prob(lz(pb_a2) + 0.08 * rp)
    g_v1 = 0.50 * (g_a2 + 0.08 * rg) + 0.25 * g_em + 0.25 * g_tab
    pbt_v1 = _prob(lz(pbt_a2) + 0.08 * rpt)
    gt_v1 = 0.50 * (gt_a2 + 0.08 * rgt) + 0.25 * gt_em + 0.25 * gt_tab

    # v2: exp013_v1 pb + B4 eg
    pb_v2 = pb13
    g_v2 = 0.50 * g13 + 0.25 * g_em + 0.25 * g_tab
    pbt_v2 = pbt13
    gt_v2 = 0.50 * gt13 + 0.25 * gt_em + 0.25 * gt_tab

    df13 = E4.copy(); df13["pb"] = pb13; df13["eg"] = g13
    df11 = E4.copy(); df11["pb"] = pb11; df11["eg"] = g11
    _, _, _, arr13 = _eval_qr_t55(pb13, g13, sa, fa, ia, ya)
    prio13 = old13["priority"].to_numpy(float)
    sel13 = prio13 > 0

    for name, (pbo, ego, pbt, egt) in [("exp015_v1", (pb_v1, g_v1, pbt_v1, gt_v1)), ("exp015_v2", (pb_v2, g_v2, pbt_v2, gt_v2))]:
        h, q, r, arr = _eval_qr_t55(pbo, ego, sa, fa, ia, ya)
        sm = _eval_smooth_t(pbo, ego, sa, fa, ia, ya)
        dfc = E4.copy(); dfc["pb"] = pbo; dfc["eg"] = ego
        tw = _venue_reweighted_t55(dfc)
        nkr = _eval_nokr24_t55(pbo, ego, sa, fa, ia, ya, nokr24_mask)
        auc = float(roc_auc_score(yb, pbo))
        wr13, _ = subsample_298_win_rate(dfc, df13, policy="FixedT55", n_draws=300)
        wr11, _ = subsample_298_win_rate(dfc, df11, policy="FixedT55", n_draws=300)
        prio = to_priority_notie(egt, pbt >= 0.55, check_notie=True)
        sel = prio > 0
        added = [int(x) for x in te_ids[sel & ~sel13]]
        dropped = [int(x) for x in te_ids[~sel & sel13]]
        sp_all = float(spearmanr(prio13, prio).statistic)
        sp_ov = float(spearmanr(prio13[sel & sel13], prio[sel & sel13]).statistic)
        print(
            f"\n[{name}] T55={h:.5f} (Q={q:.5f}, R={r:.5f}) | SmT={sm:.5f} | TestW={tw:.5f} | NoKR24={nkr:.5f} "
            f"| d13={float((arr - arr13).mean()):+.5f} ({int((arr > arr13).sum())}/15) | w13={wr13*100:.1f}% w11={wr11*100:.1f}% | AUC={auc:.4f} "
            f"| Te={int(sel.sum())}/596 (+{added}/-{dropped}, Sp={sp_all:.5f}/{sp_ov:.5f})"
        )
        if args.dry_run:
            continue

        sub_p = ROOT / "submissions" / f"{name}.csv"
        assert not sub_p.exists(), f"{sub_p} already exists!"
        with open(sub_p, "w", encoding="utf-8", newline="\n") as fh:
            fh.write("id,priority\n")
            for pid, val in zip(te_ids, prio):
                fh.write(f"{int(pid)},{val:.6f}\n")

        od = ROOT / "outputs" / name
        od.mkdir(parents=True, exist_ok=True)
        np.savez(od / "test_predictions.npz", id=te_ids, pb=pbt, eg=egt, sel=sel.astype(np.int8))

        rc = subprocess.call([sys.executable, str(ROOT / "tools" / "validate_submission.py"), str(sub_p), "--test", str(ROOT / "data" / "raw" / "Test.csv")])
        assert rc == 0, f"Validator failed for {sub_p}"

        digest = sha256(sub_p)
        rep = {
            "name": name,
            "sha256": digest,
            "cv_fixed_t55": round(h, 5),
            "cv_q": round(q, 5),
            "cv_r": round(r, 5),
            "cv_smooth_t": round(sm, 5),
            "cv_test_weighted_t55": round(tw, 5),
            "cv_nokr24_t55": round(nkr, 5),
            "cv_auc": round(auc, 5),
            "win298_vs_exp013_v1": round(wr13, 4),
            "win298_vs_exp011_v2": round(wr11, 4),
            "test_selected": int(sel.sum()),
            "added_vs_exp013_v1": added,
            "dropped_vs_exp013_v1": dropped,
            "spearman_all_vs_exp013_v1": round(sp_all, 5),
            "spearman_overlap_vs_exp013_v1": round(sp_ov, 5),
            "n_ties": 0,
        }
        (od / "report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8", newline="\n")
        print(f"WROTE {sub_p.name} sha256={digest[:12]}... -> VALID", flush=True)

    return 0


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        raise SystemExit(main())
