"""Build and validate submissions/exp016_v1.csv (`S10_m3dual15_eg35@54`).

    .venv-gpu\\Scripts\\python.exe -m scripts.build_exp016_submission [--dry-run]

Clean non-negative linear/logit blend on top of `exp013_v1`:
  - pb = expit(0.85 * z13 + 0.15 * (0.65 * z(ctx_iw_bge_m3) + 0.35 * z(joint_iw_bge_m3)))
  - eg = 0.65 * g13 + 0.35 * (0.70 * g_ciw_w5 + 0.30 * eg(joint_iw_bge_m3))
  - selection threshold = 0.54 (0% S2-TLDR, 0% C&S, 0% 1-level OOF stacking, 0 Invited Talks)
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
from src.data import ROOT, load_all, sha256
from src.metric import score_arrays
from src.models import CompactQ10Residual
from src.validation import SEEDS


def _eval_testw_nokr24_t(
    ia: np.ndarray,
    ya: np.ndarray,
    sa: np.ndarray,
    fa: np.ndarray,
    va: np.ndarray,
    nokr24_mask: np.ndarray,
    pb: np.ndarray,
    eg: np.ndarray,
    thr: float = 0.54,
) -> float:
    rng = np.random.default_rng(123)
    target = {"cav": 110, "lics": 94, "kr": 76, "lpnmr": 18}
    sc = []
    for s in SEEDS:
        ms = (sa == s) & nokr24_mask
        for f in range(5):
            mv = ms & (fa == f)
            vf = va[mv]
            idf_v = ia[mv]
            yf = ya[mv]
            prf = to_priority_notie(eg[mv], pb[mv] >= thr)
            vp = {v: np.where(vf == v)[0] for v in target}
            for _ in range(20):
                picks = np.concatenate(
                    [rng.choice(vp[v], size=min(c, len(vp[v])), replace=len(vp[v]) < c) for v, c in target.items()]
                )
                sc.append(score_arrays(idf_v[picks], prf[picks], yf[picks])[0])
    return float(np.mean(sc))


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
    sa = idf["seed"].to_numpy(int)
    fa = idf["fold"].to_numpy(int)
    ia = idf["id"].to_numpy(int)
    ya = E4["label"].to_numpy(int)
    yb = (ya > 1).astype(int)
    va = E4["venue"].astype(str).to_numpy()
    nokr24_mask = np.array([not (tr_ven_map[int(i)] == "kr" and tr_yr_map[int(i)] >= 2024) for i in ia], dtype=bool)

    def lz(v):
        return logit(np.clip(np.asarray(v, dtype=np.float64), 1e-6, 1.0 - 1e-6))

    def ld_pkl(s):
        return pd.read_pickle(OUT / f"{s}_oof.pkl").loc[idx], _align_test_dict(dict(np.load(OUT / f"test_pred_{s}.npz")), te_ids, s)

    def ld_csv(s):
        return pd.read_csv(OUT / f"{s}_oof.csv").set_index(["seed", "fold", "id"]).loc[idx], _align_test_dict(dict(np.load(OUT / f"test_pred_{s}.npz")), te_ids, s)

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

    ciw = {k: ld_csv(k) for k in CTX_IW_ALL}
    jm3_df, jm3_te = ld_csv("joint_iw_bge_m3")

    z_e4, g_e4, zt_e4, gt_e4 = lz(E4["pb"]), E4["eg"].to_numpy(float), lz(e4_te["pb"]), np.asarray(e4_te["eg"], float)
    z_ctx3 = np.mean([lz(d["pb"]) for d, _ in ctx_old.values()], 0)
    g_ctx3 = np.mean([d["eg"].to_numpy(float) for d, _ in ctx_old.values()], 0)
    zt_ctx3 = np.mean([lz(t["pb"]) for _, t in ctx_old.values()], 0)
    gt_ctx3 = np.mean([np.asarray(t["eg"], float) for _, t in ctx_old.values()], 0)

    def make_base(j_pairs, eq_pairs):
        z_j = sum(w * lz(d["pb"]) for w, (d, _) in j_pairs)
        g_j = sum(w * d["eg"].to_numpy(float) for w, (d, _) in j_pairs)
        zt_j = sum(w * lz(t["pb"]) for w, (_, t) in j_pairs)
        gt_j = sum(w * np.asarray(t["eg"], float) for w, (_, t) in j_pairs)

        z_eq = sum(w * lz(d["pb"]) for w, (d, _) in eq_pairs)
        g_eq = sum(w * d["eg"].to_numpy(float) for w, (d, _) in eq_pairs)
        zt_eq = sum(w * lz(t["pb"]) for w, (_, t) in eq_pairs)
        gt_eq = sum(w * np.asarray(t["eg"], float) for w, (_, t) in eq_pairs)

        z = 0.97 * (0.25 * z_e4 + 0.32 * z_ctx3 + 0.05 * lz(sp_df["pb"]) + 0.18 * z_j + 0.15 * z_eq + 0.05 * lz(kn_df["pb"]) + 0.20 * zq) + 0.03 * lz(sl_df["pb"])
        g = 0.97 * (0.25 * g_e4 + 0.32 * g_ctx3 + 0.05 * sp_df["eg"].to_numpy(float) + 0.18 * g_j + 0.15 * g_eq + 0.05 * kn_df["eg"].to_numpy(float) + 0.23 * gq) + 0.03 * sl_df["eg"].to_numpy(float)
        zt = 0.97 * (0.25 * zt_e4 + 0.32 * zt_ctx3 + 0.05 * lz(sp_te["pb"]) + 0.18 * zt_j + 0.15 * zt_eq + 0.05 * lz(kn_te["pb"]) + 0.20 * zqt) + 0.03 * lz(sl_te["pb"])
        gt = 0.97 * (0.25 * gt_e4 + 0.32 * gt_ctx3 + 0.05 * np.asarray(sp_te["eg"], float) + 0.18 * gt_j + 0.15 * np.asarray(eq_pairs[0][1][1]["eg"], float) + 0.05 * np.asarray(kn_te["eg"], float) + 0.23 * gqt) + 0.03 * np.asarray(sl_te["eg"], float)
        return z, g, zt, gt

    j11_pairs = [(0.4, (j11_sp, j11_spt)), (0.4, (j11_bg, j11_bgt)), (0.2, (j11_e5, j11_e5t))]
    z11, g11, zt11, gt11 = make_base(j11_pairs, [(1.0, (eq12_df, eq12_te))])
    z13, g13, zt13, gt13 = make_base(j11_pairs, [(1.0, (eq13_df, eq13_te))])
    pb11, pbt11 = _prob(z11), _prob(zt11)
    pb13, pbt13 = _prob(z13), _prob(zt13)

    old11 = pd.read_csv(ROOT / "submissions" / "exp011_v2.csv")
    old13 = pd.read_csv(ROOT / "submissions" / "exp013_v1.csv")
    assert np.array_equal(old11["id"].to_numpy(int), te_ids) and np.array_equal(old13["id"].to_numpy(int), te_ids)
    diff11 = float(np.abs(to_priority_notie(gt11, pbt11 >= 0.55, check_notie=True) - old11["priority"].to_numpy()).max())
    diff13 = float(np.abs(to_priority_notie(gt13, pbt13 >= 0.55, check_notie=True) - old13["priority"].to_numpy()).max())
    print(f"[SANITY] exp011_v2 max|diff|={diff11:.2e} | exp013_v1 max|diff|={diff13:.2e}", flush=True)
    assert diff11 < 1e-5 and diff13 < 1e-5, f"Reproduction mismatch! diff11={diff11}, diff13={diff13}"

    # Build EXP-016 v1: S10_m3dual15_eg35@54
    zm3_c = lz(ciw["ctx_iw_bge_m3"][0]["pb"])
    ztm3_c = lz(ciw["ctx_iw_bge_m3"][1]["pb"])
    zm3_j = lz(jm3_df["pb"])
    ztm3_j = lz(jm3_te["pb"])

    zm3_2 = 0.65 * zm3_c + 0.35 * zm3_j
    ztm3_2 = 0.65 * ztm3_c + 0.35 * ztm3_j

    ws_c = {"ctx_iw_e5_large": 0.25, "ctx_iw_bge_m3": 0.25, "ctx_iw_specter2": 0.25, "ctx_iw_scibert": 0.125, "ctx_iw_bge_large": 0.125}
    g_ciw = sum(ws_c[k] * ciw[k][0]["eg"].to_numpy(float) for k in CTX_IW_ALL)
    gt_ciw = sum(ws_c[k] * np.asarray(ciw[k][1]["eg"], float) for k in CTX_IW_ALL)
    g_exp16 = 0.70 * g_ciw + 0.30 * jm3_df["eg"].to_numpy(float)
    gt_exp16 = 0.70 * gt_ciw + 0.30 * np.asarray(jm3_te["eg"], float)

    thr = 0.54
    z_v1 = 0.85 * z13 + 0.15 * zm3_2
    zt_v1 = 0.85 * zt13 + 0.15 * ztm3_2
    pb_v1, pbt_v1 = _prob(z_v1), _prob(zt_v1)
    g_v1 = 0.65 * g13 + 0.35 * g_exp16
    gt_v1 = 0.65 * gt13 + 0.35 * gt_exp16

    # Evaluate full metrics vs exp013_v1
    _, _, _, arr13 = _eval_qr_t(pb13, g13, sa, fa, ia, ya, 0.55)
    h, q, r, arr = _eval_qr_t(pb_v1, g_v1, sa, fa, ia, ya, thr)
    sm = _eval_smootht_shift(pb_v1, g_v1, sa, fa, ia, ya, shift=thr - 0.55)
    n24 = _eval_nokr24_t(pb_v1, g_v1, sa, fa, ia, ya, nokr24_mask, thr)
    twn = _eval_testw_nokr24_t(ia, ya, sa, fa, va, nokr24_mask, pb_v1, g_v1, thr)
    auc = float(roc_auc_score(yb, pb_v1))
    n24_auc = float(roc_auc_score(yb[nokr24_mask], pb_v1[nokr24_mask]))
    lics_auc = float(roc_auc_score(yb[va == "lics"], pb_v1[va == "lics"]))

    df13 = E4.copy(); df13["pb"] = pb13; df13["eg"] = g13
    dfc = E4.copy(); dfc["pb"] = np.clip(pb_v1 + (0.55 - thr), 1e-6, 1.0 - 1e-6); dfc["eg"] = g_v1
    wr13, _ = subsample_298_win_rate(dfc, df13, policy="FixedT55", n_draws=500)

    prio13 = old13["priority"].to_numpy(float)
    sel13 = prio13 > 0
    prio = to_priority_notie(gt_v1, pbt_v1 >= thr, check_notie=True)
    sel = prio > 0
    added = sorted([int(x) for x in te_ids[sel & ~sel13]])
    dropped = sorted([int(x) for x in te_ids[~sel & sel13]])
    assert 1581 not in added, "Invited Talk id=1581 must not be added!"
    assert int(sel.sum()) == 358 and added == [884, 937, 983, 1851, 2514, 2987] and dropped == [1989, 2848], (
        f"Unexpected Test diff: Te={int(sel.sum())}, +{added}, -{dropped}"
    )

    sp_all = float(spearmanr(prio13, prio).statistic)
    sp_ov = float(spearmanr(prio13[sel & sel13], prio[sel & sel13]).statistic)
    seed_wins = int((arr.reshape(3, 5).mean(axis=1) > arr13.reshape(3, 5).mean(axis=1)).sum())
    fold_wins = int((arr > arr13).sum())
    d13 = float((arr - arr13).mean())

    print(
        f"\n[exp016_v1] FixedT54={h:.5f} (Q={q:.5f}, R={r:.5f}) | d13={d13:+.5f} ({seed_wins}/3s, {fold_wins}/15f) "
        f"| SmT={sm:.5f} | NoKR24={n24:.5f} | TestW_NoKR24={twn:.5f} | w13={wr13*100:.1f}%\n"
        f"            AUC={auc:.4f} (NoKR24_AUC={n24_auc:.4f}, lics={lics_auc:.4f}) "
        f"| Te={int(sel.sum())}/596 (+{added}/-{dropped}, Sp={sp_all:.5f}/{sp_ov:.5f})",
        flush=True,
    )

    if args.dry_run:
        return 0

    sub_p = ROOT / "submissions" / "exp016_v1.csv"
    assert not sub_p.exists(), f"{sub_p} already exists!"
    with open(sub_p, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("id,priority\n")
        for pid, val in zip(te_ids, prio):
            fh.write(f"{int(pid)},{val:.6f}\n")

    od = ROOT / "outputs" / "exp016_v1"
    od.mkdir(parents=True, exist_ok=True)
    np.savez(od / "test_predictions.npz", id=te_ids, pb=pbt_v1, eg=gt_v1, sel=sel.astype(np.int8))

    rc = subprocess.call([sys.executable, str(ROOT / "tools" / "validate_submission.py"), str(sub_p), "--test", str(ROOT / "data" / "raw" / "Test.csv")])
    assert rc == 0, f"Validator failed for {sub_p}"

    digest = sha256(sub_p)
    rep = {
        "name": "exp016_v1",
        "formula": "S10_m3dual15_eg35@54",
        "sha256": digest,
        "threshold": thr,
        "cv_fixed_t54": round(h, 5),
        "cv_q": round(q, 5),
        "cv_r": round(r, 5),
        "cv_smooth_t": round(sm, 5),
        "cv_nokr24_t54": round(n24, 5),
        "cv_testw_nokr24_t54": round(twn, 5),
        "cv_auc": round(auc, 5),
        "cv_nokr24_auc": round(n24_auc, 5),
        "cv_lics_auc": round(lics_auc, 5),
        "delta_vs_exp013_v1": round(d13, 5),
        "seed_wins_vs_exp013_v1": seed_wins,
        "fold_wins_vs_exp013_v1": fold_wins,
        "win298_vs_exp013_v1": round(wr13, 4),
        "test_selected": int(sel.sum()),
        "added_vs_exp013_v1": added,
        "dropped_vs_exp013_v1": dropped,
        "spearman_all_vs_exp013_v1": round(sp_all, 5),
        "spearman_overlap_vs_exp013_v1": round(sp_ov, 5),
        "n_ties": 0,
    }
    (od / "report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8", newline="\n")
    print(f"WROTE {sub_p.name} sha256={digest} -> VALID", flush=True)
    return 0


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        raise SystemExit(main())
