"""Build and validate submissions/exp017_v{1,2,3}.csv (Multi-Arch `0% PL` + IW).

    .venv-gpu\\Scripts\\python.exe -m scripts.build_exp017_submission [--dry-run]

Candidates (benchmarked vs `exp016_v1 = 0.68012`):
  - exp017_v1 (`D3_eg35_rich5_pb0@54`, Safe):
      pb = exact `exp016_v1` selection (`358/596`, `+0/-0` vs `exp016_v1`, 0 traps)
      eg = `0.65 * g16 + 0.35 * mean(EXP017_RICH eg)`, thr=0.54
  - exp017_v2 (`E1_B2@535_eg_all6`, Balanced Core Upgrade):
      z = `zb2` (trim E4 25%->15%, keep ctx3_0PL 25% + ciw 5% + EXP017_richW 12% + j16_m3 18%)
      g = `0.70 * gb2 + 0.30 * mean(EXP017_ALL eg)`, thr=0.535 (`365/596`, `+8/-1`)
  - exp017_v3 (`A3_16+25pct_rich5@t535`, Peak TestW_NoKR24 + AUC):
      z = `0.75 * z16 + 0.25 * mean(EXP017_RICH z)`
      g = `0.75 * g16 + 0.25 * mean(EXP017_RICH g)`, thr=0.535 (`374/596`, `+20/-4`)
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
from src.data import ROOT, load_all, sha256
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
    z_ciw = sum(ws_c[k] * lz(ciw[k][0]["pb"]) for k in CTX_IW_ALL)
    zt_ciw = sum(ws_c[k] * lz(ciw[k][1]["pb"]) for k in CTX_IW_ALL)
    g_ciw = sum(ws_c[k] * ciw[k][0]["eg"].to_numpy(float) for k in CTX_IW_ALL)
    gt_ciw = sum(ws_c[k] * np.asarray(ciw[k][1]["eg"], float) for k in CTX_IW_ALL)

    z16 = 0.85 * z13 + 0.15 * (0.65 * lz(ciw["ctx_iw_bge_m3"][0]["pb"]) + 0.35 * lz(jm3_df["pb"]))
    zt16 = 0.85 * zt13 + 0.15 * (0.65 * lz(ciw["ctx_iw_bge_m3"][1]["pb"]) + 0.35 * lz(jm3_te["pb"]))
    g16 = 0.65 * g13 + 0.35 * (0.70 * g_ciw + 0.30 * jm3_df["eg"].to_numpy(float))
    gt16 = 0.65 * gt13 + 0.35 * (0.70 * gt_ciw + 0.30 * np.asarray(jm3_te["eg"], float))
    pb13, pbt13 = _prob(z13), _prob(zt13)
    pb16, pbt16 = _prob(z16), _prob(zt16)

    old13 = pd.read_csv(ROOT / "submissions" / "exp013_v1.csv")
    old16 = pd.read_csv(ROOT / "submissions" / "exp016_v1.csv")
    assert np.array_equal(old13["id"].to_numpy(int), te_ids) and np.array_equal(old16["id"].to_numpy(int), te_ids)
    diff13 = float(np.abs(to_priority_notie(gt13, pbt13 >= 0.55, check_notie=True) - old13["priority"].to_numpy()).max())
    diff16 = float(np.abs(to_priority_notie(gt16, pbt16 >= 0.54, check_notie=True) - old16["priority"].to_numpy()).max())
    print(f"[SANITY] exp013_v1 max|diff|={diff13:.2e} | exp016_v1 max|diff|={diff16:.2e}", flush=True)
    assert diff13 < 1e-5 and diff16 < 1e-5, f"Reproduction mismatch: {diff13}, {diff16}"

    # EXP-017 building blocks
    z_e17_rich = np.mean([lz(e17[k][0]["pb"]) for k in EXP017_RICH], 0)
    zt_e17_rich = np.mean([lz(e17[k][1]["pb"]) for k in EXP017_RICH], 0)
    g_e17_rich = np.mean([e17[k][0]["eg"].to_numpy(float) for k in EXP017_RICH], 0)
    gt_e17_rich = np.mean([np.asarray(e17[k][1]["eg"], float) for k in EXP017_RICH], 0)

    g_e17_all = np.mean([e17[k][0]["eg"].to_numpy(float) for k in EXP017_ALL], 0)
    gt_e17_all = np.mean([np.asarray(e17[k][1]["eg"], float) for k in EXP017_ALL], 0)

    w17_r = {
        "rich_hard_bge_m3": 0.24,
        "rich_hard_gte_large": 0.22,
        "rich_hard_arctic_l_v2": 0.20,
        "rich_hard_me5_large": 0.22,
        "rich_hard_qwen3_06b": 0.06,
        "ctx_hard_bge_m3": 0.06,
    }
    z17_w = sum(w17_r[k] * lz(e17[k][0]["pb"]) for k in w17_r)
    zt17_w = sum(w17_r[k] * lz(e17[k][1]["pb"]) for k in w17_r)
    g17_w = sum(w17_r[k] * e17[k][0]["eg"].to_numpy(float) for k in w17_r)
    gt17_w = sum(w17_r[k] * np.asarray(e17[k][1]["eg"], float) for k in w17_r)

    z_j16_m3 = 0.85 * z_j11 + 0.15 * lz(jm3_df["pb"])
    zt_j16_m3 = 0.85 * zt_j11 + 0.15 * lz(jm3_te["pb"])
    g_j16_m3 = 0.70 * g_j11 + 0.30 * jm3_df["eg"].to_numpy(float)
    gt_j16_m3 = 0.70 * gt_j11 + 0.30 * np.asarray(jm3_te["eg"], float)

    zb2 = 0.97 * (0.15 * z_e4 + 0.25 * z_ctx3 + 0.05 * z_ciw + 0.12 * z17_w + 0.05 * lz(sp_df["pb"]) + 0.18 * z_j16_m3 + 0.15 * lz(eq13_df["pb"]) + 0.05 * lz(kn_df["pb"]) + 0.20 * zq) + 0.03 * lz(sl_df["pb"])
    gb2 = 0.97 * (0.15 * g_e4 + 0.25 * g_ctx3 + 0.05 * g_ciw + 0.12 * g17_w + 0.05 * sp_df["eg"].to_numpy(float) + 0.18 * g_j16_m3 + 0.15 * eq13_df["eg"].to_numpy(float) + 0.05 * kn_df["eg"].to_numpy(float) + 0.23 * gq) + 0.03 * sl_df["eg"].to_numpy(float)
    ztb2 = 0.97 * (0.15 * zt_e4 + 0.25 * zt_ctx3 + 0.05 * zt_ciw + 0.12 * zt17_w + 0.05 * lz(sp_te["pb"]) + 0.18 * zt_j16_m3 + 0.15 * lz(eq13_te["pb"]) + 0.05 * lz(kn_te["pb"]) + 0.20 * zqt) + 0.03 * lz(sl_te["pb"])
    gtb2 = 0.97 * (0.15 * gt_e4 + 0.25 * gt_ctx3 + 0.05 * gt_ciw + 0.12 * gt17_w + 0.05 * np.asarray(sp_te["eg"], float) + 0.18 * gt_j16_m3 + 0.15 * np.asarray(eq13_te["eg"], float) + 0.05 * np.asarray(kn_te["eg"], float) + 0.23 * gqt) + 0.03 * np.asarray(sl_te["eg"], float)

    candidates = [
        (
            "exp017_v1",
            "D3_eg35_rich5_pb0@54",
            (z16, 0.65 * g16 + 0.35 * g_e17_rich, zt16, 0.65 * gt16 + 0.35 * gt_e17_rich),
            0.54,
        ),
        (
            "exp017_v2",
            "E1_B2@535_eg_all6",
            (zb2, 0.70 * gb2 + 0.30 * g_e17_all, ztb2, 0.70 * gtb2 + 0.30 * gt_e17_all),
            0.535,
        ),
        (
            "exp017_v3",
            "A3_16+25pct_rich5@t535",
            (0.75 * z16 + 0.25 * z_e17_rich, 0.75 * g16 + 0.25 * g_e17_rich, 0.75 * zt16 + 0.25 * zt_e17_rich, 0.75 * gt16 + 0.25 * gt_e17_rich),
            0.535,
        ),
    ]

    _, _, _, arr16 = _eval_qr_t(pb16, g16, sa, fa, ia, ya, 0.54)
    arr16_s = arr16.reshape(3, 5).mean(axis=1)
    df16_sh = E4.copy(); df16_sh["pb"] = np.clip(pb16 + 0.01, 1e-6, 1.0 - 1e-6); df16_sh["eg"] = g16
    prio16 = old16["priority"].to_numpy(float)
    sel16 = prio16 > 0

    for name, formula, (z, g, zt, gt), thr in candidates:
        pb, pbt = _prob(z), _prob(zt)
        h, q, r, arr = _eval_qr_t(pb, g, sa, fa, ia, ya, thr)
        sm = _eval_smootht_shift(pb, g, sa, fa, ia, ya, shift=thr - 0.55)
        n24 = _eval_nokr24_t(pb, g, sa, fa, ia, ya, nokr24_mask, thr)
        twn = _eval_testw_nokr24_t(ia, ya, sa, fa, va, nokr24_mask, pb, g, thr)
        auc = float(roc_auc_score(yb, pb))
        n24_auc = float(roc_auc_score(yb[nokr24_mask], pb[nokr24_mask]))
        lics_auc = float(roc_auc_score(yb[va == "lics"], pb[va == "lics"]))

        dfc = E4.copy(); dfc["pb"] = np.clip(pb + (0.55 - thr), 1e-6, 1.0 - 1e-6); dfc["eg"] = g
        wr16, _ = subsample_298_win_rate(dfc, df16_sh, policy="FixedT55", n_draws=500)

        prio = to_priority_notie(gt, pbt >= thr, check_notie=True)
        sel = prio > 0
        added16 = sorted([int(x) for x in te_ids[sel & ~sel16]])
        dropped16 = sorted([int(x) for x in te_ids[~sel & sel16]])
        sp_all16 = float(spearmanr(prio16, prio).statistic)
        sp_ov16 = float(spearmanr(prio16[sel & sel16], prio[sel & sel16]).statistic)
        sw16 = int((arr.reshape(3, 5).mean(axis=1) > arr16_s).sum())
        fw16 = int((arr > arr16).sum())
        d16 = float((arr - arr16).mean())

        print(
            f"\n[{name} | {formula}] thr={thr:.3f} | FixedT={h:.5f} (Q={q:.5f}, R={r:.5f}) | d16={d16:+.5f} ({sw16}/3s, {fw16}/15f) "
            f"| SmT={sm:.5f} | NoKR24={n24:.5f} | TestW_NoKR24={twn:.5f} | w16={wr16*100:.1f}%\n"
            f"            AUC={auc:.4f} (N24A={n24_auc:.4f}, lics={lics_auc:.4f}) "
            f"| Te={int(sel.sum())}/596 (+{len(added16)}/-{len(dropped16)} vs exp016_v1, Sp={sp_all16:.5f}/{sp_ov16:.5f})",
            flush=True,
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
        np.savez(od / "test_predictions.npz", id=te_ids, pb=pbt, eg=gt, sel=sel.astype(np.int8))

        rc = subprocess.call([sys.executable, str(ROOT / "tools" / "validate_submission.py"), str(sub_p), "--test", str(ROOT / "data" / "raw" / "Test.csv")])
        assert rc == 0, f"Validator failed for {sub_p}"

        digest = sha256(sub_p)
        rep = {
            "name": name,
            "formula": formula,
            "sha256": digest,
            "threshold": thr,
            "cv_fixed_t": round(h, 5),
            "cv_q": round(q, 5),
            "cv_r": round(r, 5),
            "cv_smooth_t": round(sm, 5),
            "cv_nokr24_t": round(n24, 5),
            "cv_testw_nokr24_t": round(twn, 5),
            "cv_auc": round(auc, 5),
            "cv_nokr24_auc": round(n24_auc, 5),
            "cv_lics_auc": round(lics_auc, 5),
            "delta_vs_exp016_v1": round(d16, 5),
            "seed_wins_vs_exp016_v1": sw16,
            "fold_wins_vs_exp016_v1": fw16,
            "win298_vs_exp016_v1": round(wr16, 4),
            "test_selected": int(sel.sum()),
            "added_vs_exp016_v1": added16,
            "dropped_vs_exp016_v1": dropped16,
            "spearman_all_vs_exp016_v1": round(sp_all16, 5),
            "spearman_overlap_vs_exp016_v1": round(sp_ov16, 5),
            "n_ties": 0,
        }
        (od / "report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8", newline="\n")
        print(f"WROTE {sub_p.name} sha256={digest} -> VALID", flush=True)

    return 0


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        raise SystemExit(main())
