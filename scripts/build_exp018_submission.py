"""Build and validate submissions/exp018_v{1,2,3}.csv (Multi-Arch `joint_abs_text` 0% PL + IW + Snapshot).

    .venv-gpu\\Scripts\\python.exe -m scripts.build_exp018_submission [--dry-run]

Candidates (benchmarked vs `exp017_v1 = 0.68027`):
  - exp018_v1 (`E4_a1_10e5_eg10gte@542`, Primary — Record CV 0.63909 / TWN 0.63834):
      pb = `has_abs=1`: `0.90 * z17 + 0.10 * z_e5_sf`; `has_abs=0`: exact `z17`
      eg = `0.90 * g17 + 0.10 * g_gte`, thr=0.542 (`361/596`, `+4/-1` vs `exp017_v1`, 0 `abs=0` adds)
  - exp018_v2 (`E0b_pb0_eg15_gte@54`, Ultra-Safe Zero-Selection-Risk):
      pb = exact `z17` (`358/596`, `+0/-0` vs `exp017_v1`, 0 traps)
      eg = `0.85 * g17 + 0.15 * g_gte`, thr=0.540
  - exp018_v3 (`E8_a1_10e5_05sp2_eg10gte@54`, Peak SmoothT 0.63788 + SPECTER2 Sci Diversity):
      pb = `has_abs=1`: `0.85 * z17 + 0.10 * z_e5_sf + 0.05 * z_sp2_sf`; `has_abs=0`: exact `z17`
      eg = `0.90 * g17 + 0.10 * g_gte`, thr=0.540 (`363/596`, `+7/-2` vs `exp017_v1`, 0 `abs=0` adds)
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
from research.exp017_audit_local import EXP017_RICH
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

    df18t = pd.read_csv(ROOT / "data" / "interim" / "exp018_texts.csv")
    ha_map = dict(zip(df18t["id"].astype(int), df18t["has_abs"].astype(int)))
    ha_mask = np.array([ha_map[int(i)] == 1 for i in ia], dtype=bool)
    te_ha_mask = np.array([ha_map[int(i)] == 1 for i in te_ids], dtype=bool)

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
    e17 = {k: ld_csv(k) for k in EXP017_RICH}
    e5_df, e5_te = ld_csv("j18_e5_large")
    gte_df, gte_te = ld_csv("j18_gte_large")
    sp2_df, sp2_te = ld_csv("j18_specter2")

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

    z16 = 0.85 * z13 + 0.15 * (0.65 * lz(ciw["ctx_iw_bge_m3"][0]["pb"]) + 0.35 * lz(jm3_df["pb"]))
    zt16 = 0.85 * zt13 + 0.15 * (0.65 * lz(ciw["ctx_iw_bge_m3"][1]["pb"]) + 0.35 * lz(jm3_te["pb"]))
    g16 = 0.65 * g13 + 0.35 * (0.70 * g_ciw + 0.30 * jm3_df["eg"].to_numpy(float))
    gt16 = 0.65 * gt13 + 0.35 * (0.70 * gt_ciw + 0.30 * np.asarray(jm3_te["eg"], float))

    g_e17_rich = np.mean([e17[k][0]["eg"].to_numpy(float) for k in EXP017_RICH], 0)
    gt_e17_rich = np.mean([np.asarray(e17[k][1]["eg"], float) for k in EXP017_RICH], 0)
    z17, g17 = z16.copy(), 0.65 * g16 + 0.35 * g_e17_rich
    zt17, gt17 = zt16.copy(), 0.65 * gt16 + 0.35 * gt_e17_rich

    pb13, pbt13 = _prob(z13), _prob(zt13)
    pb16, pbt16 = _prob(z16), _prob(zt16)
    pb17, pbt17 = _prob(z17), _prob(zt17)

    old13 = pd.read_csv(ROOT / "submissions" / "exp013_v1.csv")
    old16 = pd.read_csv(ROOT / "submissions" / "exp016_v1.csv")
    old17 = pd.read_csv(ROOT / "submissions" / "exp017_v1.csv")
    assert np.array_equal(old13["id"].to_numpy(int), te_ids)
    assert np.array_equal(old16["id"].to_numpy(int), te_ids)
    assert np.array_equal(old17["id"].to_numpy(int), te_ids)
    diff13 = float(np.abs(to_priority_notie(gt13, pbt13 >= 0.55, check_notie=True) - old13["priority"].to_numpy()).max())
    diff16 = float(np.abs(to_priority_notie(gt16, pbt16 >= 0.54, check_notie=True) - old16["priority"].to_numpy()).max())
    diff17 = float(np.abs(to_priority_notie(gt17, pbt17 >= 0.54, check_notie=True) - old17["priority"].to_numpy()).max())
    print(f"[SANITY] exp013_v1={diff13:.2e} | exp016_v1={diff16:.2e} | exp017_v1={diff17:.2e}", flush=True)
    assert diff13 < 1e-5 and diff16 < 1e-5 and diff17 < 1e-5, f"Reproduction mismatch: {diff13}, {diff16}, {diff17}"

    # Shift-free OOF logit alignment (zero leakage)
    off_e5 = float((lz(e5_df["pb"]) - z17).mean())
    z_e5, zt_e5 = lz(e5_df["pb"]) - off_e5, lz(e5_te["pb"]) - off_e5
    off_sp2 = float((lz(sp2_df["pb"]) - z17).mean())
    z_sp2, zt_sp2 = lz(sp2_df["pb"]) - off_sp2, lz(sp2_te["pb"]) - off_sp2
    g_gte, gt_gte = gte_df["eg"].to_numpy(float), np.asarray(gte_te["eg"], float)
    print(f"[ALIGN] off_e5={off_e5:+.6f} | off_sp2={off_sp2:+.6f}", flush=True)

    candidates = [
        (
            "exp018_v1",
            "E4_a1_10e5_eg10gte@542",
            (
                np.where(ha_mask, 0.90 * z17 + 0.10 * z_e5, z17),
                0.90 * g17 + 0.10 * g_gte,
                np.where(te_ha_mask, 0.90 * zt17 + 0.10 * zt_e5, zt17),
                0.90 * gt17 + 0.10 * gt_gte,
            ),
            0.542,
        ),
        (
            "exp018_v2",
            "E0b_pb0_eg15_gte@54",
            (
                z17,
                0.85 * g17 + 0.15 * g_gte,
                zt17,
                0.85 * gt17 + 0.15 * gt_gte,
            ),
            0.540,
        ),
        (
            "exp018_v3",
            "E8_a1_10e5_05sp2_eg10gte@54",
            (
                np.where(ha_mask, 0.85 * z17 + 0.10 * z_e5 + 0.05 * z_sp2, z17),
                0.90 * g17 + 0.10 * g_gte,
                np.where(te_ha_mask, 0.85 * zt17 + 0.10 * zt_e5 + 0.05 * zt_sp2, zt17),
                0.90 * gt17 + 0.10 * gt_gte,
            ),
            0.540,
        ),
    ]

    _, _, _, arr17 = _eval_qr_t(pb17, g17, sa, fa, ia, ya, 0.54)
    arr17_s = arr17.reshape(3, 5).mean(axis=1)
    df17_sh = E4.copy()
    df17_sh["pb"] = np.clip(pb17 + 0.01, 1e-6, 1.0 - 1e-6)
    df17_sh["eg"] = g17
    prio17 = old17["priority"].to_numpy(float)
    sel17 = prio17 > 0

    for name, formula, (z, g, zt, gt), thr in candidates:
        pb, pbt = _prob(z), _prob(zt)
        h, q, r, arr = _eval_qr_t(pb, g, sa, fa, ia, ya, thr)
        sm = _eval_smootht_shift(pb, g, sa, fa, ia, ya, shift=thr - 0.55)
        n24 = _eval_nokr24_t(pb, g, sa, fa, ia, ya, nokr24_mask, thr)
        twn = _eval_testw_nokr24_t(ia, ya, sa, fa, va, nokr24_mask, pb, g, thr)
        auc = float(roc_auc_score(yb, pb))
        n24_auc = float(roc_auc_score(yb[nokr24_mask], pb[nokr24_mask]))
        lics_auc = float(roc_auc_score(yb[va == "lics"], pb[va == "lics"]))

        dfc = E4.copy()
        dfc["pb"] = np.clip(pb + (0.55 - thr), 1e-6, 1.0 - 1e-6)
        dfc["eg"] = g
        wr17, _ = subsample_298_win_rate(dfc, df17_sh, policy="FixedT55", n_draws=500)

        prio = to_priority_notie(gt, pbt >= thr, check_notie=True)
        sel = prio > 0
        added17 = sorted([int(x) for x in te_ids[sel & ~sel17]])
        dropped17 = sorted([int(x) for x in te_ids[~sel & sel17]])
        add_a0 = int((sel & ~sel17 & ~te_ha_mask).sum())
        sp_all17 = float(spearmanr(prio17, prio).statistic)
        sp_ov17 = float(spearmanr(prio17[sel & sel17], prio[sel & sel17]).statistic)
        sw17 = int((arr.reshape(3, 5).mean(axis=1) > arr17_s).sum())
        fw17 = int((arr > arr17).sum())
        d17 = float((arr - arr17).mean())

        print(
            f"\n[{name} | {formula}] thr={thr:.3f} | FixedT={h:.5f} (Q={q:.5f}, R={r:.5f}) | d17={d17:+.5f} ({sw17}/3s, {fw17}/15f) "
            f"| SmT={sm:.5f} | NoKR24={n24:.5f} | TestW_NoKR24={twn:.5f} | w17={wr17*100:.1f}%\n"
            f"            AUC={auc:.4f} (N24A={n24_auc:.4f}, lics={lics_auc:.4f}) "
            f"| Te={int(sel.sum())}/596 (+{len(added17)}/-{len(dropped17)} vs exp017_v1, a0:+{add_a0}, Sp={sp_all17:.5f}/{sp_ov17:.5f})",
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

        rc = subprocess.call(
            [sys.executable, str(ROOT / "tools" / "validate_submission.py"), str(sub_p), "--test", str(ROOT / "data" / "raw" / "Test.csv")]
        )
        assert rc == 0, f"Validator failed for {sub_p}"

        digest = sha256(sub_p)
        rep = {
            "name": name,
            "formula": formula,
            "sha256": digest,
            "thr": thr,
            "off_e5": round(off_e5, 6),
            "off_sp2": round(off_sp2, 6),
            "fixed_t": round(h, 5),
            "q": round(q, 5),
            "r": round(r, 5),
            "smooth_t": round(sm, 5),
            "nokr24": round(n24, 5),
            "testw_nokr24": round(twn, 5),
            "auc": round(auc, 5),
            "nokr24_auc": round(n24_auc, 5),
            "lics": round(lics_auc, 5),
            "d17": round(d17, 5),
            "seed_wins_17": sw17,
            "fold_wins_17": fw17,
            "w298_17": round(wr17, 4),
            "te_sel": int(sel.sum()),
            "added_17": added17,
            "dropped_17": dropped17,
            "add_a0": add_a0,
            "sp_all_17": round(sp_all17, 5),
            "sp_overlap_17": round(sp_ov17, 5),
        }
        (od / "report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8", newline="\n")
        print(f"            Saved {sub_p} (sha256={digest[:16]}...)", flush=True)

    return 0


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        raise SystemExit(main())
