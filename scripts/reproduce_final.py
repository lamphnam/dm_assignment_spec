"""Reproduce and verify the final competition submissions without overwriting shipped files.

Usage:
    python -m scripts.reproduce_final [--out-dir outputs/reproduced] [--check-only]

This script:
  1. Verifies raw competition data checksums (`src.data.load_all(check=True)`).
  2. Runs the official metric scorer self-tests (`tools/score.py selftest`, T1-T9).
  3. Checks that all intermediate 15-fold OOF and full-train test prediction artifacts exist.
     (If missing, prints the exact stages in `REPRODUCE.md` required to regenerate them.)
  4. Recomputes the final ensemble and the Kaggle Top-3 final selection:
       - `exp019_v1` (best, Public 0.68095) = `G17_k19sp2_10`
       - `exp020_v2` (Public 0.68087)        = `EG1_75g19_12eq_07qw_06ar`
       - `exp018_v3` (Public 0.68086)        = `E8_a1_10e5_05sp2_eg10gte@54`
     plus the milestone checkpoints `exp016_v1`, `exp017_v1`, `exp018_v4`, reporting 15-fold Local CV
     (Score mean+/-std, Q+/-std, R+/-std, SmoothT, NoKR24, TestW_NoKR24, AUC).
  5. Writes `<out-dir>/<name>.csv`, runs `tools/validate_submission.py`, and verifies a byte-exact
     SHA-256 match against the shipped `submissions/<name>.csv`.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from src.data import ROOT, load_all, sha256

FINAL_BEST = "exp019_v1"
TOP3_FINAL = ("exp019_v1", "exp020_v2", "exp018_v3")

EXPECTED_SHA256 = {
    "exp016_v1": "32932d5455ff443a74f434291f45c2824f512b77d26395bf133b13e4a7c88ada",
    "exp017_v1": "32a3186c5e752355ecf2092b4d57fdba280787054dbddea93a697f777a3de95a",
    "exp018_v3": "602772a2d39b991f9154b51680b3a9b595148081166bc0e70841331905205552",
    "exp018_v4": "76dac4223cabc727633248253c44c0d88b3d3315b2d367bff741a16f07392a69",
    "exp019_v1": "425852384ea38810314510b7656bb752bcf6168251fee5f57ffda67170b249ef",
    "exp020_v2": "8a2ad2e38a4d9bd11a5b5c15179b29fa2b3a569e16cc55df3b3d5b921c78752e",
}


def _required_artifacts() -> list[tuple[Path, str]]:
    out = ROOT / "outputs" / "research"
    reqs: list[tuple[Path, str]] = [
        (ROOT / "data" / "interim" / "exp018_texts.csv", "Stage 8 (scripts.build_exp018_texts)"),
        (ROOT / "outputs" / "exp004_ft_ens_v1" / "test_predictions.npz", "Stage 2 (scripts.finalize_from_oof)"),
    ]
    for stem in (
        "finetune_minilm",
        "finetune_minilm_ce5",
        "finetune_minilm_s12",
        "finetune_mpnet_ce",
        "finetune_mpnet_ce5",
        "finetune_mpnet_s12",
        "finetune_specter_ce",
        "finetune_specter_s12",
        "finetune_scincl_ce",
        "finetune_scincl_s12",
    ):
        reqs.append((out / f"{stem}_oof.pkl", "Stage 2 (research.finetune_cv)"))
    for stem in ("ft_ord_ctx_roberta_base", "ft_ord_ctx_roberta_large", "ft_ord_ctx_specter2"):
        reqs.append((out / f"{stem}_oof.pkl", "Stage 4 (notebooks/kaggle_exp006.ipynb)"))
        reqs.append((out / f"test_pred_{stem}.npz", "Stage 4 (notebooks/kaggle_exp006.ipynb)"))
    reqs.extend([
        (out / "exp007_abs_specter2_oof.csv", "Stage 5 (notebooks/kaggle_exp007.ipynb)"),
        (out / "test_pred_exp007_abs_specter2.npz", "Stage 5 (notebooks/kaggle_exp007.ipynb)"),
        (out / "exp007_oa_ref_knn_oof.pkl", "Stage 5 (research.exp007_graph_cv)"),
        (out / "test_pred_exp007_oa_ref_knn.npz", "Stage 5 (research.exp007_graph_cv)"),
        (out / "exp012a_s2_text_lin_oof.pkl", "Stage 6 (research.exp012a_s2_tabular_cv)"),
        (out / "test_pred_exp012a_s2_text_lin.npz", "Stage 6 (research.exp012a_s2_tabular_cv)"),
        (out / "exp013_embed_q10_s2_v2_iw_oof.pkl", "Stage 6 (research.exp013_audit_local)"),
        (out / "test_pred_exp013_embed_q10_s2_v2_iw.npz", "Stage 6 (research.exp013_audit_local)"),
    ])
    for stem in ("joint_pl_specter2", "joint_pl_bge_large", "joint_e5_large"):
        reqs.append((out / f"{stem}_oof.csv", "Stage 6 (notebooks/kaggle_exp011_joint_pl.ipynb)"))
        reqs.append((out / f"test_pred_{stem}.npz", "Stage 6 (notebooks/kaggle_exp011_joint_pl.ipynb)"))
    for stem in (
        "ctx_iw_e5_large",
        "ctx_iw_bge_m3",
        "ctx_iw_specter2",
        "ctx_iw_scibert",
        "ctx_iw_bge_large",
        "joint_iw_bge_m3",
    ):
        reqs.append((out / f"{stem}_oof.csv", "Stage 7 (notebooks/kaggle_exp016_ctx_bge.ipynb)"))
        reqs.append((out / f"test_pred_{stem}.npz", "Stage 7 (notebooks/kaggle_exp016_ctx_bge.ipynb)"))
    for stem in (
        "rich_hard_bge_m3",
        "rich_hard_gte_large",
        "rich_hard_arctic_l_v2",
        "rich_hard_me5_large",
        "rich_hard_qwen3_06b",
    ):
        reqs.append((out / f"{stem}_oof.csv", "Stage 8 (notebooks/kaggle_exp017_multiarch.ipynb)"))
        reqs.append((out / f"test_pred_{stem}.npz", "Stage 8 (notebooks/kaggle_exp017_multiarch.ipynb)"))
    for stem in ("j18_e5_large", "j18_gte_large", "j18_specter2"):
        reqs.append((out / f"{stem}_oof.csv", "Stage 8 (notebooks/kaggle_exp018_joint_multiarch.ipynb)"))
        reqs.append((out / f"test_pred_{stem}.npz", "Stage 8 (notebooks/kaggle_exp018_joint_multiarch.ipynb)"))
    reqs.append((out / "knn19_specter2_oof.csv", "Stage 9 (notebooks/kaggle_exp019_knn_ctx.ipynb)"))
    reqs.append((out / "test_pred_knn19_specter2.npz", "Stage 9 (notebooks/kaggle_exp019_knn_ctx.ipynb)"))
    for stem in ("j20_qwen3_06b_lora", "sem20_arctic_l_v2"):
        reqs.append((out / f"{stem}_oof.csv", "Stage 10 (notebooks/kaggle_exp020_final_boss.ipynb)"))
        reqs.append((out / f"test_pred_{stem}.npz", "Stage 10 (notebooks/kaggle_exp020_final_boss.ipynb)"))
    reqs.append((out / "exp020_embed_q10_8b_iw_oof.pkl", "Stage 10 (research.exp020_llm_emb_cv)"))
    reqs.append((out / "test_pred_exp020_embed_q10_8b_iw.npz", "Stage 10 (research.exp020_llm_emb_cv)"))
    return reqs


def _eval_fold_stats(pb: np.ndarray, eg: np.ndarray, sa: np.ndarray, fa: np.ndarray, ia: np.ndarray, ya: np.ndarray, thr: float) -> dict[str, float]:
    from scripts.blend_exp007_local import to_priority_notie
    from src.metric import score_arrays
    from src.validation import SEEDS

    scores, qs, rs = [], [], []
    for s in SEEDS:
        for f in range(5):
            m = (sa == s) & (fa == f)
            pr = to_priority_notie(eg[m], pb[m] >= thr)
            h, q, r = score_arrays(ia[m], pr, ya[m])
            scores.append(h)
            qs.append(q)
            rs.append(r)
    s_arr = np.asarray(scores, dtype=float)
    q_arr = np.asarray(qs, dtype=float)
    r_arr = np.asarray(rs, dtype=float)
    return {
        "score_mean": float(s_arr.mean()),
        "score_std": float(s_arr.std(ddof=1)),
        "q_mean": float(q_arr.mean()),
        "q_std": float(q_arr.std(ddof=1)),
        "r_mean": float(r_arr.mean()),
        "r_std": float(r_arr.std(ddof=1)),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Reproduce and verify the final Top-3 submissions (best: exp019_v1).")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "reproduced")
    ap.add_argument("--check-only", action="store_true", help="Only verify data, scorer, and required artifacts.")
    args = ap.parse_args()
    out_dir = args.out_dir.resolve()
    if out_dir == (ROOT / "submissions").resolve():
        raise SystemExit("--out-dir must not be submissions/ (shipped files are never overwritten).")

    print("[1/4] Verifying competition raw data & SHA-256 checksums...", flush=True)
    tr, te = load_all(check=True)
    print(f"      OK: train={tr.shape}, test={te.shape}", flush=True)

    print("[2/4] Running official metric scorer self-tests (T1-T9)...", flush=True)
    rc = subprocess.call([sys.executable, str(ROOT / "tools" / "score.py"), "selftest"])
    if rc != 0:
        raise RuntimeError("tools/score.py selftest failed!")

    print("[3/4] Checking trained 15-fold OOF and test prediction artifacts...", flush=True)
    reqs = _required_artifacts()
    missing = [(p, stage) for p, stage in reqs if not p.exists()]
    if missing:
        print(f"MISSING {len(missing)} required artifact(s) for final ensemble reproduction:", file=sys.stderr)
        for p, stage in missing[:20]:
            print(f"  - {p.relative_to(ROOT)}  [{stage}]", file=sys.stderr)
        if len(missing) > 20:
            print(f"  ... and {len(missing) - 20} more.", file=sys.stderr)
        print("See REPRODUCE.md for instructions to regenerate missing artifacts from scratch.", file=sys.stderr)
        return 2
    print(f"      OK: all {len(reqs)} required artifacts found.", flush=True)
    if args.check_only:
        return 0

    from research.ens_compare import exp004
    from research.exp005_ensemble import _prob
    from research.exp016_audit_local import CTX_IW_ALL, _eval_nokr24_t, _eval_smootht_shift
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
    from src.models import CompactQ10Residual

    print("[4/4] Recomputing ensemble predictions, 15-fold CV, and CSV output...", flush=True)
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

    # `has_abs` flags are identical in exp018_texts.csv and exp020_texts.csv (3090/3090 rows).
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
    k19_df, k19_te = ld_csv("knn19_specter2")
    eq20_df, eq20_te = ld_pkl("exp020_embed_q10_8b_iw")
    qw20_df, qw20_te = ld_csv("j20_qwen3_06b_lora")
    arc20_df, arc20_te = ld_csv("sem20_arctic_l_v2")

    # --- EXP-013 base blend (z13 = binary logit, g13 = expected gain) ---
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

    # --- EXP-016 / EXP-017 ---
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

    # --- EXP-018 v3: has_abs-gated logit blend (offsets are global OOF means, label-free) ---
    off_e5 = float((lz(e5_df["pb"]) - z17).mean())
    off_sp2 = float((lz(sp2_df["pb"]) - z17).mean())
    z_e5, zt_e5 = lz(e5_df["pb"]) - off_e5, lz(e5_te["pb"]) - off_e5
    z_sp2, zt_sp2 = lz(sp2_df["pb"]) - off_sp2, lz(sp2_te["pb"]) - off_sp2
    zv3 = np.where(ha_mask, 0.85 * z17 + 0.10 * z_e5 + 0.05 * z_sp2, z17)
    ztv3 = np.where(te_ha_mask, 0.85 * zt17 + 0.10 * zt_e5 + 0.05 * zt_sp2, zt17)
    gv3 = 0.90 * g17 + 0.10 * gte_df["eg"].to_numpy(float)
    gtv3 = 0.90 * gt17 + 0.10 * np.asarray(gte_te["eg"], float)

    # --- EXP-019 v1 (final best): same selection as exp018_v3, eg = 0.90*g17 + 0.10*knn19_specter2 ---
    g19 = 0.90 * g17 + 0.10 * k19_df["eg"].to_numpy(float)
    gt19 = 0.90 * gt17 + 0.10 * np.asarray(k19_te["eg"], float)

    # --- EXP-020 v2: same selection, eg = 0.75*g19 + 0.12*eq20_8b + 0.07*qwen3_0.6b_lora + 0.06*sem20_arctic ---
    g20 = 0.75 * g19 + 0.12 * eq20_df["eg"].to_numpy(float) + 0.07 * qw20_df["eg"].to_numpy(float) + 0.06 * arc20_df["eg"].to_numpy(float)
    gt20 = (
        0.75 * gt19
        + 0.12 * np.asarray(eq20_te["eg"], float)
        + 0.07 * np.asarray(qw20_te["eg"], float)
        + 0.06 * np.asarray(arc20_te["eg"], float)
    )

    checkpoints = [
        ("exp016_v1", z16, g16, zt16, gt16, 0.540),
        ("exp017_v1", z17, g17, zt17, gt17, 0.540),
        ("exp018_v3", zv3, gv3, ztv3, gtv3, 0.540),
        ("exp018_v4", zv3, g17, ztv3, gt17, 0.540),
        ("exp019_v1", zv3, g19, ztv3, gt19, 0.540),
        ("exp020_v2", zv3, g20, ztv3, gt20, 0.540),
    ]

    out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, dict] = {}
    for name, z, g, zt, gt, thr in checkpoints:
        pb, pbt = _prob(z), _prob(zt)
        st = _eval_fold_stats(pb, g, sa, fa, ia, ya, thr)
        sm = _eval_smootht_shift(pb, g, sa, fa, ia, ya, shift=thr - 0.55)
        n24 = _eval_nokr24_t(pb, g, sa, fa, ia, ya, nokr24_mask, thr)
        twn = _eval_testw_nokr24_t(ia, ya, sa, fa, va, nokr24_mask, pb, g, thr)
        auc = float(roc_auc_score(yb, pb))
        prio = to_priority_notie(gt, pbt >= thr, check_notie=True)
        out_csv = out_dir / f"{name}.csv"
        with open(out_csv, "w", encoding="utf-8", newline="\n") as fh:
            fh.write("id,priority\n")
            for pid, val in zip(te_ids, prio):
                fh.write(f"{int(pid)},{val:.6f}\n")
        v_rc = subprocess.call(
            [sys.executable, str(ROOT / "tools" / "validate_submission.py"), str(out_csv), "--test", str(ROOT / "data" / "raw" / "Test.csv")]
        )
        assert v_rc == 0, f"Validation failed for {out_csv}"
        digest = sha256(out_csv)
        expected = EXPECTED_SHA256[name]
        assert digest == expected, f"SHA-256 mismatch for {name}: got {digest}, expected {expected}"
        shipped = ROOT / "submissions" / f"{name}.csv"
        assert shipped.exists(), f"Shipped file {shipped} is missing"
        assert sha256(shipped) == digest, f"Shipped file {shipped} differs from reproduced {out_csv}"
        n_sel = int((prio > 0).sum())
        tag = " [FINAL BEST]" if name == FINAL_BEST else (" [TOP-3 FINAL]" if name in TOP3_FINAL else "")
        print(
            f"[{name}]{tag} Score={st['score_mean']:.5f}+/-{st['score_std']:.5f} "
            f"(Q={st['q_mean']:.5f}+/-{st['q_std']:.5f}, R={st['r_mean']:.5f}+/-{st['r_std']:.5f}) "
            f"| SmoothT={sm:.5f} | NoKR24={n24:.5f} | TestW_NoKR24={twn:.5f} | AUC={auc:.5f} "
            f"| selected={n_sel}/596 | SHA256_MATCH=OK ({digest[:16]}...)",
            flush=True,
        )
        summary[name] = {
            **{k: round(v, 5) for k, v in st.items()},
            "smooth_t": round(sm, 5),
            "nokr24": round(n24, 5),
            "testw_nokr24": round(twn, 5),
            "auc": round(auc, 5),
            "threshold": thr,
            "selected": n_sel,
            "sha256": digest,
            "selected_as_final": name in TOP3_FINAL,
        }

    (out_dir / "reproduction_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8", newline="\n")
    try:
        shown = out_dir.relative_to(ROOT)
    except ValueError:
        shown = out_dir
    print(f"All {len(checkpoints)} checkpoints reproduced byte-for-byte into {shown}/ (final best: {FINAL_BEST}).", flush=True)
    return 0


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        raise SystemExit(main())
