"""Build submissions/exp013_v1.csv = exp011_v2 with eq12(iw) slot swapped to exp013_embed_q10_s2_v2_iw.

    .venv-gpu\\Scripts\\python.exe -m scripts.build_exp013_submission [--dry-run] [--name exp013_v1]

Ensemble (same weights as exp011_v2 = KeepCtx_E25_Sp5_J3_18 + s2_03, FixedT55):
  0.97*(0.25*E4 + 0.32*ctx + 0.05*sp2 + 0.18*j3 + 0.15*eq13 + 0.05*knn + 0.20*q10) + 0.03*s2_lin
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits

from research.ens_compare import exp004
from research.exp005_ensemble import _prob
from research.exp010_audit_local import fast_t55_eval
from research.finetune_cv import OUT, logit
from scripts.blend_exp007_local import (
    discover_kaggle_abs_models, load_local_exp007_models, strict_nested_q10_residual, to_priority_notie,
)
from scripts.blend_exp006_local import discover_ctx_models
from scripts.build_exp011_submission import _align_test_dict, _eval_smooth_t
from src.data import ROOT, load_all, sha256
from src.models import CompactQ10Residual


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--name", default="exp013_v1")
    args = ap.parse_args()

    tr, te = load_all(check=True)
    te_ids = te["id"].to_numpy(np.int64)
    all_meta = pd.concat([tr[["id", "venue", "year", "title", "authors", "doi"]], te[["id", "venue", "year", "title", "authors", "doi"]]], ignore_index=True)
    _, E4 = exp004()
    idx = E4.index
    idf = idx.to_frame(index=False)
    sa, fa, ia, ya = idf["seed"].to_numpy(int), idf["fold"].to_numpy(int), idf["id"].to_numpy(int), E4["label"].to_numpy(int)

    def lz(v): return logit(np.clip(np.asarray(v, dtype=np.float64), 1e-6, 1 - 1e-6))
    def ld_pkl(s): return pd.read_pickle(OUT / f"{s}_oof.pkl").loc[idx], _align_test_dict(dict(np.load(OUT / f"test_pred_{s}.npz")), te_ids, s)
    def ld_csv(s): return pd.read_csv(OUT / f"{s}_oof.csv").set_index(["seed", "fold", "id"]).loc[idx], _align_test_dict(dict(np.load(OUT / f"test_pred_{s}.npz")), te_ids, s)

    e4_te = _align_test_dict(dict(np.load(ROOT / "outputs" / "exp004_ft_ens_v1" / "test_predictions.npz")), te_ids, "E4")
    ctx = discover_ctx_models(idx, E4, require_test=True, min_oof_auc=0.78)
    ctx = {k: (d, _align_test_dict(t, te_ids, k)) for k, (d, t) in ctx.items()}
    sp_df, sp_te = discover_kaggle_abs_models(idx, require_test=True, min_auc=0.75)["exp007_abs_specter2"]
    sp_te = _align_test_dict(sp_te, te_ids, "sp2")
    kn_df, kn_te = load_local_exp007_models(idx, require_test=True)["exp007_oa_ref_knn"]
    kn_te = _align_test_dict(kn_te, te_ids, "knn")
    eq13_df, eq13_te = ld_pkl("exp013_embed_q10_s2_v2_iw")
    eq12_df, eq12_te = ld_pkl("exp012b_embed_q10_s2_iw")
    sl_df, sl_te = ld_pkl("exp012a_s2_text_lin")
    j1, j1t = ld_csv("joint_pl_specter2"); j2, j2t = ld_csv("joint_pl_bge_large"); j3, j3t = ld_csv("joint_e5_large")
    zq, gq = strict_nested_q10_residual(tr, all_meta, idf, ya)
    gqt, zqt = CompactQ10Residual(all_meta).fit(tr).predict(te)

    def comp(w_eq_df, w_eq_te):
        zo = {}
        parts = {
            "e4": (0.25, lz(E4["pb"]), E4["eg"].to_numpy(float), lz(e4_te["pb"]), np.asarray(e4_te["eg"], float)),
            "ctx": (0.32, np.mean([lz(d["pb"]) for d, _ in ctx.values()], 0), np.mean([d["eg"].to_numpy(float) for d, _ in ctx.values()], 0),
                    np.mean([lz(t["pb"]) for _, t in ctx.values()], 0), np.mean([np.asarray(t["eg"], float) for _, t in ctx.values()], 0)),
            "sp2": (0.05, lz(sp_df["pb"]), sp_df["eg"].to_numpy(float), lz(sp_te["pb"]), np.asarray(sp_te["eg"], float)),
            "j3": (0.18,
                   0.4 * lz(j1["pb"]) + 0.4 * lz(j2["pb"]) + 0.2 * lz(j3["pb"]),
                   0.4 * j1["eg"].to_numpy(float) + 0.4 * j2["eg"].to_numpy(float) + 0.2 * j3["eg"].to_numpy(float),
                   0.4 * lz(j1t["pb"]) + 0.4 * lz(j2t["pb"]) + 0.2 * lz(j3t["pb"]),
                   0.4 * np.asarray(j1t["eg"], float) + 0.4 * np.asarray(j2t["eg"], float) + 0.2 * np.asarray(j3t["eg"], float)),
            "eq": (0.15, lz(w_eq_df["pb"]), w_eq_df["eg"].to_numpy(float), lz(w_eq_te["pb"]), np.asarray(w_eq_te["eg"], float)),
            "knn": (0.05, lz(kn_df["pb"]), kn_df["eg"].to_numpy(float), lz(kn_te["pb"]), np.asarray(kn_te["eg"], float)),
        }
        z = 0.20 * zq; g = 0.23 * gq; zt = 0.20 * zqt; gt = 0.23 * gqt
        for w, a, b, c, d in parts.values():
            z = z + w * a; g = g + w * b; zt = zt + w * c; gt = gt + w * d
        z = 0.97 * z + 0.03 * lz(sl_df["pb"]); g = 0.97 * g + 0.03 * sl_df["eg"].to_numpy(float)
        zt = 0.97 * zt + 0.03 * lz(sl_te["pb"]); gt = 0.97 * gt + 0.03 * np.asarray(sl_te["eg"], float)
        return _prob(z), g, _prob(zt), gt

    ref = comp(eq12_df, eq12_te)
    new = comp(eq13_df, eq13_te)
    for nm, c in (("exp011_v2 (ref)", ref), ("exp013_v1 (eq13)", new)):
        cv, _ = fast_t55_eval(c[0], c[1], sa, fa, ia, ya)
        sm = _eval_smooth_t(c[0], c[1], sa, fa, ia, ya)
        print(f"{nm:18s} T55={cv:.5f} SmT={sm:.5f}  test_sel={(c[2] >= 0.55).sum()}/596", flush=True)

    # sanity: reproduce shipped exp011_v2 selection
    old = pd.read_csv(ROOT / "submissions" / "exp011_v2.csv")
    assert np.array_equal(old["id"].to_numpy(int), te_ids)
    ref_prio = to_priority_notie(ref[3], ref[2] >= 0.55, check_notie=True)
    print("ref reproduces exp011_v2.csv: max|diff| =", float(np.abs(ref_prio - old["priority"].to_numpy()).max()), flush=True)

    if args.dry_run:
        return 0
    prio = to_priority_notie(new[3], new[2] >= 0.55, check_notie=True)
    p = ROOT / "submissions" / f"{args.name}.csv"
    assert not p.exists(), f"{p} already exists"
    with open(p, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("id,priority\n")
        for pid, v in zip(te_ids, prio):
            fh.write(f"{int(pid)},{v:.6f}\n")
    od = ROOT / "outputs" / args.name; od.mkdir(parents=True, exist_ok=True)
    np.savez(od / "test_predictions.npz", id=te_ids, pb=new[2], eg=new[3], sel=(new[2] >= 0.55).astype(np.int8))
    s_new, s_old = prio > 0, old["priority"].to_numpy() > 0
    sp = float(spearmanr(old["priority"].to_numpy(), prio).statistic)
    print(f"WROTE {p.name} sha256={sha256(p)} selected={int(s_new.sum())} overlap_vs_exp011_v2={int((s_new & s_old).sum())} (+{int((s_new & ~s_old).sum())}/-{int((~s_new & s_old).sum())}) spearman={sp:.5f}")
    rc = subprocess.call([sys.executable, str(ROOT / "tools" / "validate_submission.py"), str(p), "--test", str(ROOT / "data" / "raw" / "Test.csv")])
    return rc


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        raise SystemExit(main())
