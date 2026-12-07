"""Build & validate EXP-014 submissions (`exp014_v1`, `exp014_v2`, `exp014_v3`).

    .venv-gpu\\Scripts\\python.exe -m scripts.build_exp014_submission --all
    .venv-gpu\\Scripts\\python.exe -m scripts.build_exp014_submission --name exp014_v1 --cand E25_Sp5_J18_j14_343_eq12_s3
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from research.ens_compare import exp004
from research.exp005_ensemble import _prob
from research.exp008_llm_emb_cv import INTERIM, _eval_split_auc
from research.exp010_audit_local import fast_t55_eval
from research.exp012a_s2_tabular_cv import _venue_reweighted_t55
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
from src.models import CompactQ10Residual
from src.validation import SEEDS

SUB_SPECS = [
    ("exp014_v1", "E25_Sp5_J18_j14_343_eq12_s3"),
    ("exp014_v2", "E23_Sp2_J23_j14eq_eq1213_s3"),
    ("exp014_v3", "E22_Sp0_J26_j14eq_eq1213_s3"),
]


def _lz(v) -> np.ndarray:
    return logit(np.clip(np.asarray(v, dtype=np.float64), 1e-6, 1.0 - 1e-6))


def _lin(items: list[tuple[float, tuple[np.ndarray, ...]]]) -> tuple[np.ndarray, ...]:
    return tuple(sum(w * p[i] for w, p in items) for i in range(4))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true", help="Build exp014_v1, exp014_v2, exp014_v3")
    ap.add_argument("--name", default="exp014_v1")
    ap.add_argument("--cand", default="E25_Sp5_J18_j14_343_eq12_s3")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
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
    idf = idx.to_frame(index=False)
    sa, fa, ia, ya = idf["seed"].to_numpy(int), idf["fold"].to_numpy(int), idf["id"].to_numpy(int), E4["label"].to_numpy(int)
    yb = (ya > 1).astype(int)

    txt08 = pd.read_csv(INTERIM / "exp008_texts.csv")
    ha_map = dict(zip(txt08["id"].to_numpy(int), txt08["has_abs"].to_numpy(int)))

    def ld_csv(stem: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        df = pd.read_csv(OUT / f"{stem}_oof.csv").set_index(["seed", "fold", "id"]).loc[idx]
        td = _align_test_dict(dict(np.load(OUT / f"test_pred_{stem}.npz")), te_ids, stem)
        return _lz(df["pb"]), df["eg"].to_numpy(float), _lz(td["pb"]), np.asarray(td["eg"], float)

    def ld_pkl(stem: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        df = pd.read_pickle(OUT / f"{stem}_oof.pkl").loc[idx]
        td = _align_test_dict(dict(np.load(OUT / f"test_pred_{stem}.npz")), te_ids, stem)
        return _lz(df["pb"]), df["eg"].to_numpy(float), _lz(td["pb"]), np.asarray(td["eg"], float)

    e4_te = _align_test_dict(dict(np.load(ROOT / "outputs" / "exp004_ft_ens_v1" / "test_predictions.npz")), te_ids, "E4")
    p_e4 = (_lz(E4["pb"]), E4["eg"].to_numpy(float), _lz(e4_te["pb"]), np.asarray(e4_te["eg"], float))

    ctx = {k: (d, _align_test_dict(t, te_ids, k)) for k, (d, t) in discover_ctx_models(idx, E4, require_test=True, min_oof_auc=0.78).items()}
    p_ctx = (
        np.mean([_lz(d["pb"]) for d, _ in ctx.values()], axis=0),
        np.mean([d["eg"].to_numpy(float) for d, _ in ctx.values()], axis=0),
        np.mean([_lz(t["pb"]) for _, t in ctx.values()], axis=0),
        np.mean([np.asarray(t["eg"], float) for _, t in ctx.values()], axis=0),
    )

    sp_d, sp_t = discover_kaggle_abs_models(idx, require_test=True, min_auc=0.75)["exp007_abs_specter2"]
    sp_t = _align_test_dict(sp_t, te_ids, "exp007_abs_specter2")
    p_sp2 = (_lz(sp_d["pb"]), sp_d["eg"].to_numpy(float), _lz(sp_t["pb"]), np.asarray(sp_t["eg"], float))

    kn_d, kn_t = load_local_exp007_models(idx, require_test=True)["exp007_oa_ref_knn"]
    kn_t = _align_test_dict(kn_t, te_ids, "exp007_oa_ref_knn")
    p_knn = (_lz(kn_d["pb"]), kn_d["eg"].to_numpy(float), _lz(kn_t["pb"]), np.asarray(kn_t["eg"], float))

    p_eq12 = ld_pkl("exp012b_embed_q10_s2_iw")
    p_eq13 = ld_pkl("exp013_embed_q10_s2_v2_iw")
    p_eq12_13 = tuple(0.5 * a + 0.5 * b for a, b in zip(p_eq12, p_eq13))
    p_s2l = ld_pkl("exp012a_s2_text_lin")

    j11_442 = _lin([(0.40, ld_csv("joint_pl_specter2")), (0.40, ld_csv("joint_pl_bge_large")), (0.20, ld_csv("joint_e5_large"))])
    s_sp = ld_csv("s2fill_joint_pl_specter2")
    s_bg = ld_csv("s2fill_joint_pl_bge_large")
    s_e5 = ld_csv("s2fill_joint_e5_large")
    j14_eq = _lin([(1.0 / 3.0, s_sp), (1.0 / 3.0, s_bg), (1.0 / 3.0, s_e5)])
    j14_343 = _lin([(0.30, s_sp), (0.35, s_bg), (0.35, s_e5)])

    z_q10, g_q10 = strict_nested_q10_residual(tr, all_meta, idf, ya)
    g_q10_te, z_q10_te = CompactQ10Residual(all_meta).fit(tr).predict(te)

    def compose(w_e4: float, w_ctx: float, w_sp: float, w_j: float, pj, w_eq: float, peq, w_knn: float, s2_w: float):
        zo = (1.0 - s2_w) * (w_e4 * p_e4[0] + w_ctx * p_ctx[0] + w_sp * p_sp2[0] + w_j * pj[0] + w_eq * peq[0] + w_knn * p_knn[0] + 0.20 * z_q10) + s2_w * p_s2l[0]
        go = (1.0 - s2_w) * (w_e4 * p_e4[1] + w_ctx * p_ctx[1] + w_sp * p_sp2[1] + w_j * pj[1] + w_eq * peq[1] + w_knn * p_knn[1] + 0.23 * g_q10) + s2_w * p_s2l[1]
        zt = (1.0 - s2_w) * (w_e4 * p_e4[2] + w_ctx * p_ctx[2] + w_sp * p_sp2[2] + w_j * pj[2] + w_eq * peq[2] + w_knn * p_knn[2] + 0.20 * z_q10_te) + s2_w * p_s2l[2]
        gt = (1.0 - s2_w) * (w_e4 * p_e4[3] + w_ctx * p_ctx[3] + w_sp * p_sp2[3] + w_j * pj[3] + w_eq * peq[3] + w_knn * p_knn[3] + 0.23 * g_q10_te) + s2_w * p_s2l[3]
        return (_prob(zo), go, _prob(zt), gt)

    # Sanity check against shipped exp011_v2.csv
    ref_11 = compose(0.25, 0.32, 0.05, 0.18, j11_442, 0.15, p_eq12, 0.05, 0.03)
    shipped_11 = pd.read_csv(ROOT / "submissions" / "exp011_v2.csv")
    assert np.array_equal(shipped_11["id"].to_numpy(int), te_ids)
    max_diff = float(np.abs(to_priority_notie(ref_11[3], ref_11[2] >= 0.55, check_notie=True) - shipped_11["priority"].to_numpy()).max())
    assert max_diff < 1e-5, f"exp011_v2 reconstruction drift: {max_diff}"
    print(f"[SANITY] exp011_v2 reconstruction max|diff|={max_diff:.2e}", flush=True)

    _, arr_11 = fast_t55_eval(ref_11[0], ref_11[1], sa, fa, ia, ya)
    shipped_13 = pd.read_csv(ROOT / "submissions" / "exp013_v1.csv")
    assert np.array_equal(shipped_13["id"].to_numpy(int), te_ids)
    sel_13 = shipped_13["priority"].to_numpy() > 0

    cand_map = {
        "E25_Sp5_J18_j14_343_eq12_s3": compose(0.25, 0.32, 0.05, 0.18, j14_343, 0.15, p_eq12, 0.05, 0.03),
        "E23_Sp2_J23_j14eq_eq1213_s3": compose(0.23, 0.32, 0.02, 0.23, j14_eq, 0.15, p_eq12_13, 0.05, 0.03),
        "E22_Sp0_J26_j14eq_eq1213_s3": compose(0.22, 0.32, 0.00, 0.26, j14_eq, 0.15, p_eq12_13, 0.05, 0.03),
    }

    targets = SUB_SPECS if args.all else [(args.name, args.cand)]
    for sub_name, cand_name in targets:
        assert not sub_name.startswith("exp00") and not sub_name.startswith("exp010") and not sub_name.startswith("exp011") and not sub_name.startswith("exp013")
        assert cand_name in cand_map, f"Unknown --cand {cand_name!r}"
        pbo, ego, pbt, egt = cand_map[cand_name]
        cv_t55, arr_c = fast_t55_eval(pbo, ego, sa, fa, ia, ya)
        sm_t = _eval_smooth_t(pbo, ego, sa, fa, ia, ya)
        d_df = E4.copy()
        d_df["pb"] = np.clip(pbo, 1e-6, 1.0 - 1e-6)
        d_df["eg"] = ego
        tw_t55 = _venue_reweighted_t55(d_df)
        aucs = _eval_split_auc(d_df, ha_map)
        d11 = arr_c - arr_11
        wins15 = int((d11 > 0).sum())
        auc_all = float(roc_auc_score(yb, pbo))

        sel_te = pbt >= 0.55
        prio_te = to_priority_notie(egt, sel_te, check_notie=True)
        prio_pos = prio_te[prio_te > 0]
        assert len(prio_pos) == len(np.unique(np.round(prio_pos, 6))), f"{sub_name}: tie after 6dp rounding!"

        sp_vs13 = float(spearmanr(shipped_13["priority"].to_numpy(), prio_te).statistic)
        added = te.loc[sel_te & (~sel_13), ["id", "venue", "year", "title"]].to_dict("records")
        dropped = te.loc[(~sel_te) & sel_13, ["id", "venue", "year", "title"]].to_dict("records")

        sub_path = ROOT / "submissions" / f"{sub_name}.csv"
        if args.dry_run:
            print(
                f"[DRY-RUN] {sub_name:10s} ({cand_name}) | T55={cv_t55:.5f} ({wins15}/15) SmT={sm_t:.5f} TW={tw_t55:.5f} AUC={auc_all:.4f} "
                f"| sel={int(sel_te.sum())}/596 diff13=+{len(added)}/-{len(dropped)} sp13={sp_vs13:.5f}"
            )
            continue

        if sub_path.exists() and not args.overwrite:
            raise FileExistsError(f"{sub_path} already exists (pass --overwrite to replace).")
        sub_path.parent.mkdir(parents=True, exist_ok=True)
        with open(sub_path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write("id,priority\n")
            for pid, pv in zip(te_ids, prio_te):
                fh.write(f"{int(pid)},{pv:.6f}\n")

        out_dir = ROOT / "outputs" / sub_name
        out_dir.mkdir(parents=True, exist_ok=True)
        np.savez(out_dir / "test_predictions.npz", id=te_ids, pb=pbt, eg=egt, sel=sel_te.astype(np.int8))
        file_sha = sha256(sub_path)

        rep = {
            "name": sub_name,
            "cand": cand_name,
            "policy": "FixedT55",
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "cv": {
                "FixedT55": round(cv_t55, 5),
                "SmoothT": round(sm_t, 5),
                "TestW_T55": round(tw_t55, 5),
                "delta_vs_exp011_v2": round(float(d11.mean()), 5),
                "wins_vs_exp011_v2": wins15,
                "seed_deltas_vs_exp011_v2": {str(s): round(float(d11[s * 5 : (s + 1) * 5].mean()), 5) for s in SEEDS},
                "aucs": {k: round(v, 4) for k, v in aucs.items()},
            },
            "test": {
                "n_selected": int(sel_te.sum()),
                "n_total": len(sel_te),
                "mean_pb": round(float(pbt.mean()), 5),
                "selected_by_venue": {str(k): int(v) for k, v in te.loc[sel_te, "venue"].value_counts().to_dict().items()},
                "overlap_vs_exp013_v1": int((sel_te & sel_13).sum()),
                "spearman_vs_exp013_v1": round(sp_vs13, 5),
                "added_count": len(added),
                "dropped_count": len(dropped),
                "added_vs_exp013_v1": added,
                "dropped_vs_exp013_v1": dropped,
            },
            "submission": {"path": str(sub_path.relative_to(ROOT)).replace("\\", "/"), "sha256": file_sha},
        }
        (out_dir / "report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")

        print(
            f"\n=== BUILT {sub_path.name} ({cand_name}) ===\n"
            f"  SHA256={file_sha[:12]} | T55={cv_t55:.5f} ({wins15}/15) SmT={sm_t:.5f} TW={tw_t55:.5f} AUC={auc_all:.4f}\n"
            f"  Test: selected={int(sel_te.sum())}/596 | diff vs exp013_v1: +{len(added)} / -{len(dropped)} | spearman={sp_vs13:.5f}\n"
            f"  Venues: {rep['test']['selected_by_venue']}"
        )
        rc = subprocess.call([
            sys.executable, str(ROOT / "tools" / "validate_submission.py"),
            str(sub_path), "--test", str(ROOT / "data" / "raw" / "Test.csv"),
        ])
        assert rc == 0, f"validate_submission.py failed for {sub_path} (rc={rc})"

    print(f"\nAll done in {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        raise SystemExit(main())
