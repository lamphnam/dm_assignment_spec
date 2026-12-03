"""Finalize EXP-005 from verified 15-fold OOF + parity check + full-train submission (does NOT submit to Kaggle).

    .venv-gpu\\Scripts\\python.exe -m scripts.finalize_exp005 --name exp005_v1 --parity
"""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import roc_auc_score

from research.ens_compare import compare, exp004
from research.exp005_ensemble import PROMOTED_CTX, _prob, build_compact_q10, load_ctx_15f, nested_q10_residual
from research.finetune_cv import logit
from scripts.finalize_from_oof import as_cv, best_threshold
from scripts.run_experiment import _torch_env
from src.data import ROOT, load_all, sha256
from src.metric import score_arrays, to_priority
from src.models import MODELS
from src.validation import folds, scored_mask


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="exp005_v1")
    ap.add_argument("--parity", action="store_true")
    ap.add_argument("--sub-dir", default="submissions")
    a = ap.parse_args()

    train, test = load_all()
    all_meta = pd.concat(
        [train[["id", "venue", "year", "doi", "title"]], test[["id", "venue", "year", "doi", "title"]]],
        ignore_index=True,
    )

    _, E4 = exp004()
    idx = E4.index
    ctx = {enc: load_ctx_15f(enc, idx) for enc in PROMOTED_CTX}
    q10_df = build_compact_q10(idx)
    z_q10, g_q10 = nested_q10_residual(q10_df, E4.label.to_numpy(), idx.to_frame(index=False))

    z_e4 = logit(E4.pb.to_numpy())
    z_ctx = np.mean([logit(ctx[e].pb.to_numpy()) for e in PROMOTED_CTX], axis=0)
    g_ctx = np.mean([ctx[e].eg.to_numpy() for e in PROMOTED_CTX], axis=0)

    E5 = E4.copy()
    E5["pb"] = _prob(0.5 * z_e4 + 0.5 * z_ctx + 0.35 * z_q10)
    E5["eg"] = 0.5 * E4.eg.to_numpy() + 0.5 * g_ctx + 0.40 * g_q10

    t4, cv4 = best_threshold(as_cv(E4))
    t5, cv5 = best_threshold(as_cv(E5))
    cmp = compare("EXP-005 vs EXP-004 (15 folds)", E5, E4)
    print(f"EXP-004 run_exp: t={t4:.2f} CV={cv4['score_mean']:.4f}±{cv4['score_std']:.4f}")
    print(f"EXP-005 run_exp: t={t5:.2f} CV={cv5['score_mean']:.4f}±{cv5['score_std']:.4f} "
          f"(Q={cv5['Q_mean']:.4f}, R={cv5['R_mean']:.4f}) delta={cv5['score_mean'] - cv4['score_mean']:+.4f}", flush=True)

    parity = None
    if a.parity:
        tr_idx, va_idx = next(iter(folds(train, 0)))
        f_df, v_df = train.iloc[tr_idx], train.iloc[va_idx]
        v_df = v_df[scored_mask(v_df)]
        eg_p, pb_p = MODELS["exp005_v1"](seed=0).fit(f_df, all_meta=all_meta).predict(v_df)
        r = E5.loc[(0, 0)].loc[v_df["id"].to_numpy()]
        parity = {
            "prod_auc": float(roc_auc_score(v_df.label > 1, pb_p)),
            "research_auc": float(roc_auc_score(r.label > 1, r.pb)),
            "prod_score_t": float(score_arrays(v_df.id, to_priority(eg_p, pb_p, t5), v_df.label)[0]),
            "research_score_t": float(score_arrays(r.index, to_priority(r.eg, r.pb, t5), r.label)[0]),
            "pb_corr": float(np.corrcoef(pb_p, r.pb)[0, 1]),
            "eg_corr": float(np.corrcoef(eg_p, r.eg)[0, 1]),
        }
        print("parity (seed 0, fold 0):", json.dumps({k: round(x, 4) for k, x in parity.items()}), flush=True)

    model = MODELS["exp005_v1"](seed=0).fit(train, all_meta=all_meta)
    eg, pb = model.predict(test)
    priority = to_priority(eg, pb, t5)

    sub_path = ROOT / a.sub_dir / f"{a.name}.csv"
    sub_path.parent.mkdir(parents=True, exist_ok=True)
    with open(sub_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("id,priority\n")
        for i, p in zip(test["id"], priority):
            fh.write(f"{i},{p:.6f}\n")

    out_dir = ROOT / "outputs" / a.name
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(out_dir / "test_predictions.npz", id=test["id"].to_numpy(), eg=eg, pb=pb)
    report = {
        "name": a.name,
        "model": "exp005_v1",
        "model_desc": "0.5*ft_ens_v1 + 0.5*ctx_ordinal(specter2,roberta_base) + compact_q10(0.35*z,0.40*g)",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "protocol": {
            "n_splits": 5, "seeds": [0, 1, 2], "scored": "non-iclp papers of each fold",
            "groups": "normalised title", "q10_approved": "2026-11-25", "unsupervised_test_meta_disclosed_nfr05": True,
        },
        "threshold": t5,
        "cv_paired_comparison": cmp,
        "cv_at_threshold": cv5,
        "exp004_same_procedure": {"threshold": t4, **cv4},
        "parity_check": parity,
        "test": {
            "n_selected": int((priority > 0).sum()),
            "n_total": len(priority),
            "mean_pb": float(pb.mean()),
            "selected_by_venue": test.loc[priority > 0, "venue"].value_counts().to_dict(),
        },
        "submission": {"path": str(sub_path.relative_to(ROOT)).replace("\\", "/"), "sha256": sha256(sub_path)},
        "env": {"python": platform.python_version(), "numpy": np.__version__, "sklearn": sklearn.__version__, **_torch_env()},
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"test: selected {report['test']['n_selected']}/596 by venue {report['test']['selected_by_venue']}; mean pb {pb.mean():.3f}")
    print(f"wrote {report['submission']['path']} sha256={report['submission']['sha256'][:16]}...")
    return subprocess.call([
        sys.executable, "-I", str(ROOT / "tools" / "validate_submission.py"),
        str(sub_path), "--test", str(ROOT / "data" / "raw" / "Test.csv"),
    ])


if __name__ == "__main__":
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=1):
        raise SystemExit(main())
