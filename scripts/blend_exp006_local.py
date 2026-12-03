"""Local CPU blending script for EXP-006 (combines Colab 15-fold OOFs + test_pred_*.npz with local EXP-004/005).

    # Inspect and evaluate all discovered 15-fold models locally (no submission written):
    .venv-gpu\\Scripts\\python.exe -m scripts.blend_exp006_local --dry-run

    # Generate final validated submission once Colab OOFs + test_pred_*.npz are placed in outputs/research/:
    .venv-gpu\\Scripts\\python.exe -m scripts.blend_exp006_local --name exp006_v1
"""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score

from research.ens_compare import compare, exp004, restrict
from research.exp005_ensemble import _prob, build_compact_q10, nested_q10_residual
from research.exp005_tabular_cv import fit_predict_embed_q10
from research.finetune_cv import OUT, logit
from scripts.finalize_from_oof import as_cv, best_threshold
from src.data import ROOT, load_all, sha256
from src.features_q10 import Q10FeatureExtractor, StaticMetaIndex
from src.metric import to_priority
from src.models import CompactQ10Residual
from src.validation import SEEDS


def discover_ctx_models(
    index: pd.Index,
    e4_ref: pd.DataFrame,
    require_test: bool,
    min_oof_auc: float = 0.78,
    include: list[str] | None = None,
) -> dict[str, tuple[pd.DataFrame, dict | None]]:
    """Find complete 15-fold `ft_ord_ctx_*_oof.pkl` models (supporting `_s12` & `(seed, id)` fallback alignment)."""
    found: dict[str, tuple[pd.DataFrame, dict | None]] = {}
    candidates = sorted(OUT.glob("ft_ord_ctx_*_oof.pkl"))
    base_names = []
    for p in candidates:
        stem = p.stem[:-4]  # strip _oof
        if stem.endswith("_s12") or "noctx" in stem:
            continue
        base_names.append(stem)

    idx_df = index.to_frame(index=False)
    si_expected = set(zip(idx_df["seed"], idx_df["id"]))
    si_keys = list(zip(idx_df["seed"], idx_df["id"]))
    inc_set = set(include) if include else None

    for stem in sorted(set(base_names)):
        enc_key = stem.removeprefix("ft_ord_ctx_")
        if inc_set is not None and stem not in inc_set and enc_key not in inc_set:
            continue
        p_main = OUT / f"{stem}_oof.pkl"
        p_s12 = OUT / f"{stem}_s12_oof.pkl"
        parts = [pd.read_pickle(p_main)]
        if p_s12.exists():
            parts.append(pd.read_pickle(p_s12))
        df = pd.concat(parts)
        if df.index.names != ["seed", "fold", "id"]:
            df = df.set_index(["seed", "fold", "id"])
        df = df[~df.index.duplicated(keep="last")].sort_index()

        if len(index.difference(df.index)) == 0:
            aligned = df.loc[index]
        else:
            df_reset = df.reset_index().drop_duplicates(["seed", "id"])
            if not si_expected.issubset(set(zip(df_reset["seed"], df_reset["id"]))):
                print(f"[SKIP] {stem}: incomplete 15-fold coverage", flush=True)
                continue
            m = df_reset.set_index(["seed", "id"])
            aligned = e4_ref.copy()
            for col in ("pb", "eg", "q2", "q3", "q4", "q5"):
                if col in m.columns:
                    aligned[col] = m.loc[si_keys, col].to_numpy()

        auc = float(roc_auc_score(aligned["label"] > 1, aligned["pb"]))
        if inc_set is None and auc < min_oof_auc:
            print(f"[DROP] {stem}: standalone OOF AUC {auc:.4f} < --min-auc {min_oof_auc:.2f}", flush=True)
            continue

        tp = OUT / f"test_pred_{stem}.npz"
        need_fit_test = require_test and (not tp.exists() or any(q not in np.load(tp) for q in ("q2", "q3", "q4", "q5")))
        if need_fit_test:
            from src.embeddings import PREFIX
            from src.finetune_ordinal import ORD_MODELS, ContextOrdinalEncoder, build_context_texts

            if enc_key not in ORD_MODELS:
                print(f"[SKIP] {stem}: missing/incomplete {tp.name} and {enc_key} not in ORD_MODELS", flush=True)
                continue
            print(f"Fitting full-train {enc_key} once locally to cache {tp.name} (with q2..q5)...", flush=True)
            tr_a, te_a = load_all(check=False)
            am = pd.concat([tr_a[["id", "venue", "year", "title", "doi"]], te_a[["id", "venue", "year", "title", "doi"]]], ignore_index=True)
            tmap = build_context_texts(am, enc_prefix=PREFIX.get(enc_key, ""))
            m_ord = ContextOrdinalEncoder(enc_key, seed=0).fit(tr_a, tmap)
            q_t = m_ord.predict_ordinal(te_a, tmap)
            np.savez(
                tp,
                id=te_a["id"].to_numpy(int),
                pb=q_t[:, 0],
                eg=q_t.mean(axis=1),
                q2=q_t[:, 0],
                q3=q_t[:, 1],
                q4=q_t[:, 2],
                q5=q_t[:, 3],
            )
        test_d = dict(np.load(tp)) if tp.exists() else None
        found[stem] = (aligned, test_d)
    return found


def fit_full_embed_q10(tr: pd.DataFrame, te: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    all_meta = pd.concat(
        [tr[["id", "venue", "year", "title", "authors", "doi"]], te[["id", "venue", "year", "title", "authors", "doi"]]],
        ignore_index=True,
    )
    s_idx = StaticMetaIndex.build(all_meta)
    ext = Q10FeatureExtractor(s_idx).fit(tr)
    Xtr = ext.transform(tr, loo=True).to_numpy(np.float32)
    Xte = ext.transform(te, loo=False).to_numpy(np.float32)
    return fit_predict_embed_q10(tr, te, Xtr, Xte, seed=0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="exp006_v1")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--cand", default="", help="explicit candidate key to finalize (default: best 15f honest)")
    ap.add_argument("--min-auc", type=float, default=0.78, help="drop weak context-ordinal models below this OOF AUC")
    ap.add_argument("--models", nargs="+", default=None, help="explicit list of context-ordinal model stems/keys")
    ap.add_argument("--sub-dir", default="submissions")
    a = ap.parse_args()

    tr, te = load_all()
    all_meta = pd.concat(
        [tr[["id", "venue", "year", "doi", "title"]], te[["id", "venue", "year", "doi", "title"]]],
        ignore_index=True,
    )
    _, E4 = exp004()
    idx = E4.index
    idx_df = idx.to_frame(index=False)
    y = E4.label.to_numpy()

    ctx_models = discover_ctx_models(idx, E4, require_test=not a.dry_run, min_oof_auc=a.min_auc, include=a.models)
    print(f"Discovered {len(ctx_models)} complete 15-fold context-ordinal models: {list(ctx_models)}", flush=True)
    if not ctx_models:
        raise RuntimeError("No complete 15-fold ft_ord_ctx_* models found in outputs/research/.")

    eq10 = pd.read_pickle(OUT / "exp005_embed_q10_oof.pkl").loc[idx]
    lgb = pd.read_pickle(OUT / "exp005_tab_lgbm_oof.pkl").loc[idx]
    xgb = pd.read_pickle(OUT / "exp005_tab_xgb_oof.pkl").loc[idx]
    hgb = pd.read_pickle(OUT / "exp005_tab_hgb_oof.pkl").loc[idx]

    q10_df = build_compact_q10(idx)
    z_q10, g_q10 = nested_q10_residual(q10_df, y, idx_df)

    z_e4 = logit(E4.pb.to_numpy())
    g_e4 = E4.eg.to_numpy()
    z_eq10 = logit(np.clip(eq10.pb.to_numpy(), 1e-6, 1.0 - 1e-6))
    g_eq10 = eq10.eg.to_numpy()
    z_gbdt = np.mean([logit(np.clip(x.pb.to_numpy(), 1e-6, 1.0 - 1e-6)) for x in (lgb, xgb, hgb)], axis=0)
    g_gbdt = np.mean([x.eg.to_numpy() for x in (lgb, xgb, hgb)], axis=0)

    z_ctx_map = {k: logit(np.clip(df.pb.to_numpy(), 1e-6, 1.0 - 1e-6)) for k, (df, _) in ctx_models.items()}
    g_ctx_map = {k: df.eg.to_numpy() for k, (df, _) in ctx_models.items()}
    z_ctx_all = np.mean(list(z_ctx_map.values()), axis=0)
    g_ctx_all = np.mean(list(g_ctx_map.values()), axis=0)

    yb = (y > 1).astype(int)
    yg = (y - 1) / 4.0

    def _nested_stack(X_mat: np.ndarray, C: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
        pb_s, eg_s = np.zeros(len(y)), np.zeros(len(y))
        for s in SEEDS:
            ms = idx_df["seed"].to_numpy() == s
            for k in range(5):
                mv = ms & (idx_df["fold"].to_numpy() == k)
                mt = ms & (~mv)
                mu, sd = X_mat[mt].mean(0), X_mat[mt].std(0) + 1e-9
                Xtr, Xva = (X_mat[mt] - mu) / sd, (X_mat[mv] - mu) / sd
                pb_s[mv] = LogisticRegression(C=C, max_iter=1000).fit(Xtr, yb[mt]).predict_proba(Xva)[:, 1]
                eg_s[mv] = Ridge(alpha=200.0).fit(Xtr, yg[mt]).predict(Xva)
        return logit(np.clip(pb_s, 1e-6, 1.0 - 1e-6)), eg_s

    # NestedStack over E4 + all discovered context-ordinal models + eq10 + gbdt + compact Q10
    X_meta = np.column_stack(
        [z_e4] + [z_ctx_map[k] for k in sorted(ctx_models)] + [z_eq10, z_gbdt, g_e4, g_ctx_all, g_eq10, g_gbdt, q10_df.to_numpy(float)]
    )
    z_st, eg_st = _nested_stack(X_meta, C=0.05)

    z_mix = 0.5 * z_e4 + 0.5 * z_ctx_all + 0.35 * z_q10
    g_mix = 0.5 * g_e4 + 0.5 * g_ctx_all + 0.40 * g_q10

    cands: dict[str, tuple[np.ndarray, np.ndarray]] = {
        "0.5*E4+0.5*ctx_all+0.35*q10": (z_mix, g_mix),
        "0.4*E4+0.6*ctx_all+0.35*q10": (0.4 * z_e4 + 0.6 * z_ctx_all + 0.35 * z_q10, 0.4 * g_e4 + 0.6 * g_ctx_all + 0.40 * g_q10),
        "0.45*E4+0.45*ctx_all+0.10*eq10+0.35*q10": (
            0.45 * z_e4 + 0.45 * z_ctx_all + 0.10 * z_eq10 + 0.35 * z_q10,
            0.45 * g_e4 + 0.45 * g_ctx_all + 0.10 * g_eq10 + 0.40 * g_q10,
        ),
        "NestedStack(C=0.05)": (z_st, eg_st),
        "0.425*mix+0.425*Stack+0.15*eq10": (
            0.425 * z_mix + 0.425 * z_st + 0.15 * z_eq10,
            0.425 * g_mix + 0.425 * eg_st + 0.15 * g_eq10,
        ),
    }
    has_full_q = all(all(qc in df.columns for qc in ("q2", "q3", "q4", "q5")) for df, _ in ctx_models.values())
    X_meta_q = None
    if has_full_q:
        X_meta_q = np.column_stack(
            [z_e4]
            + [logit(np.clip(ctx_models[k][0][qc].to_numpy(), 1e-6, 1.0 - 1e-6)) for k in sorted(ctx_models) for qc in ("q2", "q3", "q4", "q5")]
            + [z_eq10, z_gbdt, g_e4, g_ctx_all, g_eq10, g_gbdt, q10_df.to_numpy(float)]
        )
        z_stq, eg_stq = _nested_stack(X_meta_q, C=0.05)
        cands["StackQ(C=0.05)"] = (z_stq, eg_stq)
        cands["HybQ(C=0.05)"] = (
            0.425 * z_mix + 0.425 * z_stq + 0.15 * z_eq10,
            0.425 * g_mix + 0.425 * eg_stq + 0.15 * g_eq10,
        )

    print("\n=== STANDALONE DISCOVERED COLAB/LOCAL CONTEXT MODELS (15 folds vs EXP-004) ===")
    for k, (df, _) in ctx_models.items():
        compare(k, df, E4)

    results = {}
    print("\n=== EXP-006 CANDIDATE ENSEMBLES (15 folds vs EXP-004) ===")
    for cname, (z, g) in cands.items():
        df_c = E4.copy()
        df_c["pb"] = _prob(z)
        df_c["eg"] = g
        r15 = compare(cname, df_c, E4)
        r0 = compare(f"  [seed0] {cname}", restrict(df_c, [0]), restrict(E4, [0]), verbose=False)
        r12 = compare(f"  [s1-2]  {cname}", restrict(df_c, [1, 2]), restrict(E4, [1, 2]), verbose=False)
        results[cname] = {"all_15f": r15, "seed0": r0, "seeds12": r12, "df": df_c}

    if a.dry_run:
        print("\nDry run complete (no submission written).")
        return 0

    chosen_name = a.cand or max(results, key=lambda k: results[k]["all_15f"]["honest"])
    chosen_oof = results[chosen_name]["df"]
    t_best, cv_best = best_threshold(as_cv(chosen_oof))
    print(f"\nChosen candidate: {chosen_name} (t={t_best:.2f}, honest={results[chosen_name]['all_15f']['honest']:.4f}, run_exp={cv_best['score_mean']:.4f})")

    # Load full-train test predictions for EXP-004 and discovered context models
    e4_te_path = ROOT / "outputs" / "exp004_ft_ens_v1" / "test_predictions.npz"
    if not e4_te_path.exists():
        raise FileNotFoundError(f"Missing {e4_te_path}")
    e4_te = np.load(e4_te_path)
    assert np.array_equal(e4_te["id"], te["id"].to_numpy())
    z_e4_te = logit(np.clip(e4_te["pb"], 1e-6, 1.0 - 1e-6))
    g_e4_te = e4_te["eg"]

    z_ctx_te_map, g_ctx_te_map = {}, {}
    for k, (_, td) in ctx_models.items():
        assert td is not None and np.array_equal(td["id"], te["id"].to_numpy()), f"Test ID mismatch for {k}"
        z_ctx_te_map[k] = logit(np.clip(td["pb"], 1e-6, 1.0 - 1e-6))
        g_ctx_te_map[k] = td["eg"]
    z_ctx_all_te = np.mean(list(z_ctx_te_map.values()), axis=0)
    g_ctx_all_te = np.mean(list(g_ctx_te_map.values()), axis=0)

    q10_mod = CompactQ10Residual(all_meta).fit(tr)
    g_q10_te, z_q10_te = q10_mod.predict(te)

    # Full-train embed_q10 test predictions if needed
    need_eq10 = chosen_name in (
        "0.45*E4+0.45*ctx_all+0.10*eq10+0.35*q10",
        "NestedStack(C=0.05)",
        "0.425*mix+0.425*Stack+0.15*eq10",
        "StackQ(C=0.05)",
        "HybQ(C=0.05)",
    )
    if need_eq10:
        print("Fitting full-train embed_q10 & GBDT on CPU for test blend...", flush=True)
        g_eq10_te, pb_eq10_te = fit_full_embed_q10(tr, te)
        z_eq10_te = logit(np.clip(pb_eq10_te, 1e-6, 1.0 - 1e-6))
    else:
        g_eq10_te = z_eq10_te = None

    if chosen_name == "0.5*E4+0.5*ctx_all+0.35*q10":
        z_te = 0.5 * z_e4_te + 0.5 * z_ctx_all_te + 0.35 * z_q10_te
        g_te = 0.5 * g_e4_te + 0.5 * g_ctx_all_te + 0.40 * g_q10_te
    elif chosen_name == "0.4*E4+0.6*ctx_all+0.35*q10":
        z_te = 0.4 * z_e4_te + 0.6 * z_ctx_all_te + 0.35 * z_q10_te
        g_te = 0.4 * g_e4_te + 0.6 * g_ctx_all_te + 0.40 * g_q10_te
    elif chosen_name == "0.45*E4+0.45*ctx_all+0.10*eq10+0.35*q10":
        z_te = 0.45 * z_e4_te + 0.45 * z_ctx_all_te + 0.10 * z_eq10_te + 0.35 * z_q10_te
        g_te = 0.45 * g_e4_te + 0.45 * g_ctx_all_te + 0.10 * g_eq10_te + 0.40 * g_q10_te
    else:
        # Fit full-train GBDTs and stacker on 15-fold OOF meta features
        from research.exp005_tabular_cv import fit_predict_hgb, fit_predict_lgbm, fit_predict_xgb

        s_idx = StaticMetaIndex.build(
            pd.concat([tr[["id", "venue", "year", "title", "authors", "doi"]], te[["id", "venue", "year", "title", "authors", "doi"]]], ignore_index=True)
        )
        ext = Q10FeatureExtractor(s_idx).fit(tr)
        Xtr_df = ext.transform(tr, loo=True)
        Xte_df = ext.transform(te, loo=False)
        tcols = [c for c in Xtr_df.columns if not c.startswith("svd_")]
        ytr = tr["label"].to_numpy(int)
        g_lgb, p_lgb = fit_predict_lgbm(Xtr_df[tcols].to_numpy(np.float32), ytr, Xte_df[tcols].to_numpy(np.float32), seed=0)
        g_xgb, p_xgb = fit_predict_xgb(Xtr_df[tcols].to_numpy(np.float32), ytr, Xte_df[tcols].to_numpy(np.float32), seed=0)
        g_hgb, p_hgb = fit_predict_hgb(Xtr_df[tcols].to_numpy(np.float32), ytr, Xte_df[tcols].to_numpy(np.float32), seed=0)
        z_gbdt_te = np.mean([logit(np.clip(p, 1e-6, 1.0 - 1e-6)) for p in (p_lgb, p_xgb, p_hgb)], axis=0)
        g_gbdt_te = np.mean([g_lgb, g_xgb, g_hgb], axis=0)

        from src.models import _compact_q10_matrix, _compact_q10_meta

        id_meta = _compact_q10_meta(all_meta)
        q10_te_mat = _compact_q10_matrix(id_meta, tr, te)
        if chosen_name in ("StackQ(C=0.05)", "HybQ(C=0.05)"):
            assert X_meta_q is not None
            X_fit = X_meta_q
            X_meta_te = np.column_stack(
                [z_e4_te]
                + [logit(np.clip(ctx_models[k][1][qc], 1e-6, 1.0 - 1e-6)) for k in sorted(ctx_models) for qc in ("q2", "q3", "q4", "q5")]
                + [z_eq10_te, z_gbdt_te, g_e4_te, g_ctx_all_te, g_eq10_te, g_gbdt_te, q10_te_mat]
            )
        else:
            X_fit = X_meta
            X_meta_te = np.column_stack(
                [z_e4_te] + [z_ctx_te_map[k] for k in sorted(ctx_models)] + [z_eq10_te, z_gbdt_te, g_e4_te, g_ctx_all_te, g_eq10_te, g_gbdt_te, q10_te_mat]
            )
        mu, sd = X_fit.mean(0), X_fit.std(0) + 1e-9
        clf_st = LogisticRegression(C=0.05, max_iter=1000).fit((X_fit - mu) / sd, yb)
        reg_st = Ridge(alpha=200.0).fit((X_fit - mu) / sd, yg)
        z_st_te = logit(np.clip(clf_st.predict_proba((X_meta_te - mu) / sd)[:, 1], 1e-6, 1.0 - 1e-6))
        g_st_te = reg_st.predict((X_meta_te - mu) / sd)
        if chosen_name in ("NestedStack(C=0.05)", "StackQ(C=0.05)"):
            z_te, g_te = z_st_te, g_st_te
        else:
            z_te = 0.425 * (0.5 * z_e4_te + 0.5 * z_ctx_all_te + 0.35 * z_q10_te) + 0.425 * z_st_te + 0.15 * z_eq10_te
            g_te = 0.425 * (0.5 * g_e4_te + 0.5 * g_ctx_all_te + 0.40 * g_q10_te) + 0.425 * g_st_te + 0.15 * g_eq10_te

    pb_te = _prob(z_te)
    priority = to_priority(g_te, pb_te, t_best)

    sub_path = ROOT / a.sub_dir / f"{a.name}.csv"
    sub_path.parent.mkdir(parents=True, exist_ok=True)
    with open(sub_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("id,priority\n")
        for i, p in zip(te["id"], priority):
            fh.write(f"{i},{p:.6f}\n")

    out_dir = ROOT / "outputs" / a.name
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(out_dir / "test_predictions.npz", id=te["id"].to_numpy(), eg=g_te, pb=pb_te)
    report = {
        "name": a.name,
        "chosen_candidate": chosen_name,
        "ctx_models": list(ctx_models),
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "threshold": t_best,
        "cv_all_15f": results[chosen_name]["all_15f"],
        "cv_at_threshold": cv_best,
        "test": {
            "n_selected": int((priority > 0).sum()),
            "n_total": len(priority),
            "mean_pb": float(pb_te.mean()),
            "selected_by_venue": te.loc[priority > 0, "venue"].value_counts().to_dict(),
        },
        "submission": {"path": str(sub_path.relative_to(ROOT)).replace("\\", "/"), "sha256": sha256(sub_path)},
        "env": {"python": platform.python_version(), "numpy": np.__version__, "sklearn": sklearn.__version__},
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {report['submission']['path']} sha256={report['submission']['sha256'][:16]}... selected={report['test']['n_selected']}/596")
    return subprocess.call([
        sys.executable, "-I", str(ROOT / "tools" / "validate_submission.py"),
        str(sub_path), "--test", str(ROOT / "data" / "raw" / "Test.csv"),
    ])


if __name__ == "__main__":
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=1):
        raise SystemExit(main())
