"""Kaggle T4 x2 Trainer & Evaluator for EXP-010 (TabPFN v2 + TabICL + CatBoost).

Run inside /kaggle/working/exp010_code:
  python scripts/kaggle_train_tabpfn.py --mode self_test --data-dir data/interim
  CUDA_VISIBLE_DEVICES=0 python scripts/kaggle_train_tabpfn.py --mode train --worker tabpfn --data-dir data/interim --out-dir /kaggle/working/exp010_outputs
  CUDA_VISIBLE_DEVICES=1 python scripts/kaggle_train_tabpfn.py --mode train --worker tabicl_cb --data-dir data/interim --out-dir /kaggle/working/exp010_outputs
  python scripts/kaggle_train_tabpfn.py --mode eval_summary --data-dir data/interim --out-dir /kaggle/working/exp010_outputs
"""
from __future__ import annotations

import argparse
import gc
import inspect
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

GAIN = np.array([0.0, 0.25, 0.5, 0.75, 1.0], dtype=np.float64)
SEEDS = (0, 1, 2)
VIEWS = ("feat_all", "feat_noq10", "meta")


def _logit(p: np.ndarray) -> np.ndarray:
    pc = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(pc / (1.0 - pc))


def _prob(z: np.ndarray) -> np.ndarray:
    zc = np.clip(np.asarray(z, dtype=np.float64), -20.0, 20.0)
    return 1.0 / (1.0 + np.exp(-zc))


def _free_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _filter_kwargs(fn, desired: dict) -> dict:
    try:
        sig = inspect.signature(fn)
        if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
            return desired
        return {k: v for k, v in desired.items() if k in sig.parameters}
    except Exception:
        return {}


def make_tabpfn_clf(seed: int):
    from tabpfn import TabPFNClassifier
    from tabpfn.constants import ModelVersion

    kw = dict(device="cuda" if torch.cuda.is_available() else "cpu", n_estimators=16, random_state=seed)
    try:
        fn = TabPFNClassifier.create_default_for_version
        filtered = _filter_kwargs(fn, kw)
        return fn(ModelVersion.V2, **filtered)
    except Exception as exc:
        print(f"[WARN] TabPFNClassifier.create_default_for_version(V2) fallback ({exc}); trying constructor", flush=True)
        return TabPFNClassifier(**_filter_kwargs(TabPFNClassifier.__init__, kw))


def make_tabpfn_reg(seed: int):
    from tabpfn import TabPFNRegressor
    from tabpfn.constants import ModelVersion

    kw = dict(device="cuda" if torch.cuda.is_available() else "cpu", n_estimators=16, random_state=seed)
    try:
        fn = TabPFNRegressor.create_default_for_version
        filtered = _filter_kwargs(fn, kw)
        return fn(ModelVersion.V2, **filtered)
    except Exception as exc:
        print(f"[WARN] TabPFNRegressor.create_default_for_version(V2) fallback ({exc}); trying constructor", flush=True)
        return TabPFNRegressor(**_filter_kwargs(TabPFNRegressor.__init__, kw))


def make_tabicl_clf(seed: int):
    from tabicl import TabICLClassifier

    kw = dict(device="cuda" if torch.cuda.is_available() else "cpu", n_estimators=16, random_state=seed)
    return TabICLClassifier(**_filter_kwargs(TabICLClassifier.__init__, kw))


def make_tabicl_reg(seed: int):
    try:
        from tabicl import TabICLRegressor

        kw = dict(device="cuda" if torch.cuda.is_available() else "cpu", n_estimators=16, random_state=seed)
        return TabICLRegressor(**_filter_kwargs(TabICLRegressor.__init__, kw))
    except ImportError:
        return None


def _probs_to_5(P: np.ndarray, classes: np.ndarray) -> np.ndarray:
    """Map predicted probabilities onto ordered label classes [1, 2, 3, 4, 5]."""
    out = np.zeros((P.shape[0], 5), dtype=np.float64)
    for j, c in enumerate(np.asarray(classes, dtype=int)):
        if 1 <= c <= 5:
            out[:, c - 1] = P[:, j]
    row_s = np.maximum(out.sum(axis=1, keepdims=True), 1e-12)
    return out / row_s


def _ordinal_from_5(P5: np.ndarray) -> np.ndarray:
    """Return [q2, q3, q4, q5] cumulative ordinal probabilities."""
    return np.column_stack([P5[:, k:].sum(axis=1) for k in range(1, 5)])


def _fit_predict_tabpfn(Xtr: np.ndarray, ytr: np.ndarray, Xva: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    clf5 = make_tabpfn_clf(seed)
    clf5.fit(Xtr, ytr)
    P5 = _probs_to_5(clf5.predict_proba(Xva), clf5.classes_)
    qs = _ordinal_from_5(P5)
    eg_mc = P5 @ GAIN

    clf2 = make_tabpfn_clf(seed + 100)
    clf2.fit(Xtr, (ytr > 1).astype(int))
    pb_bin = clf2.predict_proba(Xva)[:, 1]

    reg = make_tabpfn_reg(seed + 200)
    reg.fit(Xtr, ((ytr - 1) / 4.0).astype(np.float32))
    eg_reg = np.clip(reg.predict(Xva), 0.0, 1.0)

    pb = 0.5 * qs[:, 0] + 0.5 * pb_bin
    eg = 0.5 * eg_mc + 0.5 * eg_reg
    return pb, eg, qs


def _fit_predict_tabicl(Xtr: np.ndarray, ytr: np.ndarray, Xva: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    clf5 = make_tabicl_clf(seed)
    clf5.fit(Xtr, ytr)
    P5 = _probs_to_5(clf5.predict_proba(Xva), clf5.classes_)
    qs = _ordinal_from_5(P5)
    eg_mc = P5 @ GAIN

    clf2 = make_tabicl_clf(seed + 100)
    clf2.fit(Xtr, (ytr > 1).astype(int))
    pb_bin = clf2.predict_proba(Xva)[:, 1]

    reg = make_tabicl_reg(seed + 200)
    if reg is not None:
        reg.fit(Xtr, ((ytr - 1) / 4.0).astype(np.float32))
        eg_reg = np.clip(reg.predict(Xva), 0.0, 1.0)
        eg = 0.5 * eg_mc + 0.5 * eg_reg
    else:
        eg = eg_mc

    pb = 0.5 * qs[:, 0] + 0.5 * pb_bin
    return pb, eg, qs


def _fit_predict_catboost(Xtr: np.ndarray, ytr: np.ndarray, Xva: np.ndarray, seed: int, use_gpu: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    from catboost import CatBoostClassifier, CatBoostRegressor

    task_type = "GPU" if (use_gpu and torch.cuda.is_available()) else "CPU"
    common = dict(
        depth=4,
        l2_leaf_reg=10.0,
        iterations=700,
        learning_rate=0.03,
        random_seed=seed,
        task_type=task_type,
        verbose=0,
    )
    if task_type == "CPU":
        common["thread_count"] = 2

    try:
        clf5 = CatBoostClassifier(loss_function="MultiClass", **common)
        clf5.fit(Xtr, ytr)
        P5 = _probs_to_5(clf5.predict_proba(Xva), clf5.classes_)

        clf2 = CatBoostClassifier(loss_function="Logloss", **common)
        clf2.fit(Xtr, (ytr > 1).astype(int))
        pb_bin = clf2.predict_proba(Xva)[:, 1]

        reg = CatBoostRegressor(loss_function="RMSE", **common)
        reg.fit(Xtr, ((ytr - 1) / 4.0).astype(np.float32))
        eg_reg = np.clip(reg.predict(Xva), 0.0, 1.0)
    except Exception as exc:
        if task_type == "GPU":
            print(f"[WARN] CatBoost GPU failed ({exc}); retrying on CPU", flush=True)
            return _fit_predict_catboost(Xtr, ytr, Xva, seed=seed, use_gpu=False)
        raise

    qs = _ordinal_from_5(P5)
    pb = 0.5 * qs[:, 0] + 0.5 * pb_bin
    eg = 0.5 * (P5 @ GAIN) + 0.5 * eg_reg
    return pb, eg, qs


def _get_split(pack, view: str, key: str | None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if view == "meta":
        if key is None:
            return pack["Xb_full_tr"], pack["yb_full_tr"].astype(int), pack["Xb_full_te"]
        return pack[f"Xb_tr_{key}"], pack[f"yb_tr_{key}"].astype(int), pack[f"Xb_va_{key}"]

    mask = pack["noq10_mask"].astype(bool) if view == "feat_noq10" else slice(None)
    if key is None:
        return pack["Xa_full_tr"][:, mask], pack["y_full_tr"].astype(int), pack["Xa_full_te"][:, mask]
    return pack[f"Xa_tr_{key}"][:, mask], pack[f"y_tr_{key}"].astype(int), pack[f"Xa_va_{key}"][:, mask]


def run_family(family: str, fit_fn, pack, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    te_ids = pack["te_ids"].astype(np.int64)
    ha_map = dict(zip(pack["oof_id"].astype(int).tolist(), pack["oof_has_abs"].astype(int).tolist()))

    for view in VIEWS:
        stem = f"exp010_{family}_{view}"
        t_v = time.time()
        print(f"\n[{family}] Starting view={view} (15 folds + 3-seed Test)...", flush=True)
        oof_rows = []
        for s in SEEDS:
            for f in range(5):
                tf = time.time()
                key = f"s{s}_f{f}"
                Xtr, ytr, Xva = _get_split(pack, view, key)
                yva = pack[f"y_va_{key}"].astype(int)
                id_va = pack[f"id_va_{key}"].astype(np.int64)
                ven_va = pack[f"ven_va_{key}"]

                pb, eg, qs = fit_fn(Xtr, ytr, Xva, seed=s * 10 + f)
                assert np.isfinite(pb).all() and np.isfinite(eg).all() and np.isfinite(qs).all()
                qs[:, 0] = pb
                fold_auc = float(roc_auc_score((yva > 1).astype(int), pb))
                oof_rows.append(
                    pd.DataFrame({
                        "seed": s,
                        "fold": f,
                        "id": id_va,
                        "label": yva,
                        "venue": ven_va,
                        "pb": pb,
                        "eg": eg,
                        "q2": qs[:, 0],
                        "q3": qs[:, 1],
                        "q4": qs[:, 2],
                        "q5": qs[:, 3],
                    })
                )
                print(f"  [{stem}] {key} Xtr={Xtr.shape} Xva={Xva.shape} fold_AUC={fold_auc:.4f} ({time.time() - tf:.1f}s)", flush=True)
            _free_gpu()

        df_oof = pd.concat(oof_rows, ignore_index=True).sort_values(["seed", "fold", "id"]).reset_index(drop=True)
        yb = (df_oof["label"].to_numpy(int) > 1).astype(int)
        ha = np.array([ha_map[int(i)] for i in df_oof["id"]], dtype=int) == 1
        auc_all = float(roc_auc_score(yb, df_oof["pb"]))
        auc_abs1 = float(roc_auc_score(yb[ha], df_oof["pb"].to_numpy()[ha]))
        v_aucs = {v: round(float(roc_auc_score(yb[(df_oof["venue"] == v).to_numpy()], df_oof["pb"].to_numpy()[(df_oof["venue"] == v).to_numpy()])), 4) for v in ("cav", "kr", "lics", "lpnmr")}
        print(f"[DONE OOF] {stem} | AUC={auc_all:.4f} (abs1={auc_abs1:.4f}) | venues={v_aucs} ({time.time() - t_v:.1f}s)", flush=True)

        # Full-train Test inference bagged over seeds 0, 1, 2
        X_ftr, y_ftr, X_fte = _get_split(pack, view, None)
        pb_te_s, eg_te_s, qs_te_s = [], [], []
        for s in SEEDS:
            pbt, egt, qst = fit_fn(X_ftr, y_ftr, X_fte, seed=500 + s)
            pb_te_s.append(pbt)
            eg_te_s.append(egt)
            qs_te_s.append(qst)
        pb_te = np.mean(pb_te_s, axis=0)
        eg_te = np.mean(eg_te_s, axis=0)
        qs_te = np.mean(qs_te_s, axis=0)
        qs_te[:, 0] = pb_te
        assert np.isfinite(pb_te).all() and np.isfinite(eg_te).all() and np.isfinite(qs_te).all()

        df_oof.to_csv(out_dir / f"{stem}_oof.csv", index=False)
        np.savez(
            out_dir / f"test_pred_{stem}.npz",
            id=te_ids,
            pb=pb_te.astype(np.float64),
            eg=eg_te.astype(np.float64),
            q2=qs_te[:, 0].astype(np.float64),
            q3=qs_te[:, 1].astype(np.float64),
            q4=qs_te[:, 2].astype(np.float64),
            q5=qs_te[:, 3].astype(np.float64),
        )
        _free_gpu()


def self_test(data_dir: Path) -> int:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    import score as score_mod

    assert score_mod.selftest() == 0, "tools/score.py selftest failed"
    pack = np.load(data_dir / "exp010_tabpfn_pack.npz", allow_pickle=False)
    print(
        f"Pack loaded OK: Xa_tr_s0_f0={pack['Xa_tr_s0_f0'].shape}, Xb_tr_s0_f0={pack['Xb_tr_s0_f0'].shape}, "
        f"Xa_full_tr={pack['Xa_full_tr'].shape}, Xb_full_tr={pack['Xb_full_tr'].shape}, te={pack['te_ids'].shape}",
        flush=True,
    )
    rng = np.random.default_rng(0)
    Xd = rng.normal(size=(60, 12)).astype(np.float32)
    yd = rng.integers(1, 6, size=60)
    Xq = rng.normal(size=(15, 12)).astype(np.float32)

    t0 = time.time()
    p1, g1, q1 = _fit_predict_tabpfn(Xd, yd, Xq, seed=0)
    assert np.isfinite(p1).all() and np.isfinite(g1).all() and q1.shape == (15, 4)
    print(f"TabPFN v2 dummy OK ({time.time() - t0:.1f}s) | pb_mean={p1.mean():.3f}", flush=True)

    t1 = time.time()
    p2, g2, q2 = _fit_predict_tabicl(Xd, yd, Xq, seed=0)
    assert np.isfinite(p2).all() and np.isfinite(g2).all() and q2.shape == (15, 4)
    print(f"TabICL dummy OK ({time.time() - t1:.1f}s) | pb_mean={p2.mean():.3f}", flush=True)

    t2 = time.time()
    p3, g3, q3 = _fit_predict_catboost(Xd, yd, Xq, seed=0)
    assert np.isfinite(p3).all() and np.isfinite(g3).all() and q3.shape == (15, 4)
    print(f"CatBoost dummy OK ({time.time() - t2:.1f}s) | pb_mean={p3.mean():.3f}", flush=True)
    return 0


def _score_arrays_vec(ids: np.ndarray, prio: np.ndarray, y: np.ndarray) -> float:
    chosen = np.where(prio > 0.0)[0]
    if len(chosen) == 0:
        return 0.0
    order_idx = sorted(chosen.tolist(), key=lambda i: (-float(prio[i]), str(int(ids[i]))))
    ranks = np.arange(1, len(order_idx) + 1, dtype=np.float64)
    w = 1.0 / np.log2(ranks + 1.0)
    q = float(np.dot(w, (y[order_idx] - 1.0) / 4.0) / w.sum())
    pos = int((y > 1).sum())
    r = float((y[order_idx] > 1).sum() / pos) if pos > 0 else 0.0
    return 0.0 if (q == 0.0 or r == 0.0) else float(2.0 * q * r / (q + r))


def _eval_t55(pb: np.ndarray, eg: np.ndarray, seeds: np.ndarray, folds: np.ndarray, ids: np.ndarray, y: np.ndarray) -> tuple[float, np.ndarray]:
    fold_sc = []
    for s in SEEDS:
        ms = seeds == s
        for f in range(5):
            mv = ms & (folds == f)
            sel = pb[mv] >= 0.55
            prio = np.zeros(int(mv.sum()), dtype=np.float64)
            if sel.any():
                vals = eg[mv][sel]
                lo, hi = float(vals.min()), float(vals.max())
                prio[sel] = 1.0 + 9.0 * (vals - lo) / max(hi - lo, 1e-12)
            fold_sc.append(_score_arrays_vec(ids[mv], prio, y[mv]))
    arr = np.asarray(fold_sc, dtype=np.float64)
    return float(arr.mean()), arr


def eval_summary(data_dir: Path, out_dir: Path) -> int:
    pack = np.load(data_dir / "exp010_tabpfn_pack.npz", allow_pickle=False)
    seeds = pack["oof_seed"].astype(int)
    folds_a = pack["oof_fold"].astype(int)
    ids = pack["oof_id"].astype(int)
    y = pack["oof_label"].astype(int)
    yb = (y > 1).astype(int)
    ven = pack["oof_venue"]
    ha = pack["oof_has_abs"].astype(int) == 1

    v2_pb = pack["oof_v2_pb"].astype(np.float64)
    v2_eg = pack["oof_v2_eg"].astype(np.float64)
    z_v2 = _logit(v2_pb)
    cv_v2, arr_v2 = _eval_t55(v2_pb, v2_eg, seeds, folds_a, ids, y)
    auc_v2 = float(roc_auc_score(yb, v2_pb))

    # Build index map to align downloaded CSVs cleanly to oof_* order
    oof_key_pos = {(int(s), int(f), int(i)): idx for idx, (s, f, i) in enumerate(zip(seeds, folds_a, ids))}
    results: list[dict] = []
    loaded: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    print(f"\nBaseline EXP007_v2 FixedT55={cv_v2:.5f} | AUC={auc_v2:.4f} (abs1={roc_auc_score(yb[ha], v2_pb[ha]):.4f})")
    print("\n=== EXP-010 STANDALONE & BLEND BENCHMARK (15-FOLD FixedT55 vs EXP007_v2) ===")
    for csv_p in sorted(out_dir.glob("exp010_*_oof.csv")):
        stem = csv_p.stem[:-4]
        df = pd.read_csv(csv_p)
        perm = [oof_key_pos[(int(r.seed), int(r.fold), int(r.id))] for r in df.itertuples(index=False)]
        pb_a = np.zeros(len(y), dtype=np.float64)
        eg_a = np.zeros(len(y), dtype=np.float64)
        pb_a[perm] = df["pb"].to_numpy(np.float64)
        eg_a[perm] = df["eg"].to_numpy(np.float64)
        loaded[stem] = (pb_a, eg_a)

        cv_s, arr_s = _eval_t55(pb_a, eg_a, seeds, folds_a, ids, y)
        auc_all = float(roc_auc_score(yb, pb_a))
        auc_abs1 = float(roc_auc_score(yb[ha], pb_a[ha]))
        corr_v2 = float(np.corrcoef(_logit(pb_a), z_v2)[0, 1])

        best_w, best_cv, best_arr = 0.0, cv_v2, arr_v2
        zm = _logit(pb_a)
        for w in (0.05, 0.10, 0.15, 0.20, 0.30, 0.50):
            pb_b = _prob((1.0 - w) * z_v2 + w * zm)
            eg_b = (1.0 - w) * v2_eg + w * eg_a
            cv_b, arr_b = _eval_t55(pb_b, eg_b, seeds, folds_a, ids, y)
            if cv_b > best_cv:
                best_w, best_cv, best_arr = w, cv_b, arr_b

        d = best_arr - arr_v2
        seed_d = {str(s): round(float(d[s * 5 : (s + 1) * 5].mean()), 5) for s in SEEDS}
        row = {
            "model": stem,
            "auc": round(auc_all, 4),
            "auc_abs1": round(auc_abs1, 4),
            "standalone_T55": round(cv_s, 5),
            "corr_v2": round(corr_v2, 4),
            "best_w": best_w,
            "blend_T55": round(best_cv, 5),
            "delta_vs_v2": round(float(d.mean()), 5),
            "wins_15": int((d > 0).sum()),
            "seed_d": seed_d,
        }
        results.append(row)
        print(
            f"  {stem:28s} | AUC={auc_all:.4f} (abs1={auc_abs1:.4f}) corr={corr_v2:.3f} T55={cv_s:.5f} | "
            f"best_w={best_w:.2f} -> blend={best_cv:.5f} d={d.mean():+.5f} ({int((d>0).sum()):2d}/15) {seed_d}",
            flush=True,
        )

    # Also evaluate multi-family blend (V2 + TabPFN + TabICL + CatBoost) if available
    tab_meta_keys = [k for k in ("exp010_tabpfn_meta", "exp010_tabicl_meta", "exp010_catboost_meta") if k in loaded]
    if len(tab_meta_keys) >= 2:
        zm_tab = np.mean([_logit(loaded[k][0]) for k in tab_meta_keys], axis=0)
        gm_tab = np.mean([loaded[k][1] for k in tab_meta_keys], axis=0)
        pb_tm = _prob(zm_tab)
        cv_tm, _ = _eval_t55(pb_tm, gm_tab, seeds, folds_a, ids, y)
        print(f"\n  Meta ensemble ({'+'.join(k.split('_')[1] for k in tab_meta_keys)}) standalone T55={cv_tm:.5f}, AUC={roc_auc_score(yb, pb_tm):.4f}")
        for w in (0.10, 0.20, 0.30, 0.40):
            pb_b = _prob((1.0 - w) * z_v2 + w * zm_tab)
            eg_b = (1.0 - w) * v2_eg + w * gm_tab
            cv_b, arr_b = _eval_t55(pb_b, eg_b, seeds, folds_a, ids, y)
            d = arr_b - arr_v2
            print(f"    (1-{w:.2f})*V2 + {w:.2f}*TabEns -> T55={cv_b:.5f} d={d.mean():+.5f} ({int((d>0).sum()):2d}/15) AUC={roc_auc_score(yb, pb_b):.4f}")

    (out_dir / "exp010_kaggle_summary.json").write_text(
        json.dumps({"baseline_v2": {"T55": round(cv_v2, 5), "auc": round(auc_v2, 4)}, "models": results}, indent=2),
        encoding="utf-8",
    )
    print(f"\nSaved {out_dir / 'exp010_kaggle_summary.json'}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["self_test", "train", "eval_summary"])
    ap.add_argument("--worker", choices=["tabpfn", "tabicl_cb"])
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", default="/kaggle/working/exp010_outputs")
    a = ap.parse_args()

    data_dir = Path(a.data_dir)
    out_dir = Path(a.out_dir)

    if a.mode == "self_test":
        return self_test(data_dir)
    if a.mode == "eval_summary":
        return eval_summary(data_dir, out_dir)

    pack = np.load(data_dir / "exp010_tabpfn_pack.npz", allow_pickle=False)
    if a.worker == "tabpfn":
        run_family("tabpfn", _fit_predict_tabpfn, pack, out_dir)
    elif a.worker == "tabicl_cb":
        run_family("tabicl", _fit_predict_tabicl, pack, out_dir)
        run_family("catboost", _fit_predict_catboost, pack, out_dir)
    else:
        raise ValueError("--worker is required for --mode train")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
