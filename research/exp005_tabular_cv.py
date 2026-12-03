"""Phase 1 (EXP-005): 15-fold CV for Q-10 + Graph + Clustering tabular & linear models.

    .venv-gpu\\Scripts\\python.exe -m research.exp005_tabular_cv

Trains 4 diverse models strictly inside each of the 15 folds of src/validation.py:
  1. tab_lgbm      LightGBM (binary + L2 + 4-head ordinal)
  2. tab_xgb       XGBoost (binary + L2 + 4-head ordinal)
  3. tab_hgb       HistGradientBoosting (binary + L2)
  4. embed_q10     EmbedLogReg-Q10 (TF-IDF + 7-emb + Q-10/Graph/Cluster standardized features -> LogReg)

Saves 15-fold OOFs to outputs/research/exp005_tab_<name>_oof.pkl and compares standalone + blends with EXP-004.
"""
from __future__ import annotations

import json
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy import sparse
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from research.ens_compare import compare, exp004
from research.finetune_cv import OUT, logit
from src.data import load_all
from src.features_q10 import Q10FeatureExtractor, StaticMetaIndex
from src.models import GAIN, _identity
from src.validation import SEEDS, folds, scored_mask


def _prob_clip(p: np.ndarray) -> np.ndarray:
    return np.clip(p, 1e-6, 1.0 - 1e-6)


def fit_predict_lgbm(Xtr: np.ndarray, ytr: np.ndarray, Xva: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    yb = (ytr > 1).astype(int)
    yg = (ytr - 1) / 4.0
    common = dict(
        max_depth=3,
        num_leaves=7,
        min_child_samples=35,
        colsample_bytree=0.5,
        subsample=0.8,
        subsample_freq=1,
        reg_alpha=2.0,
        reg_lambda=15.0,
        learning_rate=0.03,
        n_estimators=220,
        n_jobs=4,
        verbose=-1,
    )
    clf = lgb.LGBMClassifier(**common, random_state=seed).fit(Xtr, yb)
    pb_bin = clf.predict_proba(Xva)[:, 1]
    reg = lgb.LGBMRegressor(**common, random_state=seed + 10).fit(Xtr, yg)
    eg_reg = reg.predict(Xva)

    ords = []
    for k, thr in enumerate((2, 3, 4, 5)):
        c_k = lgb.LGBMClassifier(**common, random_state=seed + 20 + k).fit(Xtr, (ytr >= thr).astype(int))
        ords.append(c_k.predict_proba(Xva)[:, 1])
    ords = np.column_stack(ords)
    eg_ord = ords.mean(axis=1)
    pb = 1.0 / (1.0 + np.exp(-(0.7 * logit(_prob_clip(pb_bin)) + 0.3 * logit(_prob_clip(ords[:, 0])))))
    eg = 0.5 * np.clip(eg_reg, 0.0, 1.0) + 0.5 * eg_ord
    return eg, pb


def fit_predict_xgb(Xtr: np.ndarray, ytr: np.ndarray, Xva: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    yb = (ytr > 1).astype(int)
    yg = (ytr - 1) / 4.0
    common = dict(
        max_depth=2,
        min_child_weight=25,
        colsample_bytree=0.5,
        subsample=0.8,
        reg_alpha=2.0,
        reg_lambda=20.0,
        learning_rate=0.03,
        n_estimators=240,
        tree_method="hist",
        n_jobs=4,
        verbosity=0,
    )
    clf = xgb.XGBClassifier(**common, random_state=seed, eval_metric="logloss").fit(Xtr, yb)
    pb_bin = clf.predict_proba(Xva)[:, 1]
    reg = xgb.XGBRegressor(**common, random_state=seed + 10, eval_metric="rmse").fit(Xtr, yg)
    eg_reg = reg.predict(Xva)

    ords = []
    for k, thr in enumerate((2, 3, 4, 5)):
        c_k = xgb.XGBClassifier(**common, random_state=seed + 20 + k, eval_metric="logloss").fit(
            Xtr, (ytr >= thr).astype(int)
        )
        ords.append(c_k.predict_proba(Xva)[:, 1])
    ords = np.column_stack(ords)
    eg_ord = ords.mean(axis=1)
    pb = 1.0 / (1.0 + np.exp(-(0.7 * logit(_prob_clip(pb_bin)) + 0.3 * logit(_prob_clip(ords[:, 0])))))
    eg = 0.5 * np.clip(eg_reg, 0.0, 1.0) + 0.5 * eg_ord
    return eg, pb


def fit_predict_hgb(Xtr: np.ndarray, ytr: np.ndarray, Xva: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    yb = (ytr > 1).astype(int)
    yg = (ytr - 1) / 4.0
    common = dict(max_depth=3, max_leaf_nodes=7, min_samples_leaf=35, l2_regularization=20.0, learning_rate=0.03, max_iter=200)
    clf = HistGradientBoostingClassifier(**common, random_state=seed).fit(Xtr, yb)
    reg = HistGradientBoostingRegressor(**common, random_state=seed + 10).fit(Xtr, yg)
    return np.clip(reg.predict(Xva), 0.0, 1.0), clf.predict_proba(Xva)[:, 1]


def fit_predict_embed_q10(
    f_df: pd.DataFrame, v_df: pd.DataFrame, Xtr: np.ndarray, Xva: np.ndarray, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    word = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, strip_accents="unicode").fit(f_df["title"])
    char = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True, strip_accents="unicode", max_features=30000
    ).fit(f_df["title"])
    cat = OneHotEncoder(handle_unknown="ignore").fit(f_df[["venue", "year"]].astype(str))
    auth = CountVectorizer(analyzer=_identity, binary=True, min_df=2).fit(f_df["authors"])

    sc = StandardScaler().fit(Xtr)
    # Weight dense Q10+SVD+kNN features modestly relative to high-dim TF-IDF
    Xtr_s = sparse.hstack([
        word.transform(f_df["title"]),
        char.transform(f_df["title"]),
        cat.transform(f_df[["venue", "year"]].astype(str)),
        auth.transform(f_df["authors"]),
        sparse.csr_matrix(0.25 * sc.transform(Xtr)),
    ]).tocsr()
    Xva_s = sparse.hstack([
        word.transform(v_df["title"]),
        char.transform(v_df["title"]),
        cat.transform(v_df[["venue", "year"]].astype(str)),
        auth.transform(v_df["authors"]),
        sparse.csr_matrix(0.25 * sc.transform(Xva)),
    ]).tocsr()

    ytr = f_df["label"].to_numpy()
    multi = LogisticRegression(C=0.35, max_iter=3000, random_state=seed).fit(Xtr_s, ytr)
    bin_m = LogisticRegression(C=0.35, max_iter=3000, random_state=seed).fit(Xtr_s, ytr > 1)
    P = multi.predict_proba(Xva_s)
    full = np.zeros((len(v_df), 5))
    for j, c in enumerate(multi.classes_):
        full[:, c - 1] = P[:, j]
    return full @ GAIN, bin_m.predict_proba(Xva_s)[:, 1]


def main():
    t0 = time.time()
    tr, te = load_all()
    all_meta = pd.concat(
        [tr[["id", "venue", "year", "title", "authors", "doi"]], te[["id", "venue", "year", "title", "authors", "doi"]]],
        ignore_index=True,
    )
    s_idx = StaticMetaIndex.build(all_meta)
    print(f"StaticMetaIndex built in {time.time() - t0:.1f}s", flush=True)

    buckets: dict[str, list[pd.DataFrame]] = {k: [] for k in ("tab_lgbm", "tab_xgb", "tab_hgb", "embed_q10")}

    for seed in SEEDS:
        for k, (ia, iv) in enumerate(folds(tr, seed)):
            tf = time.time()
            f_df = tr.iloc[ia]
            v_df = tr.iloc[iv]
            v_df = v_df[scored_mask(v_df)]

            ext = Q10FeatureExtractor(s_idx).fit(f_df)
            Xtr_df = ext.transform(f_df, loo=True)
            Xva_df = ext.transform(v_df, loo=False)
            tree_cols = [c for c in Xtr_df.columns if not c.startswith("svd_")]
            Xtr_tree = Xtr_df[tree_cols].to_numpy(np.float32)
            Xva_tree = Xva_df[tree_cols].to_numpy(np.float32)
            Xtr = Xtr_df.to_numpy(np.float32)
            Xva = Xva_df.to_numpy(np.float32)
            ytr = f_df["label"].to_numpy(int)

            preds = {
                "tab_lgbm": fit_predict_lgbm(Xtr_tree, ytr, Xva_tree, seed=seed),
                "tab_xgb": fit_predict_xgb(Xtr_tree, ytr, Xva_tree, seed=seed),
                "tab_hgb": fit_predict_hgb(Xtr_tree, ytr, Xva_tree, seed=seed),
                "embed_q10": fit_predict_embed_q10(f_df, v_df, Xtr, Xva, seed=seed),
            }
            for mname, (eg, pb) in preds.items():
                buckets[mname].append(
                    pd.DataFrame({
                        "seed": seed,
                        "fold": k,
                        "id": v_df["id"].to_numpy(int),
                        "label": v_df["label"].to_numpy(int),
                        "venue": v_df["venue"].to_numpy(),
                        "eg": eg,
                        "pb": pb,
                    })
                )
            print(f"seed {seed} fold {k} done in {time.time() - tf:.1f}s", flush=True)

    oofs = {}
    for mname, parts in buckets.items():
        df_o = pd.concat(parts, ignore_index=True).set_index(["seed", "fold", "id"]).sort_index()
        path = OUT / f"exp005_{mname}_oof.pkl"
        df_o.to_pickle(path)
        oofs[mname] = df_o
        print(f"saved {path.name} ({len(df_o)} rows)", flush=True)

    _, E = exp004()
    print("\n=== PHASE 1 STANDALONE vs EXP-004 (15 folds) ===", flush=True)
    res = {}
    for mname, df_o in oofs.items():
        df_o = df_o.loc[E.index]
        res[mname] = compare(mname, df_o, E)

    # Blend combinations with EXP-004 (equal/simple weights, no tuning)
    print("\n=== PHASE 1 BLENDS WITH EXP-004 (15 folds) ===", flush=True)
    p_e4 = logit(E.pb.to_numpy())
    p_lgb = logit(_prob_clip(oofs["tab_lgbm"].loc[E.index, "pb"].to_numpy()))
    p_xgb = logit(_prob_clip(oofs["tab_xgb"].loc[E.index, "pb"].to_numpy()))
    p_hgb = logit(_prob_clip(oofs["tab_hgb"].loc[E.index, "pb"].to_numpy()))
    p_eq10 = logit(_prob_clip(oofs["embed_q10"].loc[E.index, "pb"].to_numpy()))

    e_e4 = E.eg.to_numpy()
    e_lgb = oofs["tab_lgbm"].loc[E.index, "eg"].to_numpy()
    e_xgb = oofs["tab_xgb"].loc[E.index, "eg"].to_numpy()
    e_hgb = oofs["tab_hgb"].loc[E.index, "eg"].to_numpy()
    e_eq10 = oofs["embed_q10"].loc[E.index, "eg"].to_numpy()

    p_gbdt = (p_lgb + p_xgb + p_hgb) / 3.0
    e_gbdt = (e_lgb + e_xgb + e_hgb) / 3.0

    combos = {
        "gbdt_avg (lgb+xgb+hgb)": (1 / (1 + np.exp(-p_gbdt)), e_gbdt),
        "0.5*E4 + 0.5*gbdt": (1 / (1 + np.exp(-(0.5 * p_e4 + 0.5 * p_gbdt))), 0.5 * e_e4 + 0.5 * e_gbdt),
        "0.4*E4 + 0.4*gbdt + 0.2*eq10": (
            1 / (1 + np.exp(-(0.4 * p_e4 + 0.4 * p_gbdt + 0.2 * p_eq10))),
            0.4 * e_e4 + 0.4 * e_gbdt + 0.2 * e_eq10,
        ),
        "0.5*E4 + 0.35*lgb + 0.15*eq10": (
            1 / (1 + np.exp(-(0.5 * p_e4 + 0.35 * p_lgb + 0.15 * p_eq10))),
            0.5 * e_e4 + 0.35 * e_lgb + 0.15 * e_eq10,
        ),
    }
    for cname, (pb, eg) in combos.items():
        c = E.copy()
        c["pb"] = pb
        c["eg"] = eg
        res[cname] = compare(cname, c, E)

    (OUT / "exp005_phase1_summary.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\nPhase 1 finished in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=1):
        main()
