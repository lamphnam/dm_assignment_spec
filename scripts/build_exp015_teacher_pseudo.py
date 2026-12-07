"""Build strictly fold-isolated Cross-Family Teacher soft pseudo-labels for EXP-015.

    .venv-gpu\\Scripts\\python.exe -m scripts.build_exp015_teacher_pseudo

Outputs 16 `.npy` files (`shape=(596, 4)`, `dtype=np.float32`, columns `[q2, q3, q4, q5]`)
+ `pseudo_meta.json` into `data/interim/exp015_pseudo/`:
  - `pseudo_s{s}_f{k}.npy` for s in (0, 1, 2), k in 0..4 (fitted strictly on `tr \\ va(s, f)`)
  - `pseudo_full.npy` (fitted on full `tr`)
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from research.exp005_ensemble import _prob
from research.exp008_llm_emb_cv import load_aligned_emb
from research.exp010_audit_local import fast_t55_eval
from research.finetune_cv import OUT, logit
from src.data import ROOT, VENUES, load_all, title_key
from src.features_openalex import OpenAlexIndex, build_fold_graph_matrices, fit_predict_ordinal_logreg
from src.features_q10 import Q10FeatureExtractor, StaticMetaIndex
from src.models import EmbedLogReg, _compact_q10_matrix, _compact_q10_meta, _identity
from src.validation import SEEDS, folds, scored_mask

INTERIM = ROOT / "data" / "interim"
EXP011_FOLDS = ROOT / "outputs" / "kaggle_exp011_raw" / "exp011_outputs" / "folds"
PSEUDO_DIR = INTERIM / "exp015_pseudo"
J3_PRESETS = ("joint_specter2", "joint_bge_large", "joint_e5_large")
Q_COLS = ["q2", "q3", "q4", "q5"]


def _lz_arr(p: np.ndarray) -> np.ndarray:
    return logit(np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6))


def _multi_bin_to_q(multi: LogisticRegression, bin_m: LogisticRegression, X) -> np.ndarray:
    P = multi.predict_proba(X)
    full = np.zeros((X.shape[0], 5), dtype=np.float64)
    for j, c in enumerate(multi.classes_):
        full[:, int(c) - 1] = P[:, j]
    q = np.column_stack([
        bin_m.predict_proba(X)[:, 1],
        full[:, 2:].sum(axis=1),
        full[:, 3:].sum(axis=1),
        full[:, 4],
    ])
    return np.minimum.accumulate(np.clip(q, 1e-6, 1.0 - 1e-6), axis=1)


def _fit_predict_eq05_eq08(
    f_df: pd.DataFrame,
    targets: list[pd.DataFrame],
    s_idx: StaticMetaIndex,
    llm_all: np.ndarray,
    id_to_pos: dict[int, int],
    seed: int,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    ext = Q10FeatureExtractor(s_idx).fit(f_df)
    Xtr_q10 = ext.transform(f_df, loo=True).to_numpy(np.float32)
    sc = StandardScaler().fit(Xtr_q10)

    word = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, strip_accents="unicode").fit(f_df["title"])
    char = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True, strip_accents="unicode", max_features=30000
    ).fit(f_df["title"])
    cat = OneHotEncoder(handle_unknown="ignore").fit(f_df[["venue", "year"]].astype(str))
    auth = CountVectorizer(analyzer=_identity, binary=True, min_df=2).fit(f_df["authors"])

    def _base_sparse(df: pd.DataFrame, X_q10: np.ndarray) -> sparse.csr_matrix:
        return sparse.hstack([
            word.transform(df["title"]),
            char.transform(df["title"]),
            cat.transform(df[["venue", "year"]].astype(str)),
            auth.transform(df["authors"]),
            sparse.csr_matrix(0.25 * sc.transform(X_q10)),
        ]).tocsr()

    Xtr_base = _base_sparse(f_df, Xtr_q10)
    tr_pos = np.array([id_to_pos[int(i)] for i in f_df["id"]], dtype=np.int32)
    Xtr_08 = sparse.hstack([Xtr_base, sparse.csr_matrix(llm_all[tr_pos])]).tocsr()

    ytr = f_df["label"].to_numpy(int)
    yb = ytr > 1
    m05_multi = LogisticRegression(C=0.35, max_iter=3000, random_state=seed).fit(Xtr_base, ytr)
    m05_bin = LogisticRegression(C=0.35, max_iter=3000, random_state=seed).fit(Xtr_base, yb)
    m08_multi = LogisticRegression(C=0.35, max_iter=3000, random_state=seed).fit(Xtr_08, ytr)
    m08_bin = LogisticRegression(C=0.35, max_iter=3000, random_state=seed).fit(Xtr_08, yb)

    out_05, out_08 = [], []
    for tgt in targets:
        Xt_q10 = ext.transform(tgt, loo=False).to_numpy(np.float32)
        Xt_base = _base_sparse(tgt, Xt_q10)
        t_pos = np.array([id_to_pos[int(i)] for i in tgt["id"]], dtype=np.int32)
        Xt_08 = sparse.hstack([Xt_base, sparse.csr_matrix(llm_all[t_pos])]).tocsr()
        out_05.append(_multi_bin_to_q(m05_multi, m05_bin, Xt_base))
        out_08.append(_multi_bin_to_q(m08_multi, m08_bin, Xt_08))
    return out_05, out_08


def _fit_predict_A(f_df: pd.DataFrame, targets: list[pd.DataFrame], seed: int) -> list[np.ndarray]:
    m = EmbedLogReg(seed=seed).fit(f_df)
    out = []
    for tgt in targets:
        X_t = m._transform(tgt, fitting=False)
        out.append(_multi_bin_to_q(m.multi_, m.bin_, X_t))
    return out


def _fit_predict_q10_ord_res(
    id_meta: pd.DataFrame,
    f_df: pd.DataFrame,
    targets: list[pd.DataFrame],
) -> list[np.ndarray]:
    groups = f_df["title"].map(title_key).to_numpy()
    ytr = f_df["label"].to_numpy(int)
    skf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    X_oof = np.zeros((len(f_df), 14), dtype=np.float64)
    for ia_in, iv_in in skf.split(np.zeros(len(f_df)), ytr, groups):
        X_oof[iv_in] = _compact_q10_matrix(id_meta, f_df.iloc[ia_in], f_df.iloc[iv_in])

    mu = X_oof.mean(axis=0)
    sd = X_oof.std(axis=0) + 1e-9
    Xs = (X_oof - mu) / sd

    clfs = []
    mean_logits = []
    for thr in (2, 3, 4, 5):
        yb = (ytr >= thr).astype(int)
        clfs.append(LogisticRegression(C=0.05, max_iter=1000).fit(Xs, yb))
        mean_logits.append(float(_lz_arr(np.mean(yb))))

    out = []
    for tgt in targets:
        X_t = _compact_q10_matrix(id_meta, f_df, tgt)
        Xt_s = (X_t - mu) / sd
        dz = np.column_stack([
            _lz_arr(clfs[j].predict_proba(Xt_s)[:, 1]) - mean_logits[j]
            for j in range(4)
        ])
        out.append(dz)
    return out


def main() -> int:
    t0 = time.time()
    tr, te = load_all(check=True)
    te_ids = te["id"].to_numpy(np.int64)

    # Verify folds_15.csv and exp008_texts.csv alignment 100%
    df_txt = pd.read_csv(INTERIM / "exp008_texts.csv")
    df_folds = pd.read_csv(INTERIM / "folds_15.csv")
    te_txt = df_txt[df_txt["split"] == "test"].sort_values("orig_pos").reset_index(drop=True)
    assert len(df_txt) == 3090 and len(df_folds) == 7482
    assert np.array_equal(te_ids, te_txt["id"].to_numpy(np.int64)), "Test ID order mismatch vs exp008_texts.csv!"
    for s in SEEDS:
        for k, (_, iv) in enumerate(folds(tr, s)):
            s1 = set(tr.iloc[iv]["id"].to_numpy(int))
            s2 = set(df_folds.loc[(df_folds["seed"] == s) & (df_folds["fold"] == k), "id"].to_numpy(int))
            assert s1 == s2, f"Fold mismatch at seed={s}, fold={k}"

    all_meta = pd.concat(
        [tr[["id", "venue", "year", "title", "authors", "doi"]], te[["id", "venue", "year", "title", "authors", "doi"]]],
        ignore_index=True,
    )
    all_ids = all_meta["id"].to_numpy(np.int64)
    id_to_pos = {int(pid): i for i, pid in enumerate(all_ids)}

    # Load clean OpenAlex LLM embeddings (0% S2-TLDR)
    E_q4b = load_aligned_emb(INTERIM / "emb_exp008_qwen3_4b.npz", all_ids)
    E_bge = load_aligned_emb(INTERIM / "emb_exp008_bge_m3.npz", all_ids)
    llm_all = np.hstack([0.8 * E_q4b, 0.6 * E_bge]).astype(np.float32)

    s_idx = StaticMetaIndex.build(all_meta)
    oa_idx = OpenAlexIndex.build(all_meta)
    id_meta = _compact_q10_meta(all_meta)
    knn_static_cols = ["oa_matched", "oa_has_refs", "oa_has_abs"] + [f"oa_venue_{v}" for v in VENUES]
    knn_static_mat = oa_idx.static_df[knn_static_cols].to_numpy(np.float32)

    # Load EXP-011 Stage-1 OOFs
    j3_oofs = {
        p: pd.read_csv(OUT / f"{p}_oof.csv").set_index(["seed", "fold", "id"]).sort_index()
        for p in J3_PRESETS
    }

    PSEUDO_DIR.mkdir(parents=True, exist_ok=True)
    oof_rows = []
    old_teacher_rows = []
    fold_pb_means = {}
    fold_corrs_init = []

    print("=== BUILDING STRICTLY FOLD-ISOLATED CROSS-FAMILY TEACHER PSEUDO-LABELS ===", flush=True)
    for seed in SEEDS:
        for k, (ia, iv) in enumerate(folds(tr, seed)):
            tf = time.time()
            f_df = tr.iloc[ia].reset_index(drop=True)
            v_raw = tr.iloc[iv]
            v_df = v_raw[scored_mask(v_raw)].sort_values("id").reset_index(drop=True)
            ytr = f_df["label"].to_numpy(int)

            # 1. j3 (EXP-011 Stage-1 clean transformers)
            v_ids = v_df["id"].to_numpy(int)
            j3_va_idx = pd.MultiIndex.from_arrays(
                [np.full(len(v_ids), seed), np.full(len(v_ids), k), v_ids],
                names=["seed", "fold", "id"],
            )
            j3_va_list = [j3_oofs[p].loc[j3_va_idx, Q_COLS].to_numpy(np.float64) for p in J3_PRESETS]
            j3_te_list = [np.load(EXP011_FOLDS / f"{p}_foldtest_s{seed}_f{k}.npy").astype(np.float64) for p in J3_PRESETS]
            for arr in j3_va_list + j3_te_list:
                assert np.isfinite(arr).all()
            z_j3_va = np.mean([_lz_arr(a) for a in j3_va_list], axis=0)
            z_j3_te = np.mean([_lz_arr(a) for a in j3_te_list], axis=0)
            old_pb_va = np.mean([a[:, 0] for a in j3_va_list], axis=0)
            old_eg_va = np.mean([a.mean(axis=1) for a in j3_va_list], axis=0)

            # 2 & 3. eq05 + eq08
            (q05_va, q05_te), (q08_va, q08_te) = _fit_predict_eq05_eq08(f_df, [v_df, te], s_idx, llm_all, id_to_pos, seed)

            # 4. A (EmbedLogReg)
            qA_va, qA_te = _fit_predict_A(f_df, [v_df, te], seed)

            # 5. oa_knn (single build_fold_graph_matrices call for [v_df, te])
            comb_tgt = pd.concat([v_df, te], ignore_index=True)
            prop_tr, prop_comb, _, _ = build_fold_graph_matrices(oa_idx, f_df, comb_tgt, inner_seed=42 + seed)
            Xtr_knn = np.hstack([prop_tr, knn_static_mat[oa_idx.idx_of(f_df["id"])]])
            Xcb_knn = np.hstack([prop_comb, knn_static_mat[oa_idx.idx_of(comb_tgt["id"])]])
            qknn_cb = fit_predict_ordinal_logreg(Xtr_knn, ytr, Xcb_knn, C=0.2, standardize=True, seed=seed)
            qknn_va, qknn_te = qknn_cb[: len(v_df)], qknn_cb[len(v_df) :]

            # 6. q10_ord_res (4-head ordinal compact Q-10 residual)
            dz_q10_va, dz_q10_te = _fit_predict_q10_ord_res(id_meta, f_df, [v_df, te])

            z_va = (
                0.45 * z_j3_va
                + 0.20 * _lz_arr(q05_va)
                + 0.15 * _lz_arr(q08_va)
                + 0.15 * _lz_arr(qA_va)
                + 0.05 * _lz_arr(qknn_va)
                + 0.25 * dz_q10_va
            )
            z_te = (
                0.45 * z_j3_te
                + 0.20 * _lz_arr(q05_te)
                + 0.15 * _lz_arr(q08_te)
                + 0.15 * _lz_arr(qA_te)
                + 0.05 * _lz_arr(qknn_te)
                + 0.25 * dz_q10_te
            )

            q_va = np.clip(np.minimum.accumulate(_prob(z_va), axis=1), 1e-5, 1.0 - 1e-5)
            q_te = np.clip(np.minimum.accumulate(_prob(z_te), axis=1), 1e-5, 1.0 - 1e-5).astype(np.float32)

            tag = f"s{seed}_f{k}"
            assert q_te.shape == (596, 4) and np.isfinite(q_te).all()
            assert (q_te[:, :-1] >= q_te[:, 1:] - 1e-7).all(), f"Non-monotone q_te at {tag}"
            np.save(PSEUDO_DIR / f"pseudo_{tag}.npy", q_te)
            fold_pb_means[tag] = round(float(q_te[:, 0].mean()), 4)

            fold_auc = float(roc_auc_score((v_df["label"].to_numpy(int) > 1).astype(int), q_va[:, 0]))
            oof_rows.append(pd.DataFrame({
                "seed": seed,
                "fold": k,
                "id": v_ids,
                "label": v_df["label"].to_numpy(int),
                "venue": v_df["venue"].to_numpy(),
                "pb": q_va[:, 0],
                "eg": q_va.mean(axis=1),
            }))
            old_teacher_rows.append(pd.DataFrame({
                "seed": seed,
                "fold": k,
                "id": v_ids,
                "label": v_df["label"].to_numpy(int),
                "pb": old_pb_va,
                "eg": old_eg_va,
            }))
            print(f"  [FOLD {tag}] AUC={fold_auc:.4f} test_mean_pb={q_te[:, 0].mean():.4f} ({time.time() - tf:.1f}s)", flush=True)

    # Full train -> pseudo_full.npy
    tf = time.time()
    tr_full = tr.reset_index(drop=True)
    y_full = tr_full["label"].to_numpy(int)
    j3_full_list = [
        np.mean([np.load(EXP011_FOLDS / f"{p}_test_s{ts}.npy").astype(np.float64) for ts in SEEDS], axis=0)
        for p in J3_PRESETS
    ]
    z_j3_full = np.mean([_lz_arr(a) for a in j3_full_list], axis=0)
    [q05_full], [q08_full] = _fit_predict_eq05_eq08(tr_full, [te], s_idx, llm_all, id_to_pos, seed=0)
    [qA_full] = _fit_predict_A(tr_full, [te], seed=0)
    prop_tr_f, prop_te_f, _, _ = build_fold_graph_matrices(oa_idx, tr_full, te, inner_seed=42)
    Xtr_knn_f = np.hstack([prop_tr_f, knn_static_mat[oa_idx.idx_of(tr_full["id"])]])
    Xte_knn_f = np.hstack([prop_te_f, knn_static_mat[oa_idx.idx_of(te["id"])]])
    qknn_full = fit_predict_ordinal_logreg(Xtr_knn_f, y_full, Xte_knn_f, C=0.2, standardize=True, seed=0)
    [dz_q10_full] = _fit_predict_q10_ord_res(id_meta, tr_full, [te])

    z_full = (
        0.45 * z_j3_full
        + 0.20 * _lz_arr(q05_full)
        + 0.15 * _lz_arr(q08_full)
        + 0.15 * _lz_arr(qA_full)
        + 0.05 * _lz_arr(qknn_full)
        + 0.25 * dz_q10_full
    )
    q_full = np.clip(np.minimum.accumulate(_prob(z_full), axis=1), 1e-5, 1.0 - 1e-5).astype(np.float32)
    assert q_full.shape == (596, 4) and np.isfinite(q_full).all()
    assert (q_full[:, :-1] >= q_full[:, 1:] - 1e-7).all(), "Non-monotone q_full"
    np.save(PSEUDO_DIR / "pseudo_full.npy", q_full)
    print(f"  [FULL] test_mean_pb={q_full[:, 0].mean():.4f} ({time.time() - tf:.1f}s)", flush=True)

    # Verification checks
    oof_df = pd.concat(oof_rows, ignore_index=True)
    old_df = pd.concat(old_teacher_rows, ignore_index=True)
    assert len(oof_df) == 6114
    ya = oof_df["label"].to_numpy(int)
    yb = (ya > 1).astype(int)
    sa = oof_df["seed"].to_numpy(int)
    fa = oof_df["fold"].to_numpy(int)
    ia = oof_df["id"].to_numpy(int)

    teacher_auc = float(roc_auc_score(yb, oof_df["pb"].to_numpy(float)))
    teacher_t55, _ = fast_t55_eval(oof_df["pb"].to_numpy(float), oof_df["eg"].to_numpy(float), sa, fa, ia, ya)
    old_auc = float(roc_auc_score((old_df["label"].to_numpy(int) > 1).astype(int), old_df["pb"].to_numpy(float)))
    old_t55, _ = fast_t55_eval(
        old_df["pb"].to_numpy(float),
        old_df["eg"].to_numpy(float),
        old_df["seed"].to_numpy(int),
        old_df["fold"].to_numpy(int),
        old_df["id"].to_numpy(int),
        old_df["label"].to_numpy(int),
    )
    print(f"\n=== 15-FOLD OOF TEACHER VERIFICATION ===")
    print(f"  OLD EXP-011 Teacher: AUC={old_auc:.5f} | FixedT55={old_t55:.5f}")
    print(f"  NEW EXP-015 Teacher: AUC={teacher_auc:.5f} | FixedT55={teacher_t55:.5f}")
    assert teacher_auc >= 0.8195, f"Teacher AUC {teacher_auc:.5f} < 0.8195!"
    assert teacher_t55 >= 0.6305, f"Teacher FixedT55 {teacher_t55:.5f} < 0.6305!"

    min_corr = 1.0
    for s in SEEDS:
        for k in range(5):
            arr = np.load(PSEUDO_DIR / f"pseudo_s{s}_f{k}.npy")
            assert arr.shape == (596, 4) and np.isfinite(arr).all()
            assert (arr[:, :-1] >= arr[:, 1:] - 1e-7).all()
            mpb = float(arr[:, 0].mean())
            assert 0.58 <= mpb <= 0.66, f"Unexpected mean_pb={mpb:.4f} in pseudo_s{s}_f{k}"
            c = float(np.corrcoef(arr[:, 0], q_full[:, 0])[0, 1])
            min_corr = min(min_corr, c)
            fold_corrs_init.append(c)
    full_mpb = float(q_full[:, 0].mean())
    assert 0.58 <= full_mpb <= 0.66, f"Unexpected full mean_pb={full_mpb:.4f}"
    assert min_corr >= 0.96, f"Min fold-vs-full corr {min_corr:.4f} < 0.96!"

    meta = {
        "formula": "0.45*j3 + 0.20*eq05 + 0.15*eq08 + 0.15*A + 0.05*oa_knn + 0.25*dz_q10 (monotone clipped)",
        "old_exp011_teacher": {"oof_auc": round(old_auc, 5), "fixed_t55": round(old_t55, 5)},
        "new_exp015_teacher": {"oof_auc": round(teacher_auc, 5), "fixed_t55": round(teacher_t55, 5)},
        "full_mean_pb": round(full_mpb, 4),
        "full_mean_q": [round(float(x), 4) for x in q_full.mean(axis=0)],
        "min_fold_vs_full_corr": round(min_corr, 5),
        "fold_mean_pb": fold_pb_means,
    }
    (PSEUDO_DIR / "pseudo_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"ALL 16 PSEUDO FILES VERIFIED (min_corr={min_corr:.5f}, full_mean_pb={full_mpb:.4f}) in {time.time() - t0:.1f}s -> {PSEUDO_DIR}")
    return 0


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        raise SystemExit(main())
