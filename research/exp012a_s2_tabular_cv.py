"""Zero-leakage CPU 15-fold evaluation of Semantic Scholar `abstract + TLDR + meta` features (EXP-012a).

    .venv-gpu\\Scripts\\python.exe -m research.exp012a_s2_tabular_cv

Upgrades `exp008_embed_q10_v2` inside every outer fold `ia` with:
  - TF-IDF(1,2) on S2 `tldr` + `best_abs` (`oa_abs` union `s2_abs`)
  - S2 `fieldsOfStudy` + `publicationTypes` + standardized S2 coverage & citation counts
Benchmarks standalone & strictly non-negative ensembles against EXP-007_v2 (`0.63768`) and CleanHyb_v3_EqV2 (`0.63794`).
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from research.ens_compare import exp004
from research.exp005_ensemble import _prob
from research.exp008_llm_emb_cv import INTERIM, _eval_split_auc, load_aligned_emb, save_oof_and_test, subsample_298_win_rate
from research.finetune_cv import OUT, logit
from scripts.blend_exp006_local import discover_ctx_models
from scripts.blend_exp007_local import (
    discover_kaggle_abs_models,
    eval_policies_15f,
    load_local_exp007_models,
    strict_nested_q10_residual,
    to_priority_notie,
)
from src.data import load_all
from src.features_q10 import Q10FeatureExtractor, StaticMetaIndex
from src.metric import score_arrays
from src.models import GAIN, _identity
from src.validation import SEEDS, folds, scored_mask

# Exact Test.csv venue proportions (cav=221, lics=187, kr=151, lpnmr=37; iclp=0)
TEST_VENUE_WEIGHTS = {"cav": 221 / 596, "lics": 187 / 596, "kr": 151 / 596, "lpnmr": 37 / 596}


def _make_s2_num(df_s2: pd.DataFrame) -> np.ndarray:
    cites = df_s2["s2_cites"].to_numpy(np.float32)
    miss = (cites < 0).astype(np.float32)
    log_cites = np.log1p(np.maximum(cites, 0.0)).astype(np.float32)
    return np.column_stack(
        [
            df_s2["has_abs_oa"].to_numpy(np.float32),
            df_s2["has_abs_s2"].to_numpy(np.float32),
            df_s2["has_tldr"].to_numpy(np.float32),
            df_s2["has_any_text"].to_numpy(np.float32),
            log_cites,
            miss,
        ]
    )


def fit_predict_embed_q10_s2(
    f_df: pd.DataFrame,
    v_df: pd.DataFrame,
    Xtr_q10: np.ndarray,
    Xva_q10: np.ndarray,
    llm_tr: np.ndarray,
    llm_va: np.ndarray,
    s2_tr: pd.DataFrame,
    s2_va: pd.DataFrame,
    seed: int,
    C: float = 0.35,
    sample_weight: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Zero-leakage LogisticRegression combining Title/Authors/Q10/LLM + S2 TF-IDF(TLDR, Abstract) + S2 Meta."""
    word = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, strip_accents="unicode").fit(f_df["title"])
    char = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True, strip_accents="unicode", max_features=30000
    ).fit(f_df["title"])
    cat = OneHotEncoder(handle_unknown="ignore").fit(f_df[["venue", "year"]].astype(str))
    auth = CountVectorizer(analyzer=_identity, binary=True, min_df=2).fit(f_df["authors"])

    tldr_tr = s2_tr["s2_tldr"].fillna("").astype(str)
    tldr_va = s2_va["s2_tldr"].fillna("").astype(str)
    abs_tr = s2_tr["best_abs"].fillna("").astype(str)
    abs_va = s2_va["best_abs"].fillna("").astype(str)
    tag_tr = (s2_tr["s2_fields"].fillna("") + " " + s2_tr["s2_pubtypes"].fillna("")).str.strip()
    tag_va = (s2_va["s2_fields"].fillna("") + " " + s2_va["s2_pubtypes"].fillna("")).str.strip()

    v_tldr = TfidfVectorizer(
        ngram_range=(1, 2), min_df=2, max_df=0.85, sublinear_tf=True, strip_accents="unicode", max_features=20000
    ).fit(tldr_tr)
    v_abs = TfidfVectorizer(
        ngram_range=(1, 2), min_df=3, max_df=0.85, sublinear_tf=True, strip_accents="unicode", max_features=35000
    ).fit(abs_tr)
    v_tag = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True).fit(tag_tr)

    sc_q10 = StandardScaler().fit(Xtr_q10)
    num_tr, num_va = _make_s2_num(s2_tr), _make_s2_num(s2_va)
    sc_s2 = StandardScaler().fit(num_tr)

    Xtr_s = sparse.hstack(
        [
            word.transform(f_df["title"]),
            char.transform(f_df["title"]),
            cat.transform(f_df[["venue", "year"]].astype(str)),
            auth.transform(f_df["authors"]),
            sparse.csr_matrix(0.25 * sc_q10.transform(Xtr_q10)),
            sparse.csr_matrix(llm_tr),
            0.55 * v_tldr.transform(tldr_tr),
            0.45 * v_abs.transform(abs_tr),
            0.30 * v_tag.transform(tag_tr),
            sparse.csr_matrix(0.25 * sc_s2.transform(num_tr)),
        ]
    ).tocsr()

    Xva_s = sparse.hstack(
        [
            word.transform(v_df["title"]),
            char.transform(v_df["title"]),
            cat.transform(v_df[["venue", "year"]].astype(str)),
            auth.transform(v_df["authors"]),
            sparse.csr_matrix(0.25 * sc_q10.transform(Xva_q10)),
            sparse.csr_matrix(llm_va),
            0.55 * v_tldr.transform(tldr_va),
            0.45 * v_abs.transform(abs_va),
            0.30 * v_tag.transform(tag_va),
            sparse.csr_matrix(0.25 * sc_s2.transform(num_va)),
        ]
    ).tocsr()

    ytr = f_df["label"].to_numpy(int)
    multi = LogisticRegression(C=C, max_iter=3000, random_state=seed).fit(Xtr_s, ytr, sample_weight=sample_weight)
    bin_m = LogisticRegression(C=C, max_iter=3000, random_state=seed).fit(Xtr_s, ytr > 1, sample_weight=sample_weight)
    P = multi.predict_proba(Xva_s)
    full = np.zeros((len(v_df), 5), dtype=np.float64)
    for j, c in enumerate(multi.classes_):
        full[:, c - 1] = P[:, j]
    return full @ GAIN, bin_m.predict_proba(Xva_s)[:, 1]


def fit_predict_s2_text_only(
    f_df: pd.DataFrame,
    v_df: pd.DataFrame,
    s2_tr: pd.DataFrame,
    s2_va: pd.DataFrame,
    seed: int,
    C: float = 0.6,
) -> tuple[np.ndarray, np.ndarray]:
    """Pure S2 TLDR + best_abs + venue/year + metadata linear model (maximally orthogonal to Q10)."""
    tldr_tr = s2_tr["s2_tldr"].fillna("").astype(str)
    tldr_va = s2_va["s2_tldr"].fillna("").astype(str)
    abs_tr = s2_tr["best_abs"].fillna("").astype(str)
    abs_va = s2_va["best_abs"].fillna("").astype(str)
    title_tr = f_df["title"].fillna("").astype(str)
    title_va = v_df["title"].fillna("").astype(str)
    tag_tr = (s2_tr["s2_fields"].fillna("") + " " + s2_tr["s2_pubtypes"].fillna("")).str.strip()
    tag_va = (s2_va["s2_fields"].fillna("") + " " + s2_va["s2_pubtypes"].fillna("")).str.strip()

    cat = OneHotEncoder(handle_unknown="ignore").fit(f_df[["venue"]].astype(str))
    v_tit = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, strip_accents="unicode").fit(title_tr)
    v_tldr = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.85, sublinear_tf=True, max_features=20000).fit(tldr_tr)
    v_abs = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_df=0.85, sublinear_tf=True, max_features=35000).fit(abs_tr)
    v_tag = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True).fit(tag_tr)

    num_tr, num_va = _make_s2_num(s2_tr), _make_s2_num(s2_va)
    sc = StandardScaler().fit(num_tr)

    Xtr_s = sparse.hstack(
        [
            0.6 * v_tit.transform(title_tr),
            0.9 * v_tldr.transform(tldr_tr),
            0.8 * v_abs.transform(abs_tr),
            0.4 * v_tag.transform(tag_tr),
            0.35 * cat.transform(f_df[["venue"]].astype(str)),
            sparse.csr_matrix(0.25 * sc.transform(num_tr)),
        ]
    ).tocsr()
    Xva_s = sparse.hstack(
        [
            0.6 * v_tit.transform(title_va),
            0.9 * v_tldr.transform(tldr_va),
            0.8 * v_abs.transform(abs_va),
            0.4 * v_tag.transform(tag_va),
            0.35 * cat.transform(v_df[["venue"]].astype(str)),
            sparse.csr_matrix(0.25 * sc.transform(num_va)),
        ]
    ).tocsr()

    ytr = f_df["label"].to_numpy(int)
    multi = LogisticRegression(C=C, max_iter=2000, random_state=seed).fit(Xtr_s, ytr)
    bin_m = LogisticRegression(C=C, max_iter=2000, random_state=seed).fit(Xtr_s, ytr > 1)
    P = multi.predict_proba(Xva_s)
    full = np.zeros((len(v_df), 5), dtype=np.float64)
    for j, c in enumerate(multi.classes_):
        full[:, c - 1] = P[:, j]
    return full @ GAIN, bin_m.predict_proba(Xva_s)[:, 1]


def _venue_reweighted_t55(df_oof: pd.DataFrame) -> float:
    """Estimate Test-distribution FixedT55 via 15-fold stratified-by-venue bootstrap matching Test counts."""
    idx_df = df_oof.index.to_frame(index=False)
    seeds_a = idx_df["seed"].to_numpy(int)
    folds_a = idx_df["fold"].to_numpy(int)
    ids_a = idx_df["id"].to_numpy(int)
    y_a = df_oof["label"].to_numpy(int)
    v_a = df_oof["venue"].astype(str).to_numpy()
    pb_a, eg_a = df_oof["pb"].to_numpy(float), df_oof["eg"].to_numpy(float)

    rng = np.random.default_rng(123)
    target_counts = {"cav": 110, "lics": 94, "kr": 76, "lpnmr": 18}  # sums to 298 in exact Test proportions
    sc_list = []
    for s in SEEDS:
        ms = seeds_a == s
        for f in range(5):
            mv = ms & (folds_a == f)
            v_f = v_a[mv]
            ids_f, y_f = ids_a[mv], y_a[mv]
            pr_f = to_priority_notie(eg_a[mv], pb_a[mv] >= 0.55)
            v_pos = {v: np.where(v_f == v)[0] for v in target_counts}
            for _ in range(20):
                picks = np.concatenate(
                    [rng.choice(v_pos[v], size=min(cnt, len(v_pos[v])), replace=len(v_pos[v]) < cnt) for v, cnt in target_counts.items()]
                )
                sc_list.append(score_arrays(ids_f[picks], pr_f[picks], y_f[picks])[0])
    return float(np.mean(sc_list))


def main(eval_only: bool = False) -> int:
    t0 = time.time()
    tr, te = load_all(check=True)
    all_meta = pd.concat(
        [tr[["id", "venue", "year", "title", "authors", "doi"]], te[["id", "venue", "year", "title", "authors", "doi"]]],
        ignore_index=True,
    )
    all_ids = all_meta["id"].to_numpy(np.int64)
    id_to_pos = {int(pid): i for i, pid in enumerate(all_ids)}

    s2_df = pd.read_csv(INTERIM / "exp012_texts_s2.csv").set_index("id")
    txt08_df = pd.read_csv(INTERIM / "exp008_texts.csv")
    ha_lookup = dict(zip(txt08_df["id"].to_numpy(int), txt08_df["has_abs"].to_numpy(int)))

    if eval_only and (OUT / "exp012a_embed_q10_s2_oof.pkl").exists() and (OUT / "exp012a_s2_text_lin_oof.pkl").exists():
        df_s2 = pd.read_pickle(OUT / "exp012a_embed_q10_s2_oof.pkl")
        df_txt = pd.read_pickle(OUT / "exp012a_s2_text_lin_oof.pkl")
        print("Loaded cached exp012a OOF pickles.", flush=True)
    else:
        E_q4b = load_aligned_emb(INTERIM / "emb_exp008_qwen3_4b.npz", all_ids)
        E_bge = load_aligned_emb(INTERIM / "emb_exp008_bge_m3.npz", all_ids)
        llm_dense_all = np.hstack([0.8 * E_q4b, 0.6 * E_bge]).astype(np.float32)

        s_idx = StaticMetaIndex.build(all_meta)
        buckets_s2, buckets_txt = [], []

        for seed in SEEDS:
            for k, (ia, iv) in enumerate(folds(tr, seed)):
                tf = time.time()
                f_df = tr.iloc[ia]
                v_df = tr.iloc[iv]
                v_df = v_df[scored_mask(v_df)]

                ext = Q10FeatureExtractor(s_idx).fit(f_df)
                Xtr_q10 = ext.transform(f_df, loo=True).to_numpy(np.float32)
                Xva_q10 = ext.transform(v_df, loo=False).to_numpy(np.float32)
                tr_pos = np.array([id_to_pos[int(i)] for i in f_df["id"]], dtype=np.int32)
                va_pos = np.array([id_to_pos[int(i)] for i in v_df["id"]], dtype=np.int32)

                s2_tr = s2_df.loc[f_df["id"].to_numpy(int)]
                s2_va = s2_df.loc[v_df["id"].to_numpy(int)]

                eg_s2, pb_s2 = fit_predict_embed_q10_s2(
                    f_df, v_df, Xtr_q10, Xva_q10, llm_dense_all[tr_pos], llm_dense_all[va_pos], s2_tr, s2_va, seed=seed, C=0.35
                )
                eg_txt, pb_txt = fit_predict_s2_text_only(f_df, v_df, s2_tr, s2_va, seed=seed, C=0.6)

                base = {"seed": seed, "fold": k, "id": v_df["id"].to_numpy(int), "label": v_df["label"].to_numpy(int), "venue": v_df["venue"].to_numpy()}
                buckets_s2.append(pd.DataFrame({**base, "pb": pb_s2, "eg": eg_s2}))
                buckets_txt.append(pd.DataFrame({**base, "pb": pb_txt, "eg": eg_txt}))
                print(f"  fold seed={seed} f={k} done ({time.time() - tf:.1f}s)", flush=True)

        ext_full = Q10FeatureExtractor(s_idx).fit(tr)
        Xfull_tr = ext_full.transform(tr, loo=True).to_numpy(np.float32)
        Xfull_te = ext_full.transform(te, loo=False).to_numpy(np.float32)
        tr_fp = np.array([id_to_pos[int(i)] for i in tr["id"]], dtype=np.int32)
        te_fp = np.array([id_to_pos[int(i)] for i in te["id"]], dtype=np.int32)
        s2_full_tr = s2_df.loc[tr["id"].to_numpy(int)]
        s2_full_te = s2_df.loc[te["id"].to_numpy(int)]

        eg_s2_te, pb_s2_te = fit_predict_embed_q10_s2(tr, te, Xfull_tr, Xfull_te, llm_dense_all[tr_fp], llm_dense_all[te_fp], s2_full_tr, s2_full_te, seed=0, C=0.35)
        eg_txt_te, pb_txt_te = fit_predict_s2_text_only(tr, te, s2_full_tr, s2_full_te, seed=0, C=0.6)

        df_s2 = save_oof_and_test("exp012a_embed_q10_s2", buckets_s2, te, pb_s2_te, eg_s2_te, None)
        df_txt = save_oof_and_test("exp012a_s2_text_lin", buckets_txt, te, pb_txt_te, eg_txt_te, None)

    _, E4 = exp004()
    idx = E4.index
    ctx_models = discover_ctx_models(idx, E4, require_test=False, min_oof_auc=0.78)
    kaggle_abs = discover_kaggle_abs_models(idx, require_test=False, min_auc=0.75)
    local_007 = load_local_exp007_models(idx, require_test=False)
    eq10 = pd.read_pickle(OUT / "exp005_embed_q10_oof.pkl").loc[idx]
    eq_v2 = pd.read_pickle(OUT / "exp008_embed_q10_v2_oof.pkl").loc[idx]
    df_s2 = df_s2.loc[idx]
    df_txt = df_txt.loc[idx]

    print("\n=== STANDALONE 15-FOLD S2 MODELS VS BASELINES ===")
    for name, mdf in [
        ("E4", E4),
        ("exp005_embed_q10", eq10),
        ("exp008_embed_q10_v2", eq_v2),
        ("exp012a_embed_q10_s2", df_s2),
        ("exp012a_s2_text_lin", df_txt),
    ]:
        aucs = _eval_split_auc(mdf, ha_lookup)
        pol = eval_policies_15f(mdf)
        t55_re = _venue_reweighted_t55(mdf)
        print(
            f"  {name:22s} | AUC={aucs['all']:.4f} (abs1={aucs['has_abs_1']:.4f}, abs0={aucs['has_abs_0']:.4f}) | "
            f"kr={aucs['kr']:.4f} lpnmr={aucs['lpnmr']:.4f} | T55={pol['FixedT55']['honest']:.5f} | TestW_T55={t55_re:.5f}"
        )

    def _lz(m: pd.DataFrame) -> np.ndarray:
        return logit(np.clip(m.loc[idx, "pb"].to_numpy(float), 1e-6, 1.0 - 1e-6))

    def _eg(m: pd.DataFrame) -> np.ndarray:
        return m.loc[idx, "eg"].to_numpy(float)

    z_e4, g_e4 = _lz(E4), _eg(E4)
    z_ctx = np.mean([_lz(df) for df, _ in ctx_models.values()], axis=0)
    g_ctx = np.mean([_eg(df) for df, _ in ctx_models.values()], axis=0)
    z_sp, g_sp = _lz(kaggle_abs["exp007_abs_specter2"][0]), _eg(kaggle_abs["exp007_abs_specter2"][0])
    z_knn, g_knn = _lz(local_007["exp007_oa_ref_knn"][0]), _eg(local_007["exp007_oa_ref_knn"][0])
    z_eq10, g_eq10 = _lz(eq10), _eg(eq10)
    z_eq2, g_eq2 = _lz(eq_v2), _eg(eq_v2)
    z_s2, g_s2 = _lz(df_s2), _eg(df_s2)
    z_tx, g_tx = _lz(df_txt), _eg(df_txt)

    def _make_df(pb_v, eg_v):
        d = E4.copy()
        d["pb"] = np.asarray(pb_v, dtype=np.float64)
        d["eg"] = np.asarray(eg_v, dtype=np.float64)
        return d

    idx_df = idx.to_frame(index=False)
    y = E4["label"].to_numpy(int)
    z_q10_cl, g_q10_cl = strict_nested_q10_residual(tr, all_meta, idx_df, y)

    z_007 = 0.30 * z_e4 + 0.32 * z_ctx + 0.18 * z_sp + 0.15 * z_eq10 + 0.05 * z_knn + 0.20 * z_q10_cl
    g_007 = 0.30 * g_e4 + 0.32 * g_ctx + 0.18 * g_sp + 0.15 * g_eq10 + 0.05 * g_knn + 0.23 * g_q10_cl
    z_v3 = 0.30 * z_e4 + 0.32 * z_ctx + 0.18 * z_sp + 0.15 * z_eq2 + 0.05 * z_knn + 0.20 * z_q10_cl
    g_v3 = 0.30 * g_e4 + 0.32 * g_ctx + 0.18 * g_sp + 0.15 * g_eq2 + 0.05 * g_knn + 0.23 * g_q10_cl
    z_v4 = 0.30 * z_e4 + 0.32 * z_ctx + 0.18 * z_sp + 0.15 * z_s2 + 0.05 * z_knn + 0.20 * z_q10_cl
    g_v4 = 0.30 * g_e4 + 0.32 * g_ctx + 0.18 * g_sp + 0.15 * g_s2 + 0.05 * g_knn + 0.23 * g_q10_cl
    z_mix = 0.30 * z_e4 + 0.32 * z_ctx + 0.18 * z_sp + 0.075 * z_eq2 + 0.075 * z_s2 + 0.05 * z_knn + 0.20 * z_q10_cl
    g_mix = 0.30 * g_e4 + 0.32 * g_ctx + 0.18 * g_sp + 0.075 * g_eq2 + 0.075 * g_s2 + 0.05 * g_knn + 0.23 * g_q10_cl

    df_007 = _make_df(_prob(z_007), g_007)
    df_v3 = _make_df(_prob(z_v3), g_v3)

    cands = [
        ("EXP007_v2 (baseline)", df_007),
        ("CleanHyb_v3_EqV2", df_v3),
        ("CleanHyb_v4_EqS2 (replace EqV2)", _make_df(_prob(z_v4), g_v4)),
        ("CleanHyb_v4_Mix (EqV2+EqS2)", _make_df(_prob(z_mix), g_mix)),
        ("CleanHyb_v4 + 0.05 s2_text_lin", _make_df(_prob(0.95 * z_v4 + 0.05 * z_tx), 0.95 * g_v4 + 0.05 * g_tx)),
        ("CleanHyb_v4 + 0.10 s2_text_lin", _make_df(_prob(0.90 * z_v4 + 0.10 * z_tx), 0.90 * g_v4 + 0.10 * g_tx)),
    ]

    print("\n=== ENSEMBLE COMPARISON VS EXP007_v2 (0.63768) & CleanHyb_v3_EqV2 (0.63794) ===")
    summary = {}
    yb = (E4["label"].to_numpy(int) > 1).astype(int)
    for cname, cdf in cands:
        pol = eval_policies_15f(cdf)
        t55 = pol["FixedT55"]["honest"]
        p0 = pol["P0_baseline"]["honest"]
        t55_re = _venue_reweighted_t55(cdf)
        auc = float(roc_auc_score(yb, cdf["pb"].to_numpy(float)))
        wr, dmean = subsample_298_win_rate(cdf, df_007, policy="FixedT55", n_draws=210)
        summary[cname] = {"auc": round(auc, 5), "t55": round(t55, 5), "p0": round(p0, 5), "test_reweight_t55": round(t55_re, 5), "win_rate_298_vs_007": round(wr, 4)}
        print(
            f"  {cname:32s} | AUC={auc:.4f} | T55={t55:.5f} ({t55 - summary['EXP007_v2 (baseline)']['t55']:+.5f}) | "
            f"P0={p0:.5f} | TestW_T55={t55_re:.5f} | wr298={wr:.1%}"
        )

    out_json = OUT / "exp012a_s2_tabular_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nDone in {time.time() - t0:.1f}s -> {out_json}", flush=True)
    return 0


if __name__ == "__main__":
    import sys

    with threadpool_limits(limits=1):
        raise SystemExit(main(eval_only=("--eval-only" in sys.argv)))
