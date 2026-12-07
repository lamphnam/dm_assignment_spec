"""Zero-Leakage Local CPU Upgrade (`exp013_embed_q10_s2_v2_iw`) & Full EXP-013 Ensemble Audit.

    .venv-gpu\\Scripts\\python.exe -m research.exp013_audit_local
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from research.ens_compare import exp004
from research.exp005_ensemble import _prob
from research.exp008_llm_emb_cv import INTERIM, _eval_split_auc, load_aligned_emb, save_oof_and_test, subsample_298_win_rate
from research.exp010_audit_local import eval_top_policies, fast_t55_eval
from research.exp012_audit_local import _eval_subset_t55
from research.exp012a_s2_tabular_cv import _venue_reweighted_t55, fit_predict_embed_q10_s2
from research.exp012b_iw_calib_ablation import _importance_weights
from research.finetune_cv import OUT, logit
from scripts.blend_exp006_local import discover_ctx_models, fit_full_embed_q10
from scripts.blend_exp007_local import discover_kaggle_abs_models, load_local_exp007_models, strict_nested_q10_residual, to_priority_notie
from scripts.build_exp011_submission import _align_test_dict, _eval_smooth_t
from src.data import load_all
from src.features_q10 import Q10FeatureExtractor, StaticMetaIndex
from src.metric import score_arrays
from src.validation import SEEDS, folds, scored_mask


def _eval_subset_smooth_t(pb: np.ndarray, eg: np.ndarray, sa: np.ndarray, fa: np.ndarray, ia: np.ndarray, ya: np.ndarray, seeds_keep: list[int]) -> float:
    fold_means = []
    for s in seeds_keep:
        ms = sa == s
        for f in range(5):
            mv = ms & (fa == f)
            if mv.any():
                fold_means.append(float(np.mean([
                    score_arrays(ia[mv], to_priority_notie(eg[mv], pb[mv] >= t), ya[mv])[0]
                    for t in (0.52, 0.53, 0.54, 0.55, 0.56, 0.57)
                ])))
    return float(np.mean(fold_means))


def build_exp013_embed_q10_s2_v2_iw(tr: pd.DataFrame, te: pd.DataFrame, all_meta: pd.DataFrame, force: bool = False) -> pd.DataFrame:
    oof_p = OUT / "exp013_embed_q10_s2_v2_iw_oof.pkl"
    npz_p = OUT / "test_pred_exp013_embed_q10_s2_v2_iw.npz"
    if (not force) and oof_p.is_file() and npz_p.is_file():
        print("Loaded cached exp013_embed_q10_s2_v2_iw.", flush=True)
        return pd.read_pickle(oof_p)

    print("\n=== FITTING exp013_embed_q10_s2_v2_iw (94%-S2 Embeddings + IW, 15 folds + full train) ===", flush=True)
    all_ids = all_meta["id"].to_numpy(np.int64)
    id_to_pos = {int(pid): i for i, pid in enumerate(all_ids)}
    s2_df = pd.read_csv(INTERIM / "exp012_texts_s2.csv").set_index("id")

    E_q4b = load_aligned_emb(INTERIM / "emb_exp013_qwen3_4b_s2.npz", all_ids)
    E_bge = load_aligned_emb(INTERIM / "emb_exp013_bge_m3_s2.npz", all_ids)
    E_sp2 = load_aligned_emb(INTERIM / "emb_exp013_specter2_s2.npz", all_ids)
    llm_dense_all = np.hstack([0.8 * E_q4b, 0.6 * E_bge, 0.4 * E_sp2]).astype(np.float32)

    s_idx = StaticMetaIndex.build(all_meta)
    buckets = []
    for seed in SEEDS:
        for k, (ia, iv) in enumerate(folds(tr, seed)):
            f_df, v_df = tr.iloc[ia], tr.iloc[iv]
            v_df = v_df[scored_mask(v_df)]
            ext = Q10FeatureExtractor(s_idx).fit(f_df)
            Xtr_q10 = ext.transform(f_df, loo=True).to_numpy(np.float32)
            Xva_q10 = ext.transform(v_df, loo=False).to_numpy(np.float32)
            tr_p = np.array([id_to_pos[int(i)] for i in f_df["id"]], dtype=np.int32)
            va_p = np.array([id_to_pos[int(i)] for i in v_df["id"]], dtype=np.int32)
            eg_v, pb_v = fit_predict_embed_q10_s2(
                f_df, v_df, Xtr_q10, Xva_q10, llm_dense_all[tr_p], llm_dense_all[va_p],
                s2_df.loc[f_df["id"].to_numpy(int)], s2_df.loc[v_df["id"].to_numpy(int)],
                seed=seed, C=0.35, sample_weight=_importance_weights(f_df),
            )
            buckets.append(pd.DataFrame({
                "seed": seed, "fold": k, "id": v_df["id"].to_numpy(int),
                "label": v_df["label"].to_numpy(int), "venue": v_df["venue"].to_numpy(),
                "pb": pb_v, "eg": eg_v,
            }))

    ext_f = Q10FeatureExtractor(s_idx).fit(tr)
    eg_te, pb_te = fit_predict_embed_q10_s2(
        tr, te, ext_f.transform(tr, loo=True).to_numpy(np.float32), ext_f.transform(te, loo=False).to_numpy(np.float32),
        llm_dense_all[[id_to_pos[int(i)] for i in tr["id"]]], llm_dense_all[[id_to_pos[int(i)] for i in te["id"]]],
        s2_df.loc[tr["id"].to_numpy(int)], s2_df.loc[te["id"].to_numpy(int)],
        seed=0, C=0.35, sample_weight=_importance_weights(tr),
    )
    return save_oof_and_test("exp013_embed_q10_s2_v2_iw", buckets, te, pb_te, eg_te, None)


def _discover_exp013_models(idx: pd.MultiIndex, te_ids: np.ndarray) -> dict[str, tuple[pd.DataFrame, dict, list[int]]]:
    found: dict[str, tuple[pd.DataFrame, dict, list[int]]] = {}
    for oof_p in sorted(OUT.glob("s2iw*_oof.csv")):
        stem = oof_p.name[: -len("_oof.csv")]
        npz_p = OUT / f"test_pred_{stem}.npz"
        if not npz_p.is_file():
            print(f"[SKIP] {stem}: missing {npz_p.name}", flush=True)
            continue
        df = pd.read_csv(oof_p).set_index(["seed", "fold", "id"]).sort_index()
        seeds_ok = [s for s in SEEDS if (df.index.get_level_values("seed") == s).sum() == 2038]
        if not seeds_ok:
            print(f"[SKIP] {stem}: no complete seed", flush=True)
            continue
        sub_idx = idx[np.isin(idx.get_level_values("seed"), seeds_ok)]
        assert sub_idx.isin(df.index).all(), f"{stem}: index mismatch for seeds={seeds_ok}"
        df = df.loc[sub_idx]
        assert np.isfinite(df[["pb", "eg"]].to_numpy(float)).all(), f"{stem}: non-finite OOF"
        td = _align_test_dict(dict(np.load(npz_p)), te_ids, stem)
        found[stem] = (df, td, seeds_ok)
    return found


def main(force_local: bool = False) -> int:
    t0 = time.time()
    tr, te = load_all(check=True)
    te_ids = te["id"].to_numpy(np.int64)
    all_meta = pd.concat([tr[["id", "venue", "year", "title", "authors", "doi"]], te[["id", "venue", "year", "title", "authors", "doi"]]], ignore_index=True)
    _, E4 = exp004()
    idx = E4.index
    idx_df = idx.to_frame(index=False)
    sa, fa, ia_s = idx_df["seed"].to_numpy(int), idx_df["fold"].to_numpy(int), idx_df["id"].to_numpy(int)
    ya = E4["label"].to_numpy(int)
    yb = (ya > 1).astype(int)

    txt08 = pd.read_csv(INTERIM / "exp008_texts.csv")
    ha_map = dict(zip(txt08["id"].to_numpy(int), txt08["has_abs"].to_numpy(int)))
    ha = np.array([ha_map[int(i)] for i in ia_s], dtype=int) == 1

    # 1. Local S2-emb upgrade
    eq13_df = build_exp013_embed_q10_s2_v2_iw(tr, te, all_meta, force=force_local).loc[idx]
    eq12_iw_df = pd.read_pickle(OUT / "exp012b_embed_q10_s2_iw_oof.pkl").loc[idx]
    eq_v2_df = pd.read_pickle(OUT / "exp008_embed_q10_v2_oof.pkl").loc[idx]
    s2_lin_df = pd.read_pickle(OUT / "exp012a_s2_text_lin_oof.pkl").loc[idx]

    print("\n=== TABLE 0: LOCAL EMBED_Q10 EVOLUTION ===")
    for nm, mdf in [("exp008_embed_q10_v2", eq_v2_df), ("exp012b_embed_q10_s2_iw", eq12_iw_df), ("exp013_embed_q10_s2_v2_iw", eq13_df)]:
        aucs = _eval_split_auc(mdf, ha_map)
        cv_m, _ = fast_t55_eval(mdf["pb"].to_numpy(float), mdf["eg"].to_numpy(float), sa, fa, ia_s, ya)
        sm_m = _eval_smooth_t(mdf["pb"].to_numpy(float), mdf["eg"].to_numpy(float), sa, fa, ia_s, ya)
        tw_m = _venue_reweighted_t55(mdf)
        print(f"  {nm:26s} | AUC={aucs['all']:.4f} (abs1={aucs['has_abs_1']:.4f} cav={aucs['cav']:.4f}) | T55={cv_m:.5f} SmT={sm_m:.5f} TestW={tw_m:.5f}")

    # Load existing pillars + EXP-011 + EXP-013
    ctx_models = discover_ctx_models(idx, E4, require_test=False, min_oof_auc=0.78)
    abs_sp2_df = discover_kaggle_abs_models(idx, require_test=False, min_auc=0.75)["exp007_abs_specter2"][0]
    knn_df = load_local_exp007_models(idx, require_test=False)["exp007_oa_ref_knn"][0]
    eq10_df = pd.read_pickle(OUT / "exp005_embed_q10_oof.pkl").loc[idx]
    jpl_sp2 = pd.read_csv(OUT / "joint_pl_specter2_oof.csv").set_index(["seed", "fold", "id"]).loc[idx]
    jpl_bge = pd.read_csv(OUT / "joint_pl_bge_large_oof.csv").set_index(["seed", "fold", "id"]).loc[idx]
    je5 = pd.read_csv(OUT / "joint_e5_large_oof.csv").set_index(["seed", "fold", "id"]).loc[idx]
    z_q10, g_q10 = strict_nested_q10_residual(tr, all_meta, idx_df, ya)

    def _lz(m): return logit(np.clip(m["pb"].to_numpy(float), 1e-6, 1.0 - 1e-6))
    def _eg(m): return m["eg"].to_numpy(float)

    z_e4, g_e4 = _lz(E4), _eg(E4)
    z_ctx = np.mean([_lz(df) for df, _ in ctx_models.values()], axis=0)
    g_ctx = np.mean([_eg(df) for df, _ in ctx_models.values()], axis=0)
    z_sp2, g_sp2 = _lz(abs_sp2_df), _eg(abs_sp2_df)
    z_knn, g_knn = _lz(knn_df), _eg(knn_df)
    z_j3 = 0.40 * _lz(jpl_sp2) + 0.40 * _lz(jpl_bge) + 0.20 * _lz(je5)
    g_j3 = 0.40 * _eg(jpl_sp2) + 0.40 * _eg(jpl_bge) + 0.20 * _eg(je5)
    z_s2l, g_s2l = _lz(s2_lin_df), _eg(s2_lin_df)

    # Baselines: EXP007_v2 and exp011_v2 (KeepCtx_E25_Sp5_J3_18_eq_iw_s2_03)
    z_007 = 0.30 * z_e4 + 0.32 * z_ctx + 0.18 * z_sp2 + 0.15 * _lz(eq10_df) + 0.05 * z_knn + 0.20 * z_q10
    g_007 = 0.30 * g_e4 + 0.32 * g_ctx + 0.18 * g_sp2 + 0.15 * _eg(eq10_df) + 0.05 * g_knn + 0.23 * g_q10
    z_011v2 = 0.97 * (0.25 * z_e4 + 0.32 * z_ctx + 0.05 * z_sp2 + 0.18 * z_j3 + 0.15 * _lz(eq12_iw_df) + 0.05 * z_knn + 0.20 * z_q10) + 0.03 * z_s2l
    g_011v2 = 0.97 * (0.25 * g_e4 + 0.32 * g_ctx + 0.05 * g_sp2 + 0.18 * g_j3 + 0.15 * _eg(eq12_iw_df) + 0.05 * g_knn + 0.23 * g_q10) + 0.03 * g_s2l
    pb_007 = _prob(z_007)
    pb_011v2 = _prob(z_011v2)

    m13 = _discover_exp013_models(idx, te_ids)
    assert m13, "No verified EXP-013 s2iw*_oof.csv + test_pred_*.npz found in outputs/research/!"

    print("\n=== TABLE 1: EXP-013 STANDALONE MODELS ===")
    standalone_rows = []
    for stem, (mdf, _, sh) in m13.items():
        aucs = _eval_split_auc(mdf, ha_map)
        sub_df = mdf.index.to_frame(index=False)
        ss, ff, ii = sub_df["seed"].to_numpy(int), sub_df["fold"].to_numpy(int), sub_df["id"].to_numpy(int)
        yy = mdf["label"].to_numpy(int)
        cv_s = _eval_subset_t55(mdf["pb"].to_numpy(float), mdf["eg"].to_numpy(float), ss, ff, ii, yy, sh)
        sm_s = _eval_subset_smooth_t(mdf["pb"].to_numpy(float), mdf["eg"].to_numpy(float), ss, ff, ii, yy, sh)
        tw_s = _venue_reweighted_t55(mdf) if sh == [0, 1, 2] else 0.0
        pos_in_idx = idx.get_indexer(mdf.index)
        corr_11 = float(np.corrcoef(_lz(mdf), z_011v2[pos_in_idx])[0, 1])
        standalone_rows.append({"model": stem, "seeds": sh, "aucs": {k: round(v, 4) for k, v in aucs.items()}, "T55": round(cv_s, 5), "SmoothT": round(sm_s, 5), "TestW_T55": round(tw_s, 5), "corr_011v2": round(corr_11, 4)})
        print(
            f"  {stem:22s} s={sh} | AUC={aucs['all']:.4f} (abs1={aucs['has_abs_1']:.4f} abs0={aucs['has_abs_0']:.4f}) | "
            f"cav={aucs['cav']:.4f} kr={aucs['kr']:.4f} lics={aucs['lics']:.4f} lpnmr={aucs['lpnmr']:.4f} | "
            f"T55={cv_s:.5f} SmT={sm_s:.5f} corr={corr_11:.3f}"
        )

    # Full 15-fold EXP-013 models
    full_15_keys = [k for k, (_, _, sh) in m13.items() if sh == [0, 1, 2] and k != "s2iw_qwen25_3b_lora"]
    s2iw_parts = [(0.45 if "specter2" in k else (0.40 if "bge" in k else 0.15), k) for k in full_15_keys if not k.startswith("s2iw_pl_")]
    if s2iw_parts:
        wtot = sum(w for w, _ in s2iw_parts)
        z_s2iw_enc = sum((w / wtot) * _lz(m13[k][0]) for w, k in s2iw_parts)
        g_s2iw_enc = sum((w / wtot) * _eg(m13[k][0]) for w, k in s2iw_parts)
    else:
        z_s2iw_enc, g_s2iw_enc = z_j3, g_j3

    pl_keys = [k for k in full_15_keys if k.startswith("s2iw_pl_")]
    z_s2iw_pl = np.mean([_lz(m13[k][0]) for k in pl_keys], axis=0) if pl_keys else None
    g_s2iw_pl = np.mean([_eg(m13[k][0]) for k in pl_keys], axis=0) if pl_keys else None

    cands: dict[str, tuple[np.ndarray, np.ndarray]] = {
        "EXP007_v2": (pb_007, g_007),
        "exp011_v2 (LB 0.67796)": (pb_011v2, g_011v2),
    }

    def _add_13(name: str, w_e4: float, w_ctx: float, w_sp2: float, w_j3: float, w_s2iw: float, w_eq: float, w_knn: float, eq_df: pd.DataFrame, s2_w: float = 0.0, use_pl: bool = False):
        zs, gs = (z_s2iw_pl, g_s2iw_pl) if (use_pl and z_s2iw_pl is not None) else (z_s2iw_enc, g_s2iw_enc)
        zo = w_e4 * z_e4 + w_ctx * z_ctx + w_sp2 * z_sp2 + w_j3 * z_j3 + w_s2iw * zs + w_eq * _lz(eq_df) + w_knn * z_knn + 0.20 * z_q10
        go = w_e4 * g_e4 + w_ctx * g_ctx + w_sp2 * g_sp2 + w_j3 * g_j3 + w_s2iw * gs + w_eq * _eg(eq_df) + w_knn * g_knn + 0.23 * g_q10
        if s2_w > 0:
            zo = (1.0 - s2_w) * zo + s2_w * z_s2l
            go = (1.0 - s2_w) * go + s2_w * g_s2l
        cands[name] = (_prob(zo), go)

    # Swap eq13 into exp011_v2 first (isolated S2-emb upgrade)
    _add_13("exp011_v2+Eq13", 0.25, 0.32, 0.05, 0.18, 0.00, 0.15, 0.05, eq13_df, s2_w=0.03)
    # Sweep clean KeepCtx + jpl3 + s2iw + Eq13
    for w_s2 in (0.06, 0.10, 0.14, 0.18, 0.22):
        for w_e4, w_ctx, w_sp, w_j3 in [(0.25, 0.32, 0.04, 0.19 - w_s2), (0.23, 0.32, 0.00, 0.25 - w_s2), (0.28 - w_s2 / 2, 0.32, 0.05, 0.15 - w_s2 / 2)]:
            if w_j3 < 0 or w_e4 < 0:
                continue
            tag = f"KCtx_E{int(round(w_e4*100))}_Sp{int(round(w_sp*100))}_J{int(round(w_j3*100))}_S13_{int(round(w_s2*100))}"
            _add_13(f"{tag}_s0", w_e4, w_ctx, w_sp, w_j3, w_s2, 0.15, 0.05, eq13_df, s2_w=0.00)
            _add_13(f"{tag}_s3", w_e4, w_ctx, w_sp, w_j3, w_s2, 0.15, 0.05, eq13_df, s2_w=0.03)
    if z_s2iw_pl is not None:
        for w_s2 in (0.10, 0.16, 0.22):
            _add_13(f"KCtx_PL13_{int(w_s2*100)}_s3", 0.24, 0.32, 0.02, 0.22 - w_s2, w_s2, 0.15, 0.05, eq13_df, s2_w=0.03, use_pl=True)

    _, arr_v2 = fast_t55_eval(pb_007, g_007, sa, fa, ia_s, ya)
    _, arr_11 = fast_t55_eval(pb_011v2, g_011v2, sa, fa, ia_s, ya)

    def _make_df(pb_v, eg_v):
        d = E4.copy()
        d["pb"] = np.clip(pb_v, 1e-6, 1.0 - 1e-6)
        d["eg"] = eg_v
        return d

    print("\n=== TABLE 2: 15-FOLD EXP-013 ENSEMBLE SCREEN (vs EXP007_v2=0.63768 & exp011_v2=0.63800) ===")
    screen = []
    for cname, (pbo, ego) in cands.items():
        cv_c, arr_c = fast_t55_eval(pbo, ego, sa, fa, ia_s, ya)
        sm_c = _eval_smooth_t(pbo, ego, sa, fa, ia_s, ya)
        tw_c = _venue_reweighted_t55(_make_df(pbo, ego))
        auc_c = float(roc_auc_score(yb, pbo))
        auc_1 = float(roc_auc_score(yb[ha], pbo[ha]))
        d_11 = arr_c - arr_11
        sd_11 = {str(s): round(float(d_11[s * 5 : (s + 1) * 5].mean()), 5) for s in SEEDS}
        screen.append({
            "cand": cname, "T55": round(cv_c, 5), "SmoothT": round(sm_c, 5), "TestW_T55": round(tw_c, 5),
            "d_vs_011v2": round(float(d_11.mean()), 5), "wins_vs_011v2": int((d_11 > 0).sum()),
            "sd_vs_011v2": sd_11, "auc": round(auc_c, 4), "auc_abs1": round(auc_1, 4),
            "comp": 0.5 * cv_c + 0.5 * sm_c,
        })
    for r in sorted(screen, key=lambda x: -x["comp"])[:16]:
        print(f"  {r['cand']:34s} | T55={r['T55']:.5f} SmT={r['SmoothT']:.5f} TestW={r['TestW_T55']:.5f} | d11={r['d_vs_011v2']:+.5f} ({r['wins_vs_011v2']:2d}/15) | AUC={r['auc']:.4f} abs1={r['auc_abs1']:.4f}")

    # Full policy + 298-paper bootstrap audit vs exp011_v2 on Top 5
    ranked = [r["cand"] for r in sorted([r for r in screen if r["cand"] not in ("EXP007_v2", "exp011_v2 (LB 0.67796)")], key=lambda x: -x["comp"])[:5]]
    df_11 = _make_df(pb_011v2, g_011v2)
    df_007 = _make_df(pb_007, g_007)
    top_audit = []
    print("\n=== TABLE 3: TOP 5 FULL POLICY & 298-PAPER BOOTSTRAP AUDIT ===")
    for cname in ["EXP007_v2", "exp011_v2 (LB 0.67796)"] + ranked:
        cdf = _make_df(*cands[cname])
        aucs = _eval_split_auc(cdf, ha_map)
        tw_c = _venue_reweighted_t55(cdf)
        pols = eval_top_policies(cdf)
        for pname in ("FixedT55", "P0_baseline", "P3_plugin_g1"):
            pr = pols[pname]
            d11 = pr["fold_scores"] - arr_11
            wr_007, _ = subsample_298_win_rate(cdf, df_007, policy=pname, n_draws=210)
            wr_11, _ = subsample_298_win_rate(cdf, df_11, policy=pname, n_draws=210)
            row3 = {
                "cand": cname, "policy": pname, "honest": round(pr["honest"], 5),
                "TestW_T55": round(tw_c, 5), "delta_011v2": round(float(d11.mean()), 5),
                "wins_011v2": int((d11 > 0).sum()), "win298_007": round(wr_007, 4), "win298_011v2": round(wr_11, 4),
                "auc": round(aucs["all"], 4), "venues": {v: round(aucs[v], 4) for v in ("cav", "kr", "lics", "lpnmr")},
            }
            top_audit.append(row3)
            print(f"  {cname:34s} + {pname:12s} | CV={pr['honest']:.5f} d11={d11.mean():+.5f} ({int((d11>0).sum()):2d}/15) | w007={wr_007*100:5.1f}% w11={wr_11*100:5.1f}% | AUC={aucs['all']:.4f} cav={aucs['cav']:.4f} lics={aucs['lics']:.4f}")

    # Dedicated Qwen2.5-3B LoRA Ablation on its complete seeds
    qwen_abl = []
    if "s2iw_qwen25_3b_lora" in m13:
        df_q, _, sh_q = m13["s2iw_qwen25_3b_lora"]
        print(f"\n=== TABLE 4: QWEN2.5-3B LORA ABLATION ON COMPLETE SEEDS {sh_q} ===")
        q_mask = np.isin(sa, sh_q)
        sa_q, fa_q, ia_q, ya_q = sa[q_mask], fa[q_mask], ia_s[q_mask], ya[q_mask]
        yb_q = (ya_q > 1).astype(int)
        zq = _lz(df_q)
        gq = _eg(df_q)
        best_13_name = ranked[0]
        pb_b13, g_b13 = cands[best_13_name]
        for bname, pb_b, g_b in [("exp011_v2", pb_011v2, g_011v2), (best_13_name, pb_b13, g_b13)]:
            zb_q = logit(np.clip(pb_b[q_mask], 1e-6, 1.0 - 1e-6))
            gb_q = g_b[q_mask]
            for w in (0.00, 0.05, 0.08, 0.12, 0.16):
                p_mix = _prob((1.0 - w) * zb_q + w * zq)
                g_mix = (1.0 - w) * gb_q + w * gq
                t55_q = _eval_subset_t55(p_mix, g_mix, sa_q, fa_q, ia_q, ya_q, sh_q)
                smt_q = _eval_subset_smooth_t(p_mix, g_mix, sa_q, fa_q, ia_q, ya_q, sh_q)
                auc_q = float(roc_auc_score(yb_q, p_mix))
                qwen_abl.append({"base": bname, "w_qwen": w, "T55": round(t55_q, 5), "SmoothT": round(smt_q, 5), "auc": round(auc_q, 4)})
                print(f"  {bname:30s} + w={w:.2f}*Qwen3B | T55={t55_q:.5f} SmT={smt_q:.5f} | AUC={auc_q:.4f}")

    out_json = OUT / "exp013_local_audit.json"
    out_json.write_text(json.dumps({"standalone": standalone_rows, "screen": screen, "top_audit": top_audit, "qwen3b_ablation": qwen_abl}, indent=2), encoding="utf-8")
    print(f"\nSaved {out_json} in {time.time() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        raise SystemExit(main(force_local=("--force-local" in sys.argv)))
