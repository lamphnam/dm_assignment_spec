"""CPU-only zero-leakage feature packer for EXP-010 (TabPFN v2 + TabICL + CatBoost on Kaggle T4 x2).

    .venv-gpu\\Scripts\\python.exe -m scripts.pack_exp010_kaggle

Builds strictly zero-leakage 15-fold + full-train/test packs:
  - Branch A (`feat_all` <= 250 cols, `feat_noq10` drops Q-10/id/pos/doi/vol/clu):
      OpenAlex graph/prop/static + core Q-10/auth/title + fold-fit PCA(80) + inner-5-fold kNN(24) + inner-5-fold LogReg(8)
  - Branch B (`meta` ~44 cols):
      OOF neural/graph logits & gains + model disagreement + strictly nested Q-10 residual + unsupervised gating cols

Outputs:
  - data/interim/exp010_tabpfn_pack.npz
  - data/interim/exp010_meta_info.json
  - co3029_exp010_tabpfn_dataset.zip
"""
from __future__ import annotations

import json
import shutil
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import OneHotEncoder
from threadpoolctl import threadpool_limits

from research.ens_compare import exp004
from research.exp005_ensemble import _prob
from research.exp008_llm_emb_cv import INTERIM, _emb_knn_probs, load_aligned_emb
from research.finetune_cv import OUT, logit
from scripts.blend_exp006_local import discover_ctx_models
from scripts.blend_exp007_local import (
    discover_kaggle_abs_models,
    fit_full_embed_q10,
    load_local_exp007_models,
    strict_nested_q10_residual,
)
from src.data import ROOT, load_all, title_key
from src.features_openalex import OpenAlexIndex, build_fold_graph_matrices
from src.features_q10 import Q10FeatureExtractor, StaticMetaIndex
from src.models import CompactQ10Residual, _compact_q10_meta, _compact_q10_matrix
from src.validation import SEEDS, folds, scored_mask

ZIP_PATH = ROOT / "co3029_exp010_tabpfn_dataset.zip"

Q10_DROP_IN_NOQ10 = (
    "rel_pos", "dist_from_end", "id_norm", "doi_num", "has_doi_num", "doi_rel_num",
    "vol_cnt", "clu_cnt", "sim_left3", "sim_right3", "sim_diff_lr", "sim_max_adj",
    "sim_vy_mean", "sim_vol_mean", "lp_multi_b", "lp_multi_g",
    "vol_b", "vol_g", "nb_left_b", "nb_right_b", "d_min", "nb1_b", "nb1_g",
    "nb_b_3.0", "nb_g_3.0", "nb_b_7.0", "nb_g_7.0", "nb_res_b_2", "nb_res_g_2",
)
Q10_SAFE_KEEP = (
    "n_authors", "title_len_char", "title_len_word", "has_colon", "has_question", "n_hyphens",
    "auth_max_g", "auth_mean_g", "auth_max_w", "auth_known", "auth_log_n",
    "lp_auth_b", "lp_auth_g", "vy_b", "vy_g",
    "knn7_k5_g", "knn7_k5_b", "knn7_k20_g", "knn7_k20_b",
)


def _align_test_dict(td: dict, te_ids: np.ndarray) -> dict:
    src_ids = np.asarray(td["id"], dtype=np.int64)
    if np.array_equal(src_ids, te_ids):
        return td
    assert set(src_ids.tolist()) == set(te_ids.tolist()), "Test ID mismatch!"
    pos = {int(pid): i for i, pid in enumerate(src_ids)}
    perm = np.array([pos[int(pid)] for pid in te_ids], dtype=np.int64)
    out = {}
    for k, v in td.items():
        arr = np.asarray(v)
        if arr.ndim == 1 and len(arr) == len(src_ids):
            out[k] = arr[perm]
        elif arr.ndim >= 2 and arr.shape[1] == len(src_ids):
            out[k] = arr[:, perm, ...]
        else:
            out[k] = arr
    return out


def _inner_emb_features(
    emb_list: list[np.ndarray],
    pos_tr: np.ndarray,
    pos_va: np.ndarray,
    y_tr: np.ndarray,
    venues_tr: np.ndarray,
    venues_va: np.ndarray,
    groups_tr: np.ndarray,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute inner-5-fold OOF (for tr) & full-tr (for va/te) kNN(24 cols) + LogReg(8 cols)."""
    ohe = OneHotEncoder(handle_unknown="ignore").fit(venues_tr.reshape(-1, 1))
    v_tr = ohe.transform(venues_tr.reshape(-1, 1)).toarray().astype(np.float32)
    v_va = ohe.transform(venues_va.reshape(-1, 1)).toarray().astype(np.float32)

    n_tr = len(pos_tr)
    n_va = len(pos_va)
    n_emb = len(emb_list)
    feats_tr = np.zeros((n_tr, n_emb * 8), dtype=np.float32)
    feats_va = np.zeros((n_va, n_emb * 8), dtype=np.float32)

    skf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=100 + seed)
    splits = list(skf.split(np.zeros(n_tr), y_tr, groups_tr))

    def _one_block(E_full: np.ndarray, idx_fit: np.ndarray, idx_tgt: np.ndarray, y_fit: np.ndarray, vf: np.ndarray, vt: np.ndarray) -> np.ndarray:
        E_f, E_t = E_full[idx_fit], E_full[idx_tgt]
        q_knn = _emb_knn_probs(E_f, y_fit, E_t, k=25)  # (N, 4)
        S = np.maximum(E_t @ E_f.T, 0.0)
        kk = min(25, len(idx_fit))
        top_idx = np.argpartition(-S, kk - 1, axis=1)[:, :kk]
        sims = np.take_along_axis(S, top_idx, 1)
        s_mean = sims.mean(axis=1, keepdims=True)
        s_max = sims.max(axis=1, keepdims=True)

        Xf = np.hstack([E_f, 0.35 * vf])
        Xt = np.hstack([E_t, 0.35 * vt])
        qs_lr = np.zeros((len(idx_tgt), 4), dtype=np.float64)
        for j, thr in enumerate((2, 3, 4, 5)):
            clf = LogisticRegression(C=1.0, max_iter=800, random_state=seed + j).fit(Xf, (y_fit >= thr).astype(int))
            qs_lr[:, j] = clf.predict_proba(Xt)[:, 1]
        pb_lr = qs_lr[:, 0:1]
        eg_lr = qs_lr.mean(axis=1, keepdims=True)
        return np.hstack([q_knn, s_mean, s_max, pb_lr, eg_lr]).astype(np.float32)

    for j_e, E_full in enumerate(emb_list):
        c0, c1 = j_e * 8, (j_e + 1) * 8
        for ia2, iv2 in splits:
            feats_tr[iv2, c0:c1] = _one_block(E_full, pos_tr[ia2], pos_tr[iv2], y_tr[ia2], v_tr[ia2], v_tr[iv2])
        feats_va[:, c0:c1] = _one_block(E_full, pos_tr, pos_va, y_tr, v_tr, v_va)

    return feats_tr, feats_va


def main() -> int:
    t0 = time.time()
    tr, te = load_all(check=True)
    all_meta = pd.concat(
        [tr[["id", "venue", "year", "title", "authors", "doi"]], te[["id", "venue", "year", "title", "authors", "doi"]]],
        ignore_index=True,
    )
    oa_idx = OpenAlexIndex.build(all_meta)
    s_idx = StaticMetaIndex.build(all_meta)
    sorted_ids = s_idx.meta["id"].to_numpy(np.int64)
    id_to_pos = s_idx.id_to_idx

    E_q4b = load_aligned_emb(INTERIM / "emb_exp008_qwen3_4b.npz", sorted_ids)
    E_bge = load_aligned_emb(INTERIM / "emb_exp008_bge_m3.npz", sorted_ids)
    E_sp2 = load_aligned_emb(INTERIM / "emb_oa_specter2.npz", sorted_ids)
    E_sci = load_aligned_emb(INTERIM / "emb_oa_scincl.npz", sorted_ids)
    E_e7 = s_idx.E7.astype(np.float32)

    emb4_for_knn = [E_q4b, E_bge, E_sp2, E_sci]
    pca_specs = [("q4b", E_q4b, 24), ("bge", E_bge, 16), ("sp2", E_sp2, 16), ("sci", E_sci, 12), ("e7", E_e7, 12)]

    txt_df = pd.read_csv(INTERIM / "exp008_texts.csv")
    ha_map = dict(zip(txt_df["id"].to_numpy(int), txt_df["has_abs"].to_numpy(int)))

    # =========================================================================
    # BRANCH A: Pure Feature-Level Tabular Pack (ZERO neural OOFs, <= 250 cols)
    # =========================================================================
    q10_keep_cols = list(Q10_DROP_IN_NOQ10) + list(Q10_SAFE_KEEP)
    q10_noq10_flags = [False] * len(Q10_DROP_IN_NOQ10) + [True] * len(Q10_SAFE_KEEP)
    pca_names = [f"pca_{tag}_{i}" for tag, _, k in pca_specs for i in range(k)]
    emb_names = [f"emb_{tag}_{fn}" for tag in ("q4b", "bge", "sp2", "sci") for fn in ("k_q2", "k_q3", "k_q4", "k_q5", "k_smean", "k_smax", "lr_pb", "lr_eg")]
    oa_names = [f"oa_{i}" for i in range(87)]  # verified in probe
    feat_names_a = oa_names + q10_keep_cols + pca_names + emb_names
    noq10_mask = np.array([True] * len(oa_names) + q10_noq10_flags + [True] * (len(pca_names) + len(emb_names)), dtype=bool)
    assert len(feat_names_a) == int(noq10_mask.shape[0])
    assert len(feat_names_a) <= 250, f"Too many Branch A columns: {len(feat_names_a)}"

    def _build_branch_a_split(f_df: pd.DataFrame, v_df: pd.DataFrame, seed: int) -> tuple[np.ndarray, np.ndarray]:
        pos_tr = np.array([id_to_pos[int(pid)] for pid in f_df["id"]], dtype=np.int32)
        pos_va = np.array([id_to_pos[int(pid)] for pid in v_df["id"]], dtype=np.int32)
        y_tr = f_df["label"].to_numpy(int)
        grp_tr = f_df["title"].map(title_key).to_numpy()

        _, _, g_tr_oa, g_va_oa = build_fold_graph_matrices(oa_idx, f_df, v_df, inner_seed=42 + seed)
        assert g_tr_oa.shape[1] == len(oa_names)

        ext = Q10FeatureExtractor(s_idx).fit(f_df)
        q_tr_df = ext.transform(f_df, loo=True)[q10_keep_cols].to_numpy(np.float32)
        q_va_df = ext.transform(v_df, loo=False)[q10_keep_cols].to_numpy(np.float32)

        pca_tr_parts, pca_va_parts = [], []
        for _, E_mat, n_comp in pca_specs:
            p = PCA(n_components=n_comp, random_state=seed).fit(E_mat[pos_tr])
            pca_tr_parts.append(p.transform(E_mat[pos_tr]).astype(np.float32))
            pca_va_parts.append(p.transform(E_mat[pos_va]).astype(np.float32))

        e_tr_knn, e_va_knn = _inner_emb_features(
            emb4_for_knn, pos_tr, pos_va, y_tr, f_df["venue"].to_numpy(), v_df["venue"].to_numpy(), grp_tr, seed=seed
        )

        Xa_tr = np.nan_to_num(np.hstack([g_tr_oa, q_tr_df] + pca_tr_parts + [e_tr_knn]), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        Xa_va = np.nan_to_num(np.hstack([g_va_oa, q_va_df] + pca_va_parts + [e_va_knn]), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        assert Xa_tr.shape[1] == len(feat_names_a) and np.isfinite(Xa_tr).all() and np.isfinite(Xa_va).all()
        return Xa_tr, Xa_va

    print(f"Building Branch A ({len(feat_names_a)} total cols, {int(noq10_mask.sum())} noq10 cols) across 15 folds + Test...", flush=True)
    pack_dict: dict[str, np.ndarray] = {
        "feat_names_a": np.array(feat_names_a),
        "noq10_mask": noq10_mask,
    }
    for s in SEEDS:
        for f, (ia, iv) in enumerate(folds(tr, s)):
            tf = time.time()
            f_df = tr.iloc[ia]
            v_df = tr.iloc[iv]
            v_df = v_df[scored_mask(v_df)]
            Xa_tr, Xa_va = _build_branch_a_split(f_df, v_df, seed=s)
            key = f"s{s}_f{f}"
            pack_dict[f"Xa_tr_{key}"] = Xa_tr
            pack_dict[f"Xa_va_{key}"] = Xa_va
            pack_dict[f"y_tr_{key}"] = f_df["label"].to_numpy(np.int8)
            pack_dict[f"y_va_{key}"] = v_df["label"].to_numpy(np.int8)
            pack_dict[f"id_va_{key}"] = v_df["id"].to_numpy(np.int64)
            pack_dict[f"ven_va_{key}"] = v_df["venue"].to_numpy(dtype="U8")
            print(f"  [Branch A] {key} shapes tr={Xa_tr.shape} va={Xa_va.shape} ({time.time() - tf:.1f}s)", flush=True)

    Xa_full_tr, Xa_full_te = _build_branch_a_split(tr, te, seed=0)
    pack_dict["Xa_full_tr"] = Xa_full_tr
    pack_dict["Xa_full_te"] = Xa_full_te
    pack_dict["y_full_tr"] = tr["label"].to_numpy(np.int8)
    pack_dict["te_ids"] = te["id"].to_numpy(np.int64)

    # =========================================================================
    # BRANCH B: Zero-Leakage Non-Linear Meta Pack (~44 cols, scored rows only)
    # =========================================================================
    print("\nBuilding Branch B (Zero-Leakage Meta Pack)...", flush=True)
    _, E4 = exp004()
    idx = E4.index
    idx_df = idx.to_frame(index=False)
    y_oof = E4["label"].to_numpy(int)
    te_ids = te["id"].to_numpy(np.int64)

    ctx_models = discover_ctx_models(idx, E4, require_test=True, min_oof_auc=0.78)
    kaggle_abs = discover_kaggle_abs_models(idx, require_test=True, min_auc=0.75)
    local_007 = load_local_exp007_models(idx, require_test=True)

    e4_te = _align_test_dict(dict(np.load(ROOT / "outputs" / "exp004_ft_ens_v1" / "test_predictions.npz")), te_ids)
    for k in list(ctx_models):
        df_k, td = ctx_models[k]
        ctx_models[k] = (df_k, _align_test_dict(td, te_ids))
    for k in list(kaggle_abs):
        df_k, td = kaggle_abs[k]
        kaggle_abs[k] = (df_k, _align_test_dict(td, te_ids))
    for k in list(local_007):
        df_k, td = local_007[k]
        if td is not None and "id" in td:
            local_007[k] = (df_k, _align_test_dict(td, te_ids))

    # Load eq10, eq2, q4b_sem, bge_sem
    eq10_oof = pd.read_pickle(OUT / "exp005_embed_q10_oof.pkl").loc[idx]
    g_eq10_te, pb_eq10_te = fit_full_embed_q10(tr, te)
    eq10_te = {"id": te_ids, "pb": pb_eq10_te, "eg": g_eq10_te}

    extra_oof_names = ("exp008_embed_q10_v2", "exp008_qwen3_4b_sem", "exp008_bge_m3_sem")
    extra_oofs = {k: pd.read_pickle(OUT / f"{k}_oof.pkl").loc[idx] for k in extra_oof_names}
    extra_tes = {k: _align_test_dict(dict(np.load(OUT / f"test_pred_{k}.npz")), te_ids) for k in extra_oof_names}

    def _lz_arr(v: np.ndarray) -> np.ndarray:
        return logit(np.clip(np.asarray(v, dtype=np.float64), 1e-6, 1.0 - 1e-6))

    # Assemble base model feature block for OOF (6,114) and Test (596)
    ctx_keys = sorted(ctx_models)
    abs_keys = ["exp007_abs_specter2", "exp007_abs_scincl", "exp007_abs_roberta_large"]

    def _build_meta_model_block(get_z, get_g) -> tuple[np.ndarray, list[str]]:
        cols, names = [], []
        z_e4, g_e4 = get_z("E4"), get_g("E4")
        cols.extend([z_e4, g_e4]); names.extend(["z_e4", "g_e4"])

        ctx_zs = [get_z(k) for k in ctx_keys]
        ctx_gs = [get_g(k) for k in ctx_keys]
        z_ctx_m = np.mean(ctx_zs, axis=0)
        z_ctx_s = np.std(ctx_zs, axis=0)
        g_ctx_m = np.mean(ctx_gs, axis=0)
        cols.extend([z_ctx_m, z_ctx_s, g_ctx_m]); names.extend(["z_ctx_mean", "z_ctx_std", "g_ctx_mean"])
        for k, zk in zip(ctx_keys, ctx_zs):
            cols.append(zk); names.append(f"z_{k}")

        for k in abs_keys + ["exp008_embed_q10_v2", "exp007_oa_ref_knn", "exp007_oa_sparse_linear", "exp008_qwen3_4b_sem", "exp008_bge_m3_sem"]:
            cols.extend([get_z(k), get_g(k)]); names.extend([f"z_{k}", f"g_{k}"])

        z_sp = get_z("exp007_abs_specter2")
        z_eq2 = get_z("exp008_embed_q10_v2")
        core4 = np.vstack([z_e4, z_ctx_m, z_sp, z_eq2])
        cols.extend([z_e4 - z_sp, z_ctx_m - z_sp, z_e4 - z_eq2, np.std(core4, axis=0), np.max(core4, axis=0) - np.min(core4, axis=0)])
        names.extend(["diff_e4_sp", "diff_ctx_sp", "diff_e4_eq2", "std_core4", "span_core4"])
        return np.column_stack(cols).astype(np.float32), names

    oof_sources = {
        "E4": E4,
        **{k: ctx_models[k][0] for k in ctx_keys},
        **{k: kaggle_abs[k][0] for k in abs_keys},
        "exp007_oa_ref_knn": local_007["exp007_oa_ref_knn"][0],
        "exp007_oa_sparse_linear": local_007["exp007_oa_sparse_linear"][0],
        **extra_oofs,
    }
    te_sources = {
        "E4": e4_te,
        **{k: ctx_models[k][1] for k in ctx_keys},
        **{k: kaggle_abs[k][1] for k in abs_keys},
        "exp007_oa_ref_knn": local_007["exp007_oa_ref_knn"][1],
        "exp007_oa_sparse_linear": local_007["exp007_oa_sparse_linear"][1],
        **extra_tes,
    }

    M_oof, meta_mnames = _build_meta_model_block(lambda k: _lz_arr(oof_sources[k]["pb"]), lambda k: np.asarray(oof_sources[k]["eg"], dtype=np.float64))
    M_te, _ = _build_meta_model_block(lambda k: _lz_arr(te_sources[k]["pb"]), lambda k: np.asarray(te_sources[k]["eg"], dtype=np.float64))

    # Strict inner-4-fold Q-10 residual for OOF (15 outer folds), plus exact EXP007_v2 and V3EqV2 baselines
    z_q10_cl, g_q10_cl = strict_nested_q10_residual(tr, all_meta, idx_df, y_oof)
    z_e4 = _lz_arr(E4["pb"]); g_e4 = E4["eg"].to_numpy(float)
    z_ctx = np.mean([_lz_arr(ctx_models[k][0]["pb"]) for k in ctx_keys], axis=0)
    g_ctx = np.mean([ctx_models[k][0]["eg"].to_numpy(float) for k in ctx_keys], axis=0)
    z_sp = _lz_arr(kaggle_abs["exp007_abs_specter2"][0]["pb"]); g_sp = kaggle_abs["exp007_abs_specter2"][0]["eg"].to_numpy(float)
    z_eq10 = _lz_arr(eq10_oof["pb"]); g_eq10 = eq10_oof["eg"].to_numpy(float)
    z_eq2 = _lz_arr(extra_oofs["exp008_embed_q10_v2"]["pb"]); g_eq2 = extra_oofs["exp008_embed_q10_v2"]["eg"].to_numpy(float)
    z_knn = _lz_arr(local_007["exp007_oa_ref_knn"][0]["pb"]); g_knn = local_007["exp007_oa_ref_knn"][0]["eg"].to_numpy(float)

    v2_pb_oof = _prob(0.30 * z_e4 + 0.32 * z_ctx + 0.18 * z_sp + 0.15 * z_eq10 + 0.05 * z_knn + 0.20 * z_q10_cl)
    v2_eg_oof = 0.30 * g_e4 + 0.32 * g_ctx + 0.18 * g_sp + 0.15 * g_eq10 + 0.05 * g_knn + 0.23 * g_q10_cl
    v3_pb_oof = _prob(0.30 * z_e4 + 0.32 * z_ctx + 0.18 * z_sp + 0.15 * z_eq2 + 0.05 * z_knn + 0.20 * z_q10_cl)
    v3_eg_oof = 0.30 * g_e4 + 0.32 * g_ctx + 0.18 * g_sp + 0.15 * g_eq2 + 0.05 * g_knn + 0.23 * g_q10_cl

    # Unsupervised regime features per global node position `0..3089`
    oa_static_map = oa_idx.static_df
    rel_pos_map = dict(zip(s_idx.meta["id"].to_numpy(int), s_idx.static_feats[:, s_idx.static_names.index("rel_pos")]))
    vol_cnt_map = dict(zip(s_idx.meta["id"].to_numpy(int), s_idx.static_feats[:, s_idx.static_names.index("vol_cnt")]))

    def _regime_block(ids_arr: np.ndarray, venues_arr: np.ndarray) -> tuple[np.ndarray, list[str]]:
        rnames = ["ven_cav", "ven_kr", "ven_lics", "ven_lpnmr", "has_abs", "oa_log_abs_words", "oa_matched", "oa_log_cited", "oa_cited_z_vy", "oa_log_refs", "rel_pos", "vol_cnt"]
        oa_r = oa_idx.idx_of(ids_arr)
        cols = [
            (venues_arr == "cav").astype(np.float32),
            (venues_arr == "kr").astype(np.float32),
            (venues_arr == "lics").astype(np.float32),
            (venues_arr == "lpnmr").astype(np.float32),
            np.array([ha_map[int(i)] for i in ids_arr], dtype=np.float32),
            oa_static_map["oa_log_abs_words"].to_numpy(np.float32)[oa_r],
            oa_static_map["oa_matched"].to_numpy(np.float32)[oa_r],
            oa_static_map["oa_log_cited"].to_numpy(np.float32)[oa_r],
            oa_static_map["oa_cited_z_vy"].to_numpy(np.float32)[oa_r],
            oa_static_map["oa_log_refs"].to_numpy(np.float32)[oa_r],
            np.array([rel_pos_map[int(i)] for i in ids_arr], dtype=np.float32),
            np.array([vol_cnt_map[int(i)] for i in ids_arr], dtype=np.float32),
        ]
        return np.column_stack(cols).astype(np.float32), rnames

    R_oof, reg_names = _regime_block(idx_df["id"].to_numpy(int), E4["venue"].to_numpy())
    R_te, _ = _regime_block(te_ids, te["venue"].to_numpy())
    meta_names = meta_mnames + ["z_q10_cl", "g_q10_cl"] + reg_names

    # Assemble Branch B splits (matching scored rows for outer train & val)
    # CRITICAL: for outer fold (s, f), Xb_tr's z_q10_cl uses inner-4-fold Q-10 fit STRICTLY inside ia (NEVER touching iv!)
    id_meta = _compact_q10_meta(all_meta)
    seeds_a = idx_df["seed"].to_numpy(int)
    folds_a = idx_df["fold"].to_numpy(int)
    ids_a = idx_df["id"].to_numpy(int)

    for s in SEEDS:
        ms = seeds_a == s
        s_folds = list(folds(tr, s))
        for f, (ia, iv) in enumerate(s_folds):
            mv = ms & (folds_a == f)
            mt = ms & (~mv)
            # Recompute zero-leakage inner-4-fold q10 specifically inside ia for mt rows
            tr_ia_all = tr.iloc[ia]
            q10_in_map: dict[int, np.ndarray] = {}
            for k2, (_, iv2) in enumerate(s_folds):
                if k2 == f:
                    continue
                iv2_set = set(tr.iloc[iv2]["id"].to_numpy(int))
                ref_in = tr_ia_all[~tr_ia_all["id"].isin(iv2_set)]
                q_in = tr.iloc[iv2]
                q_in = q_in[scored_mask(q_in)]
                mat_in = _compact_q10_matrix(id_meta, ref_in, q_in)
                for pid, row in zip(q_in["id"].to_numpy(int), mat_in):
                    q10_in_map[int(pid)] = row
            X_qtr = np.vstack([q10_in_map[int(pid)] for pid in ids_a[mt]])
            mu, sd = X_qtr.mean(0), X_qtr.std(0) + 1e-9
            yb_mt = (y_oof[mt] > 1).astype(int)
            yg_mt = (y_oof[mt] - 1) / 4.0
            from sklearn.linear_model import Ridge

            clf_in = LogisticRegression(C=0.05, max_iter=500).fit((X_qtr - mu) / sd, yb_mt)
            reg_in = Ridge(alpha=100.0).fit((X_qtr - mu) / sd, yg_mt)
            p_tr_q = np.clip(clf_in.predict_proba((X_qtr - mu) / sd)[:, 1], 1e-6, 1.0 - 1e-6)
            zq_tr = logit(p_tr_q) - logit(float(yb_mt.mean()))
            gq_tr = reg_in.predict((X_qtr - mu) / sd) - float(yg_mt.mean())

            Xb_tr = np.hstack([M_oof[mt], zq_tr[:, None], gq_tr[:, None], R_oof[mt]]).astype(np.float32)
            Xb_va = np.hstack([M_oof[mv], z_q10_cl[mv, None], g_q10_cl[mv, None], R_oof[mv]]).astype(np.float32)
            key = f"s{s}_f{f}"
            pack_dict[f"Xb_tr_{key}"] = np.nan_to_num(Xb_tr, nan=0.0, posinf=0.0, neginf=0.0)
            pack_dict[f"Xb_va_{key}"] = np.nan_to_num(Xb_va, nan=0.0, posinf=0.0, neginf=0.0)
            pack_dict[f"yb_tr_{key}"] = y_oof[mt].astype(np.int8)

    # Full-train Branch B: average 3 seeds' OOF per unique scored train paper ID (2,038 unique rows)
    df_meta_oof = pd.DataFrame(M_oof)
    df_meta_oof["z_q10_cl"] = z_q10_cl
    df_meta_oof["g_q10_cl"] = g_q10_cl
    df_meta_oof["id"] = ids_a
    df_meta_oof["label"] = y_oof
    scored_tr_df = tr[scored_mask(tr)].copy()
    tr_sc_ids = scored_tr_df["id"].to_numpy(int)

    avg_by_id = df_meta_oof.groupby("id").mean(numeric_only=True).loc[tr_sc_ids]
    R_full_tr, _ = _regime_block(tr_sc_ids, scored_tr_df["venue"].to_numpy())
    M_full_b_cols = [avg_by_id[i].to_numpy(np.float32) for i in range(M_oof.shape[1])]
    Xb_full_tr = np.column_stack(M_full_b_cols + [avg_by_id["z_q10_cl"].to_numpy(np.float32), avg_by_id["g_q10_cl"].to_numpy(np.float32)]).astype(np.float32)
    Xb_full_tr = np.hstack([Xb_full_tr, R_full_tr]).astype(np.float32)

    q10_full_mod = CompactQ10Residual(all_meta).fit(tr)
    g_q10_te, z_q10_te = q10_full_mod.predict(te)
    Xb_full_te = np.hstack([M_te, z_q10_te[:, None].astype(np.float32), g_q10_te[:, None].astype(np.float32), R_te]).astype(np.float32)

    assert Xb_full_tr.shape[1] == len(meta_names) and Xb_full_te.shape[1] == len(meta_names)
    assert np.isfinite(Xb_full_tr).all() and np.isfinite(Xb_full_te).all()

    pack_dict["feat_names_b"] = np.array(meta_names)
    pack_dict["Xb_full_tr"] = Xb_full_tr
    pack_dict["Xb_full_te"] = Xb_full_te
    pack_dict["yb_full_tr"] = scored_tr_df["label"].to_numpy(np.int8)

    # Save exact OOF baseline index & EXP007_v2 / V3EqV2 predictions + has_abs_oof for Kaggle eval_summary
    pack_dict["oof_seed"] = seeds_a.astype(np.int8)
    pack_dict["oof_fold"] = folds_a.astype(np.int8)
    pack_dict["oof_id"] = ids_a.astype(np.int64)
    pack_dict["oof_label"] = y_oof.astype(np.int8)
    pack_dict["oof_venue"] = E4["venue"].to_numpy(dtype="U8")
    pack_dict["oof_has_abs"] = np.array([ha_map[int(pid)] for pid in ids_a], dtype=np.int8)
    pack_dict["oof_v2_pb"] = v2_pb_oof.astype(np.float64)
    pack_dict["oof_v2_eg"] = v2_eg_oof.astype(np.float64)
    pack_dict["oof_v3_pb"] = v3_pb_oof.astype(np.float64)
    pack_dict["oof_v3_eg"] = v3_eg_oof.astype(np.float64)

    out_npz = INTERIM / "exp010_tabpfn_pack.npz"
    np.savez_compressed(out_npz, **pack_dict)
    meta_info = {
        "n_feat_all": len(feat_names_a),
        "n_feat_noq10": int(noq10_mask.sum()),
        "n_meta": len(meta_names),
        "n_oof_rows": len(y_oof),
        "n_full_meta_tr": len(Xb_full_tr),
        "n_test_rows": len(te_ids),
        "feat_names_a": feat_names_a,
        "feat_names_b": meta_names,
    }
    meta_json = INTERIM / "exp010_meta_info.json"
    meta_json.write_text(json.dumps(meta_info, indent=2), encoding="utf-8")

    # Stage & bundle zip cleanly with POSIX '/' paths and zero .pkl files
    stage_dir = INTERIM / "_exp010_stage"
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    (stage_dir / "data" / "interim").mkdir(parents=True)
    (stage_dir / "scripts").mkdir(parents=True)
    (stage_dir / "tools").mkdir(parents=True)

    shutil.copy2(out_npz, stage_dir / "data" / "interim" / out_npz.name)
    shutil.copy2(meta_json, stage_dir / "data" / "interim" / meta_json.name)
    (stage_dir / "scripts" / "__init__.py").write_text("", encoding="utf-8")
    shutil.copy2(ROOT / "tools" / "score.py", stage_dir / "tools" / "score.py")
    k_script = ROOT / "scripts" / "kaggle_train_tabpfn.py"
    if k_script.exists():
        shutil.copy2(k_script, stage_dir / "scripts" / k_script.name)

    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fp in sorted(stage_dir.rglob("*")):
            if fp.is_file():
                rel = fp.relative_to(stage_dir).as_posix()
                assert not rel.endswith(".pkl"), f"Forbidden .pkl in Kaggle zip: {rel}"
                zf.write(fp, arcname=rel)
    shutil.rmtree(stage_dir)

    mb = ZIP_PATH.stat().st_size / (1024 * 1024)
    print(f"\n[DONE] Packed {out_npz.name} + {ZIP_PATH.name} ({mb:.2f} MB) in {time.time() - t0:.1f}s")
    print(f"Branch A cols: feat_all={len(feat_names_a)}, feat_noq10={int(noq10_mask.sum())} | Branch B cols: meta={len(meta_names)}")
    return 0


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        raise SystemExit(main())
