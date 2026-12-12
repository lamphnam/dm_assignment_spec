"""Step 1 (EXP-020): Zero-Leakage 15-Fold Modeling on 7 Giant 4B-8B Retrieval Embeddings.

    .venv-gpu\\Scripts\\python.exe -m research.exp020_llm_emb_cv [--force]

Models trained strictly inside each outer train fold (`folds(tr, seed)` / full `tr` for Test),
using Verified Test-Alignment Importance Weighting (`iclp=0.35`, `kr>=2024=0.50`) and 0% S2-TLDR:
  1. exp020_llm8b_sem_lr     : Pure-Semantic 4B-8B ([Q8_sem, EM_sem, BG_sem, Q4_sem] + venue + abs)
                               -> 4-head ordinal LogReg(C=0.6, IW) + 15% logit cosine-kNN(25)
  2. exp020_llm8b_joint_lr   : Joint-Context 4B-8B ([Q8_jnt, EM_jnt, Q4_jnt] + venue + abs)
                               -> 4-head ordinal LogReg(C=0.6, IW) + 15% logit cosine-kNN(25)
  3. exp020_llm8b_mlp        : Non-linear Residual MLP on full L2([Q8_sem, EM_sem, BG_sem, Q8_jnt, EM_jnt])
                               + venue + abs -> 3-seed bagged IW ordinal BCE + gain-weighted RankNet
  4. exp020_embed_q10_8b_iw  : Clean 0%-TLDR upgrade to eq13 (TF-IDF(title) + OHE + authors + 0.25*Q10
                               + 4B-8B multi-view blocks -> Multi+Bin LogReg(C=0.35, IW))
  5. exp020_llm8b_abs1_spec  : Dedicated `has_abs=1`-ONLY Pure-Semantic 4B-8B LogReg(C=0.5, IW) + 15% kNN(25)
                               predicting all Val & Test rows.
"""
from __future__ import annotations

import argparse
import math
import time
import warnings

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from research.exp008_llm_emb_cv import (
    INTERIM,
    _emb_knn_probs,
    _eval_split_auc,
    _l2_norm,
    load_aligned_emb,
    save_oof_and_test,
)
from research.exp012b_iw_calib_ablation import _importance_weights
from research.exp016_audit_local import _eval_nokr24_t, _eval_qr_t
from research.finetune_cv import OUT, logit
from scripts.blend_exp007_local import to_priority_notie
from scripts.build_exp011_submission import _align_test_dict
from scripts.build_exp016_submission import _eval_testw_nokr24_t
from src.data import load_all
from src.features_q10 import Q10FeatureExtractor, StaticMetaIndex
from src.models import GAIN, _identity
from src.validation import SEEDS, folds, scored_mask

warnings.filterwarnings("ignore", category=UserWarning)

LOSS_WEIGHTS = (1.5, 1.0, 1.0, 1.0)


def fit_predict_emb_sem_iw(
    emb_blocks: list[np.ndarray],
    id_to_pos: dict[int, int],
    has_abs_all: np.ndarray,
    f_df: pd.DataFrame,
    v_df: pd.DataFrame,
    seed: int,
    C: float = 0.6,
    abs1_only: bool = False,
) -> np.ndarray:
    """Zero-leakage 4-head ordinal LogReg (with IW) on L2-normed 4B-8B blocks + 15% logit kNN(25)."""
    fit_df = f_df[np.array([has_abs_all[id_to_pos[int(i)]] == 1.0 for i in f_df["id"]], dtype=bool)] if abs1_only else f_df
    tr_pos = np.array([id_to_pos[int(i)] for i in fit_df["id"]], dtype=np.int32)
    va_pos = np.array([id_to_pos[int(i)] for i in v_df["id"]], dtype=np.int32)
    ytr = fit_df["label"].to_numpy(int)
    sw = _importance_weights(fit_df)

    ohe = OneHotEncoder(handle_unknown="ignore").fit(fit_df[["venue"]].astype(str))
    v_tr = ohe.transform(fit_df[["venue"]].astype(str)).toarray().astype(np.float32)
    v_va = ohe.transform(v_df[["venue"]].astype(str)).toarray().astype(np.float32)

    E_tr_cat = _l2_norm(np.hstack([blk[tr_pos] for blk in emb_blocks]))
    E_va_cat = _l2_norm(np.hstack([blk[va_pos] for blk in emb_blocks]))

    if abs1_only:
        X_tr = np.hstack([E_tr_cat, 0.35 * v_tr])
        X_va = np.hstack([E_va_cat, 0.35 * v_va])
    else:
        X_tr = np.hstack([E_tr_cat, 0.35 * v_tr, 0.25 * has_abs_all[tr_pos, None]])
        X_va = np.hstack([E_va_cat, 0.35 * v_va, 0.25 * has_abs_all[va_pos, None]])

    qs_lr = np.zeros((len(v_df), 4), dtype=np.float64)
    for j, thr in enumerate((2, 3, 4, 5)):
        clf = LogisticRegression(C=C, max_iter=1500, random_state=seed + j).fit(
            X_tr, (ytr >= thr).astype(int), sample_weight=sw
        )
        qs_lr[:, j] = clf.predict_proba(X_va)[:, 1]

    knn_qs = [_emb_knn_probs(blk[tr_pos], ytr, blk[va_pos], k=25) for blk in emb_blocks]
    qs_knn = np.clip(np.mean(knn_qs, axis=0), 1e-5, 1.0 - 1e-5)
    z = 0.85 * logit(np.clip(qs_lr, 1e-6, 1.0 - 1e-6)) + 0.15 * logit(qs_knn)
    return 1.0 / (1.0 + np.exp(-z))


class _ResidualMLPHead(nn.Module):
    """Non-linear 2-layer residual MLP for concatenated 4B-8B retrieval representations."""

    def __init__(self, in_dim: int) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(in_dim, 192),
            nn.LayerNorm(192),
            nn.GELU(),
            nn.Dropout(0.35),
        )
        self.res = nn.Sequential(
            nn.Linear(192, 192),
            nn.LayerNorm(192),
            nn.GELU(),
            nn.Dropout(0.30),
        )
        self.mid = nn.Sequential(
            nn.Linear(192, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(0.25),
        )
        self.head = nn.Linear(64, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.proj(x)
        h = h + 0.5 * self.res(h)
        return self.head(self.mid(h))


def fit_predict_emb_mlp_iw(
    emb_blocks: list[np.ndarray],
    id_to_pos: dict[int, int],
    has_abs_all: np.ndarray,
    f_df: pd.DataFrame,
    v_df: pd.DataFrame,
    seed: int,
) -> np.ndarray:
    """Zero-leakage 3-seed bagged PyTorch Residual MLP with IW ordinal BCE + gain-weighted RankNet."""
    tr_pos = np.array([id_to_pos[int(i)] for i in f_df["id"]], dtype=np.int32)
    va_pos = np.array([id_to_pos[int(i)] for i in v_df["id"]], dtype=np.int32)
    ytr = f_df["label"].to_numpy(int)
    sw = _importance_weights(f_df)

    ohe = OneHotEncoder(handle_unknown="ignore").fit(f_df[["venue"]].astype(str))
    v_tr = ohe.transform(f_df[["venue"]].astype(str)).toarray().astype(np.float32)
    v_va = ohe.transform(v_df[["venue"]].astype(str)).toarray().astype(np.float32)

    E_tr_cat = _l2_norm(np.hstack([blk[tr_pos] for blk in emb_blocks]))
    E_va_cat = _l2_norm(np.hstack([blk[va_pos] for blk in emb_blocks]))
    X_tr = np.hstack([E_tr_cat, 0.35 * v_tr, 0.25 * has_abs_all[tr_pos, None]]).astype(np.float32)
    X_va = np.hstack([E_va_cat, 0.35 * v_va, 0.25 * has_abs_all[va_pos, None]]).astype(np.float32)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    x_tr_t = torch.from_numpy(X_tr).to(device)
    x_va_t = torch.from_numpy(X_va).to(device)
    qt_t = torch.from_numpy(np.column_stack([(ytr >= thr).astype(np.float32) for thr in (2, 3, 4, 5)])).to(device)
    sw_t = torch.from_numpy(sw.astype(np.float32)).to(device)
    hy_t = torch.from_numpy(ytr.astype(np.int64)).to(device)
    lw_t = torch.tensor(LOSS_WEIGHTS, dtype=torch.float32, device=device)

    n_tr = len(X_tr)
    bs = 128
    epochs = 28
    preds_bag = []

    for sub in range(3):
        s_eff = seed * 10 + sub
        torch.manual_seed(s_eff)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(s_eff)
        rng = np.random.default_rng(s_eff)

        model = _ResidualMLPHead(X_tr.shape[1]).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=2e-2)
        total_steps = epochs * math.ceil(n_tr / bs)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, total_steps), eta_min=1e-5)

        model.train()
        for _ep in range(epochs):
            perm = rng.permutation(n_tr)
            for s in range(0, n_tr, bs):
                bi = torch.as_tensor(perm[s : s + bs], dtype=torch.long, device=device)
                logits = model(x_tr_t[bi])
                loss_mat = F.binary_cross_entropy_with_logits(logits, qt_t[bi], reduction="none") * lw_t
                l_ord = (loss_mat.mean(dim=1) * sw_t[bi]).sum() / sw_t[bi].sum().clamp(min=1e-6)

                yh = hy_t[bi]
                swh = sw_t[bi]
                mask_p = (yh[:, None] - yh[None, :]) > 0
                if mask_p.any():
                    eg_h = torch.sigmoid(logits).mean(dim=-1)
                    pair_gain = (yh[:, None] - yh[None, :]).float() / 4.0
                    wp = (torch.sqrt(swh[:, None] * swh[None, :]) * pair_gain)[mask_p]
                    l_pair = F.softplus(-6.0 * (eg_h[:, None] - eg_h[None, :]))[mask_p]
                    l_rank = (l_pair * wp).sum() / wp.sum().clamp(min=1e-6)
                else:
                    l_rank = logits.new_zeros(())

                loss = l_ord + 0.30 * l_rank
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sch.step()

        model.eval()
        with torch.inference_mode():
            q_sub = torch.sigmoid(model(x_va_t)).cpu().numpy()
        preds_bag.append(q_sub)
        del model, opt, sch

    return np.mean(preds_bag, axis=0)


def fit_predict_embed_q10_8b_iw(
    f_df: pd.DataFrame,
    v_df: pd.DataFrame,
    Xtr_q10: np.ndarray,
    Xva_q10: np.ndarray,
    llm_tr: np.ndarray,
    llm_va: np.ndarray,
    seed: int,
    C: float = 0.35,
) -> tuple[np.ndarray, np.ndarray]:
    """Clean 0%-TLDR upgrade to eq13 with Title TF-IDF + OHE + Authors + 0.25*Q10 + 4B-8B dense + IW."""
    word = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, strip_accents="unicode").fit(f_df["title"])
    char = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True, strip_accents="unicode", max_features=30000
    ).fit(f_df["title"])
    cat = OneHotEncoder(handle_unknown="ignore").fit(f_df[["venue", "year"]].astype(str))
    auth = CountVectorizer(analyzer=_identity, binary=True, min_df=2).fit(f_df["authors"])

    sc = StandardScaler().fit(Xtr_q10)
    Xtr_s = sparse.hstack([
        word.transform(f_df["title"]),
        char.transform(f_df["title"]),
        cat.transform(f_df[["venue", "year"]].astype(str)),
        auth.transform(f_df["authors"]),
        sparse.csr_matrix(0.25 * sc.transform(Xtr_q10)),
        sparse.csr_matrix(llm_tr),
    ]).tocsr()
    Xva_s = sparse.hstack([
        word.transform(v_df["title"]),
        char.transform(v_df["title"]),
        cat.transform(v_df[["venue", "year"]].astype(str)),
        auth.transform(v_df["authors"]),
        sparse.csr_matrix(0.25 * sc.transform(Xva_q10)),
        sparse.csr_matrix(llm_va),
    ]).tocsr()

    ytr = f_df["label"].to_numpy(int)
    sw = _importance_weights(f_df)
    multi = LogisticRegression(C=C, max_iter=3000, random_state=seed).fit(Xtr_s, ytr, sample_weight=sw)
    bin_m = LogisticRegression(C=C, max_iter=3000, random_state=seed).fit(Xtr_s, ytr > 1, sample_weight=sw)
    P = multi.predict_proba(Xva_s)
    full = np.zeros((len(v_df), 5), dtype=np.float64)
    for j, c in enumerate(multi.classes_):
        full[:, c - 1] = P[:, j]
    return full @ GAIN, bin_m.predict_proba(Xva_s)[:, 1]


def _append_q_rows(buckets: list[pd.DataFrame], seed: int, k: int, v_df: pd.DataFrame, q_val: np.ndarray) -> None:
    buckets.append(
        pd.DataFrame({
            "seed": seed,
            "fold": k,
            "id": v_df["id"].to_numpy(int),
            "label": v_df["label"].to_numpy(int),
            "venue": v_df["venue"].to_numpy(),
            "pb": q_val[:, 0],
            "eg": q_val.mean(axis=1),
            "q2": q_val[:, 0],
            "q3": q_val[:, 1],
            "q4": q_val[:, 2],
            "q5": q_val[:, 3],
        })
    )


def main(force: bool = False) -> int:
    t0 = time.time()
    tr, te = load_all(check=True)
    all_meta = pd.concat(
        [tr[["id", "venue", "year", "title", "authors", "doi"]], te[["id", "venue", "year", "title", "authors", "doi"]]],
        ignore_index=True,
    )
    all_ids = all_meta["id"].to_numpy(np.int64)
    te_ids = te["id"].to_numpy(np.int64)
    id_to_pos = {int(pid): i for i, pid in enumerate(all_ids)}

    df20 = pd.read_csv(INTERIM / "exp020_texts.csv")
    ha_map = dict(zip(df20["id"].to_numpy(int), df20["has_abs"].to_numpy(int)))
    has_abs_all = np.array([ha_map[int(pid)] for pid in all_ids], dtype=np.float32)

    E_q8_sem = load_aligned_emb(INTERIM / "emb20_qwen3_8b_sem.npz", all_ids)
    E_q8_jnt = load_aligned_emb(INTERIM / "emb20_qwen3_8b_joint.npz", all_ids)
    E_em_sem = load_aligned_emb(INTERIM / "emb20_e5_mistral_7b_sem.npz", all_ids)
    E_em_jnt = load_aligned_emb(INTERIM / "emb20_e5_mistral_7b_joint.npz", all_ids)
    E_bg_sem = load_aligned_emb(INTERIM / "emb20_bge_en_icl_7b_sem.npz", all_ids)
    E_q4_sem = load_aligned_emb(INTERIM / "emb20_qwen3_4b_sem.npz", all_ids)
    E_q4_jnt = load_aligned_emb(INTERIM / "emb20_qwen3_4b_joint.npz", all_ids)
    print(f"Loaded all 7 4B-8B embeddings in {time.time() - t0:.1f}s", flush=True)

    sem_blocks = [E_q8_sem, E_em_sem, E_bg_sem, E_q4_sem]
    jnt_blocks = [E_q8_jnt, E_em_jnt, E_q4_jnt]
    mlp_blocks = [E_q8_sem, E_em_sem, E_bg_sem, E_q8_jnt, E_em_jnt]
    llm_q10_all = np.hstack([
        0.8 * E_q8_jnt,
        0.7 * E_em_jnt,
        0.6 * E_q8_sem,
        0.5 * E_em_sem,
        0.5 * E_bg_sem,
        0.4 * E_q4_sem,
    ]).astype(np.float32)

    specs = [
        ("exp020_llm8b_sem_lr", "sem_lr"),
        ("exp020_llm8b_joint_lr", "joint_lr"),
        ("exp020_llm8b_mlp", "mlp"),
        ("exp020_embed_q10_8b_iw", "q10_8b"),
        ("exp020_llm8b_abs1_spec", "abs1_spec"),
    ]
    need_any = force or any(
        not (OUT / f"{nm}_oof.pkl").is_file() or not (OUT / f"test_pred_{nm}.npz").is_file()
        for nm, _ in specs
    )

    loaded_oofs: dict[str, pd.DataFrame] = {}
    if need_any:
        s_idx = StaticMetaIndex.build(all_meta)
        buckets: dict[str, list[pd.DataFrame]] = {nm: [] for nm, _ in specs}
        run_flags = {
            nm: force or (not (OUT / f"{nm}_oof.pkl").is_file()) or (not (OUT / f"test_pred_{nm}.npz").is_file())
            for nm, _ in specs
        }

        for seed in SEEDS:
            ts0 = time.time()
            for k, (ia, iv) in enumerate(folds(tr, seed)):
                f_df = tr.iloc[ia]
                v_df = tr.iloc[iv]
                v_df = v_df[scored_mask(v_df)]

                if run_flags["exp020_llm8b_sem_lr"]:
                    q_sem = fit_predict_emb_sem_iw(sem_blocks, id_to_pos, has_abs_all, f_df, v_df, seed, C=0.6, abs1_only=False)
                    _append_q_rows(buckets["exp020_llm8b_sem_lr"], seed, k, v_df, q_sem)

                if run_flags["exp020_llm8b_joint_lr"]:
                    q_jnt = fit_predict_emb_sem_iw(jnt_blocks, id_to_pos, has_abs_all, f_df, v_df, seed, C=0.6, abs1_only=False)
                    _append_q_rows(buckets["exp020_llm8b_joint_lr"], seed, k, v_df, q_jnt)

                if run_flags["exp020_llm8b_mlp"]:
                    q_mlp = fit_predict_emb_mlp_iw(mlp_blocks, id_to_pos, has_abs_all, f_df, v_df, seed)
                    _append_q_rows(buckets["exp020_llm8b_mlp"], seed, k, v_df, q_mlp)

                if run_flags["exp020_embed_q10_8b_iw"]:
                    ext = Q10FeatureExtractor(s_idx).fit(f_df)
                    Xtr_q = ext.transform(f_df, loo=True).to_numpy(np.float32)
                    Xva_q = ext.transform(v_df, loo=False).to_numpy(np.float32)
                    tr_p = np.array([id_to_pos[int(i)] for i in f_df["id"]], dtype=np.int32)
                    va_p = np.array([id_to_pos[int(i)] for i in v_df["id"]], dtype=np.int32)
                    eg_q, pb_q = fit_predict_embed_q10_8b_iw(
                        f_df, v_df, Xtr_q, Xva_q, llm_q10_all[tr_p], llm_q10_all[va_p], seed=seed, C=0.35
                    )
                    buckets["exp020_embed_q10_8b_iw"].append(
                        pd.DataFrame({
                            "seed": seed, "fold": k, "id": v_df["id"].to_numpy(int),
                            "label": v_df["label"].to_numpy(int), "venue": v_df["venue"].to_numpy(),
                            "pb": pb_q, "eg": eg_q,
                        })
                    )

                if run_flags["exp020_llm8b_abs1_spec"]:
                    q_a1 = fit_predict_emb_sem_iw(sem_blocks, id_to_pos, has_abs_all, f_df, v_df, seed, C=0.5, abs1_only=True)
                    _append_q_rows(buckets["exp020_llm8b_abs1_spec"], seed, k, v_df, q_a1)

            print(f"[SEED {seed} DONE] elapsed={time.time() - ts0:.1f}s", flush=True)

        # Full-train fit -> Test predictions
        if run_flags["exp020_llm8b_sem_lr"]:
            q_te = np.mean([fit_predict_emb_sem_iw(sem_blocks, id_to_pos, has_abs_all, tr, te, s, C=0.6, abs1_only=False) for s in SEEDS], axis=0)
            loaded_oofs["exp020_llm8b_sem_lr"] = save_oof_and_test("exp020_llm8b_sem_lr", buckets["exp020_llm8b_sem_lr"], te, q_te[:, 0], q_te.mean(axis=1), q_te)

        if run_flags["exp020_llm8b_joint_lr"]:
            q_te = np.mean([fit_predict_emb_sem_iw(jnt_blocks, id_to_pos, has_abs_all, tr, te, s, C=0.6, abs1_only=False) for s in SEEDS], axis=0)
            loaded_oofs["exp020_llm8b_joint_lr"] = save_oof_and_test("exp020_llm8b_joint_lr", buckets["exp020_llm8b_joint_lr"], te, q_te[:, 0], q_te.mean(axis=1), q_te)

        if run_flags["exp020_llm8b_mlp"]:
            q_te = np.mean([fit_predict_emb_mlp_iw(mlp_blocks, id_to_pos, has_abs_all, tr, te, s) for s in SEEDS], axis=0)
            loaded_oofs["exp020_llm8b_mlp"] = save_oof_and_test("exp020_llm8b_mlp", buckets["exp020_llm8b_mlp"], te, q_te[:, 0], q_te.mean(axis=1), q_te)

        if run_flags["exp020_embed_q10_8b_iw"]:
            ext_f = Q10FeatureExtractor(s_idx).fit(tr)
            Xtr_f = ext_f.transform(tr, loo=True).to_numpy(np.float32)
            Xte_f = ext_f.transform(te, loo=False).to_numpy(np.float32)
            tr_pf = np.array([id_to_pos[int(i)] for i in tr["id"]], dtype=np.int32)
            te_pf = np.array([id_to_pos[int(i)] for i in te["id"]], dtype=np.int32)
            eg_te, pb_te = fit_predict_embed_q10_8b_iw(
                tr, te, Xtr_f, Xte_f, llm_q10_all[tr_pf], llm_q10_all[te_pf], seed=0, C=0.35
            )
            loaded_oofs["exp020_embed_q10_8b_iw"] = save_oof_and_test(
                "exp020_embed_q10_8b_iw", buckets["exp020_embed_q10_8b_iw"], te, pb_te, eg_te, None
            )

        if run_flags["exp020_llm8b_abs1_spec"]:
            q_te = np.mean([fit_predict_emb_sem_iw(sem_blocks, id_to_pos, has_abs_all, tr, te, s, C=0.5, abs1_only=True) for s in SEEDS], axis=0)
            loaded_oofs["exp020_llm8b_abs1_spec"] = save_oof_and_test("exp020_llm8b_abs1_spec", buckets["exp020_llm8b_abs1_spec"], te, q_te[:, 0], q_te.mean(axis=1), q_te)

    # Report standalone metrics + eq13 comparison
    tr_yr_map = dict(zip(tr["id"].to_numpy(int), tr["year"].to_numpy(int)))
    tr_ven_map = dict(zip(tr["id"].to_numpy(int), tr["venue"].astype(str).to_numpy()))
    te_ha = np.array([ha_map[int(i)] == 1 for i in te_ids], dtype=bool)

    print("\n=== STAGE 0 LOCAL 15-FOLD 4B-8B MODEL SUMMARY vs eq13 ===", flush=True)
    eval_names = [nm for nm, _ in specs] + ["exp013_embed_q10_s2_v2_iw"]
    for nm in eval_names:
        df_o = loaded_oofs[nm] if nm in loaded_oofs else pd.read_pickle(OUT / f"{nm}_oof.pkl")
        td = _align_test_dict(dict(np.load(OUT / f"test_pred_{nm}.npz")), te_ids, nm)
        idf = df_o.index.to_frame(index=False)
        sa, fa, ia = idf["seed"].to_numpy(int), idf["fold"].to_numpy(int), idf["id"].to_numpy(int)
        ya = df_o["label"].to_numpy(int)
        yb = (ya > 1).astype(int)
        va = df_o["venue"].astype(str).to_numpy()
        pb = df_o["pb"].to_numpy(float)
        eg = df_o["eg"].to_numpy(float)
        pbt = np.asarray(td["pb"], float)
        ha = np.array([ha_map[int(i)] == 1 for i in ia], dtype=bool)
        nokr24 = np.array([not (tr_ven_map[int(i)] == "kr" and tr_yr_map[int(i)] >= 2024) for i in ia], dtype=bool)

        aucs = _eval_split_auc(df_o, ha_map)
        n24a = float(roc_auc_score(yb[nokr24], pb[nokr24]))
        h55, _, _, _ = _eval_qr_t(pb, eg, sa, fa, ia, ya, 0.55)
        h54, _, _, _ = _eval_qr_t(pb, eg, sa, fa, ia, ya, 0.54)
        twn = _eval_testw_nokr24_t(ia, ya, sa, fa, va, nokr24, pb, eg, 0.54)
        oa1, oa0 = float(pb[ha].mean()), float(pb[~ha].mean())
        ta1, ta0 = float(pbt[te_ha].mean()), float(pbt[~te_ha].mean())
        print(
            f"  {nm:24s} | AUC={aucs['all']:.4f} N24A={n24a:.4f} (a1={aucs['has_abs_1']:.4f} a0={aucs['has_abs_0']:.4f} "
            f"lics={aucs['lics']:.4f} cav={aucs['cav']:.4f}) | T55={h55:.5f} T54={h54:.5f} TWN54={twn:.5f} "
            f"| pb(a1/a0) oof={oa1:.3f}/{oa0:.3f} te={ta1:.3f}/{ta0:.3f}",
            flush=True,
        )

    print(f"\nCompleted in {time.time() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    with threadpool_limits(limits=1):
        raise SystemExit(main(force=a.force))
