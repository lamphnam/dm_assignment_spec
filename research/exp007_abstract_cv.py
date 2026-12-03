"""Step 3 (EXP-007): Dedicated Pure-Semantic Abstract + OpenAlex Topics Embeddings & Fine-Tuned SPECTER2.

    .venv-gpu\\Scripts\\python.exe -m research.exp007_abstract_cv

Branch 3A (`exp007_abs_emb`):
  - Frozen FP16 encodings (`max_len=384`) of `title [SEP] topics. abstract` (specter2, scincl)
    and query-prefixed `bge_large`, cached to `data/interim/emb_oa_*.npz`.
  - 15-fold 4-head ordinal L2 LogisticRegression(C=0.5) + cosine kNN(k=25).
Branch 3B (`exp007_ft_abs_specter2`, gated after Seed 0):
  - Fine-tuned `allenai/specter2_base` 4-head cosine ordinal (`scale=20.0`, `LOSS_WEIGHTS=(1.5,1,1,1)`,
    `lr=2e-5`, `head_lr=1e-3`, `epochs=4`, `max_len=320`, `bs=8`, `accum=4`, `grad_ckpt`, `fp16+GradScaler`).
  - Zero Q-10/id features in Step 3 so this branch stays 100% orthogonal for Private LB hedging.
"""
from __future__ import annotations

import gc
import json
import math
import os
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from research.ens_compare import compare, exp004, restrict
from research.exp005_ensemble import build_compact_q10
from research.finetune_cv import OUT, logit
from scripts.blend_exp006_local import discover_ctx_models
from src.data import ROOT, load_all
from src.embeddings import CACHE, MODELS
from src.features_openalex import format_topics_text, load_oa_records
from src.finetune_ordinal import LOSS_WEIGHTS, _mean_pool
from src.validation import SEEDS, folds, scored_mask

ABS_EMB_MODELS = ("specter2", "scincl", "bge_large")


def _free_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def build_abstract_texts(all_meta: pd.DataFrame, oa_map: dict[int, dict]) -> tuple[dict[int, str], dict[int, str], np.ndarray]:
    """Build pure-semantic texts (no Q-10 neighbor context) for scientific encoders and BGE."""
    sci_texts: dict[int, str] = {}
    bge_texts: dict[int, str] = {}
    has_abs = np.zeros(len(all_meta), dtype=np.float32)

    for i, r in enumerate(all_meta.itertuples(index=False)):
        pid = int(r.id)
        rec = oa_map.get(pid) or {}
        title = str(r.title)
        venue = str(r.venue)
        year = int(r.year)
        topics_str = format_topics_text(rec, max_topics=3, max_kw=5) or f"{venue} {year}"
        abs_txt = str(rec.get("abstract") or "").strip()
        if abs_txt:
            has_abs[i] = 1.0
            sci_texts[pid] = f"{title} [SEP] {topics_str}. {abs_txt}"
            bge_texts[pid] = f"Represent this paper for relevance ranking: {venue} {year}. {title}. Topics: {topics_str}. Abstract: {abs_txt[:1200]}"
        else:
            sci_texts[pid] = f"{title} [SEP] {topics_str}. {venue} {year}"
            bge_texts[pid] = f"Represent this paper for relevance ranking: {venue} {year}. {title}. Topics: {topics_str}."
    return sci_texts, bge_texts, has_abs


def encode_abstract_cache(all_meta: pd.DataFrame, text_map: dict[int, str], key: str) -> np.ndarray:
    """Encode all 3,090 papers once with SentenceTransformer (FP16 on CUDA, max_seq_length=384) and cache."""
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"emb_oa_{key}.npz"
    if path.exists():
        z = np.load(path)
        lookup = dict(zip(z["ids"].tolist(), range(len(z["ids"]))))
        if all(int(i) in lookup for i in all_meta["id"]):
            return z["emb"][[lookup[int(i)] for i in all_meta["id"]]].astype(np.float32)

    from sentence_transformers import SentenceTransformer

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    dtype = torch.float16 if dev == "cuda" else torch.float32
    print(f"[abs_emb:{key}] loading {MODELS[key]} ({dtype}, {dev})...", flush=True)
    model = SentenceTransformer(MODELS[key], device=dev, model_kwargs={"torch_dtype": dtype})
    model.max_seq_length = 384
    texts = [text_map[int(i)] for i in all_meta["id"]]
    bs = 32
    parts = []
    with torch.no_grad():
        for s in range(0, len(texts), bs):
            emb = model.encode(
                texts[s : s + bs],
                batch_size=bs,
                normalize_embeddings=True,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
            parts.append(emb)
            if (s // bs) % 25 == 0 or s + bs >= len(texts):
                print(f"[abs_emb:{key}] {min(s + bs, len(texts))}/{len(texts)} ({time.time() - t0:.1f}s)", flush=True)
    full = np.vstack(parts).astype(np.float32)
    np.savez(path, ids=all_meta["id"].to_numpy(np.int64), emb=full)
    del model
    _free_gpu()
    print(f"[abs_emb:{key}] cached -> {path.name} in {time.time() - t0:.1f}s", flush=True)
    return full


def _emb_knn_feats(E_fit: np.ndarray, y_fit: np.ndarray, E_tgt: np.ndarray, k: int = 25) -> np.ndarray:
    S = np.maximum(E_tgt @ E_fit.T, 0.0)
    kk = min(k, E_fit.shape[0])
    idx = np.argpartition(-S, kk - 1, axis=1)[:, :kk]
    sims = np.take_along_axis(S, idx, 1)
    w = sims ** 2
    w_sum = w.sum(axis=1, keepdims=True) + 1e-6
    prior = np.array([(y_fit >= thr).mean() for thr in (2, 3, 4, 5)], dtype=np.float32)
    Q_fit = np.column_stack([(y_fit >= thr).astype(np.float32) for thr in (2, 3, 4, 5)])
    q_knn = (np.einsum("ij,ijc->ic", w, Q_fit[idx]) + 2.0 * prior[None, :]) / (w_sum + 2.0)
    return np.column_stack([q_knn, sims.mean(axis=1), sims.max(axis=1)]).astype(np.float32)


def fit_predict_abs_emb_split(
    embs: dict[str, np.ndarray],
    id_to_pos: dict[int, int],
    has_abs_all: np.ndarray,
    f_df: pd.DataFrame,
    v_df: pd.DataFrame,
    seed: int,
) -> np.ndarray:
    """Fit 4-head ordinal LogReg(C=0.5) on concatenated L2 embeddings + venue/has_abs, blended with kNN(25)."""
    tr_pos = np.array([id_to_pos[int(i)] for i in f_df["id"]], dtype=np.int32)
    va_pos = np.array([id_to_pos[int(i)] for i in v_df["id"]], dtype=np.int32)
    ytr = f_df["label"].to_numpy(int)

    ohe = OneHotEncoder(handle_unknown="ignore").fit(f_df[["venue"]].astype(str))
    v_tr = ohe.transform(f_df[["venue"]].astype(str)).toarray().astype(np.float32)
    v_va = ohe.transform(v_df[["venue"]].astype(str)).toarray().astype(np.float32)

    E_tr_cat = np.hstack([embs[k][tr_pos] for k in ABS_EMB_MODELS])
    E_va_cat = np.hstack([embs[k][va_pos] for k in ABS_EMB_MODELS])
    E_tr_cat /= np.maximum(np.linalg.norm(E_tr_cat, axis=1, keepdims=True), 1e-9)
    E_va_cat /= np.maximum(np.linalg.norm(E_va_cat, axis=1, keepdims=True), 1e-9)

    X_tr = np.hstack([E_tr_cat, 0.35 * v_tr, 0.25 * has_abs_all[tr_pos, None]])
    X_va = np.hstack([E_va_cat, 0.35 * v_va, 0.25 * has_abs_all[va_pos, None]])

    qs_lr = np.zeros((len(v_df), 4), dtype=np.float64)
    for j, thr in enumerate((2, 3, 4, 5)):
        clf = LogisticRegression(C=0.5, max_iter=1500, random_state=seed + j).fit(X_tr, (ytr >= thr).astype(int))
        qs_lr[:, j] = clf.predict_proba(X_va)[:, 1]

    # Multi-embedding kNN(k=25) average over the 3 abstract encoders (direct unweighted similarity vote)
    knn_qs = []
    for kname in ABS_EMB_MODELS:
        kf = _emb_knn_feats(embs[kname][tr_pos], ytr, embs[kname][va_pos], k=25)
        knn_qs.append(kf[:, :4])
    qs_knn = np.clip(np.mean(knn_qs, axis=0), 1e-5, 1.0 - 1e-5)

    # 85% ordinal LogReg + 15% cosine kNN in logit space
    z = 0.85 * logit(np.clip(qs_lr, 1e-6, 1.0 - 1e-6)) + 0.15 * logit(qs_knn)
    return 1.0 / (1.0 + np.exp(-z))


class AbstractOrdinalSpecter2:
    """Fine-tuned `allenai/specter2_base` 4-head cosine ordinal encoder (4 GB VRAM safe: fp16 + grad_ckpt)."""

    def __init__(
        self,
        epochs: int = 4,
        bs: int = 8,
        accum: int = 4,
        max_len: int = 320,
        lr: float = 2e-5,
        head_lr: float = 1e-3,
        scale: float = 20.0,
        seed: int = 0,
    ):
        self.epochs = epochs
        self.bs = bs
        self.accum = accum
        self.max_len = max_len
        self.lr = lr
        self.head_lr = head_lr
        self.scale = scale
        self.seed = seed

    def fit(self, df: pd.DataFrame, text_map: dict[int, str]) -> "AbstractOrdinalSpecter2":
        from transformers import AutoModel, AutoTokenizer

        dev = "cuda" if torch.cuda.is_available() else "cpu"
        torch.manual_seed(self.seed)
        torch.use_deterministic_algorithms(False)  # gradient_checkpointing + fp16 Scaler safe
        model_name = MODELS["specter2"]
        tok = AutoTokenizer.from_pretrained(model_name)
        enc = AutoModel.from_pretrained(model_name, dtype=torch.float32).to(dev)
        if hasattr(enc, "gradient_checkpointing_enable"):
            try:
                enc.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            except TypeError:
                enc.gradient_checkpointing_enable()
        head = torch.nn.Linear(enc.config.hidden_size, 4).to(dev)

        opt = torch.optim.AdamW(
            [{"params": enc.parameters(), "lr": self.lr}, {"params": head.parameters(), "lr": self.head_lr}],
            lr=self.lr,
            weight_decay=0.01,
        )
        y = df["label"].to_numpy(int)
        total_opt_steps = self.epochs * math.ceil(math.ceil(len(y) / self.bs) / self.accum)
        warm = max(1, int(total_opt_steps * 0.1))
        sch = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: min((s + 1) / warm, max(0.0, (total_opt_steps - s) / max(1, total_opt_steps - warm)))
        )

        train_texts = [text_map[int(i)] for i in df["id"]]
        targets_np = np.column_stack([(y >= thr).astype(np.float32) for thr in (2, 3, 4, 5)])
        yt = torch.from_numpy(targets_np).to(dev)
        lw = torch.tensor(LOSS_WEIGHTS, dtype=torch.float32, device=dev)
        scaler = torch.amp.GradScaler("cuda", enabled=(dev == "cuda"))

        rng = np.random.default_rng(self.seed)
        enc.train()
        head.train()
        opt.zero_grad(set_to_none=True)

        for _ in range(self.epochs):
            order = rng.permutation(len(y))
            n_batches = math.ceil(len(y) / self.bs)
            for b_idx in range(n_batches):
                bi = order[b_idx * self.bs : (b_idx + 1) * self.bs]
                inp = tok(
                    [train_texts[i] for i in bi],
                    padding=True,
                    truncation=True,
                    max_length=self.max_len,
                    return_tensors="pt",
                )
                inp = {k: v.to(dev) for k, v in inp.items()}
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(dev == "cuda")):
                    out_enc = enc(**inp)
                    pooled = _mean_pool(out_enc.last_hidden_state, inp["attention_mask"]).float()
                    emb = torch.nn.functional.normalize(pooled, dim=-1)
                    logits = head(self.scale * emb)
                    loss_mat = torch.nn.functional.binary_cross_entropy_with_logits(logits, yt[bi], reduction="none")
                    loss = (loss_mat * lw).mean() / self.accum
                scaler.scale(loss).backward()
                if (b_idx + 1) % self.accum == 0 or (b_idx + 1) == n_batches:
                    scaler.step(opt)
                    scaler.update()
                    sch.step()
                    opt.zero_grad(set_to_none=True)

        enc.eval()
        head.eval()
        del opt, sch, yt, lw, scaler
        self.tok_ = tok
        self.enc_ = enc.to("cpu")
        self.head_ = head.to("cpu")
        _free_gpu()
        return self

    def predict_ordinal(self, df: pd.DataFrame, text_map: dict[int, str]) -> np.ndarray:
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        texts = [text_map[int(i)] for i in df["id"]]
        self.enc_.to(dev)
        self.head_.to(dev)
        preds = []
        with torch.no_grad():
            for s in range(0, len(texts), 32):
                inp = self.tok_(
                    texts[s : s + 32],
                    padding=True,
                    truncation=True,
                    max_length=self.max_len,
                    return_tensors="pt",
                )
                inp = {k: v.to(dev) for k, v in inp.items()}
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(dev == "cuda")):
                    out_enc = self.enc_(**inp)
                    pooled = _mean_pool(out_enc.last_hidden_state, inp["attention_mask"]).float()
                emb = torch.nn.functional.normalize(pooled, dim=-1)
                q = torch.sigmoid(self.head_(self.scale * emb)).float().cpu().numpy()
                preds.append(q)
        self.enc_.to("cpu")
        self.head_.to("cpu")
        _free_gpu()
        return np.vstack(preds)


def _make_oof_rows(seed: int, fold: int, v_df: pd.DataFrame, qs: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame({
        "seed": int(seed),
        "fold": int(fold),
        "id": v_df["id"].to_numpy(int),
        "label": v_df["label"].to_numpy(int),
        "venue": v_df["venue"].astype(object).to_numpy(),
        "pb": qs[:, 0],
        "eg": qs.mean(axis=1),
        "q2": qs[:, 0],
        "q3": qs[:, 1],
        "q4": qs[:, 2],
        "q5": qs[:, 3],
    })


def _save_test_npz(stem: str, te_ids: np.ndarray, qs: np.ndarray) -> None:
    np.savez(
        OUT / f"test_pred_{stem}.npz",
        id=te_ids.astype(np.int64),
        pb=qs[:, 0].astype(np.float64),
        eg=qs.mean(axis=1).astype(np.float64),
        q2=qs[:, 0].astype(np.float64),
        q3=qs[:, 1].astype(np.float64),
        q4=qs[:, 2].astype(np.float64),
        q5=qs[:, 3].astype(np.float64),
    )


def print_venue_aucs(name: str, df_oof: pd.DataFrame) -> dict[str, float]:
    yb = (df_oof["label"] > 1).to_numpy(int)
    pb = df_oof["pb"].to_numpy(float)
    aucs = {"all": float(roc_auc_score(yb, pb))}
    parts = [f"all={aucs['all']:.4f}"]
    for v in ("cav", "kr", "lics", "lpnmr"):
        m = (df_oof["venue"] == v).to_numpy()
        aucs[v] = float(roc_auc_score(yb[m], pb[m]))
        parts.append(f"{v}={aucs[v]:.4f}")
    print(f"  [AUC by venue] {name:26s}: " + "  ".join(parts), flush=True)
    return aucs


def main() -> int:
    t0 = time.time()
    tr, te = load_all(check=True)
    all_meta = pd.concat(
        [tr[["id", "venue", "year", "title", "authors", "doi"]], te[["id", "venue", "year", "title", "authors", "doi"]]],
        ignore_index=True,
    ).sort_values("id").reset_index(drop=True)
    id_to_pos = {int(pid): i for i, pid in enumerate(all_meta["id"].to_numpy(int))}
    oa_map = load_oa_records()
    sci_texts, bge_texts, has_abs_all = build_abstract_texts(all_meta, oa_map)

    # Branch 3A: Encode and cache abstract+topics embeddings
    embs = {
        "specter2": encode_abstract_cache(all_meta, sci_texts, "specter2"),
        "scincl": encode_abstract_cache(all_meta, sci_texts, "scincl"),
        "bge_large": encode_abstract_cache(all_meta, bge_texts, "bge_large"),
    }

    _, E4 = exp004()
    idx = E4.index

    # 15-fold CV for exp007_abs_emb
    parts_3a = []
    for seed in SEEDS:
        for k, (ia, iv) in enumerate(folds(tr, seed)):
            f_df = tr.iloc[ia]
            v_df = tr.iloc[iv]
            v_df = v_df[scored_mask(v_df)]
            qs = fit_predict_abs_emb_split(embs, id_to_pos, has_abs_all, f_df, v_df, seed=seed)
            parts_3a.append(_make_oof_rows(seed, k, v_df, qs))
    oof_3a = pd.concat(parts_3a, ignore_index=True).set_index(["seed", "fold", "id"]).sort_index().loc[idx]
    oof_3a.to_pickle(OUT / "exp007_abs_emb_oof.pkl")

    # Full-train test pred for 3A (bagged over seeds 0..2 for consistency)
    qs_te_3a = np.mean(
        [fit_predict_abs_emb_split(embs, id_to_pos, has_abs_all, tr, te, seed=s) for s in SEEDS],
        axis=0,
    )
    _save_test_npz("exp007_abs_emb", te["id"].to_numpy(int), qs_te_3a)

    print("\n=== BRANCH 3A (exp007_abs_emb) 15-FOLD RESULTS ===", flush=True)
    res_3a = compare("exp007_abs_emb", oof_3a, E4)
    aucs_3a = print_venue_aucs("exp007_abs_emb", oof_3a)

    # Branch 3B (Gated): Fine-tuned SPECTER2 on Seed 0 first
    print("\n=== BRANCH 3B SEED-0 GATE: Fine-Tuning allenai/specter2_base on Title+Topics+Abstract ===", flush=True)
    parts_3b_s0 = []
    for k, (ia, iv) in enumerate(folds(tr, 0)):
        tf = time.time()
        f_df = tr.iloc[ia]
        v_df = tr.iloc[iv]
        v_df = v_df[scored_mask(v_df)]
        m = AbstractOrdinalSpecter2(epochs=4, bs=8, accum=4, max_len=320, lr=2e-5, head_lr=1e-3, scale=20.0, seed=0)
        m.fit(f_df, sci_texts)
        qs = m.predict_ordinal(v_df, sci_texts)
        parts_3b_s0.append(_make_oof_rows(0, k, v_df, qs))
        print(f"  [3B] seed 0 fold {k} done in {time.time() - tf:.1f}s (fold AUC={roc_auc_score(v_df['label']>1, qs[:,0]):.4f})", flush=True)
        del m
        _free_gpu()

    E4_s0 = restrict(E4, [0])
    idx_s0 = E4_s0.index
    oof_3b_s0 = pd.concat(parts_3b_s0, ignore_index=True).set_index(["seed", "fold", "id"]).sort_index().loc[idx_s0]
    print("\n--- Branch 3B Seed-0 Standalone ---", flush=True)
    compare("exp007_ft_abs_specter2 [seed0]", oof_3b_s0, E4_s0)
    aucs_3b_s0 = print_venue_aucs("exp007_ft_abs_specter2 [s0]", oof_3b_s0)

    # Check Seed-0 nested StackQ gain with EXP-006 + Step 2 + 3A vs + 3B
    ctx_models = discover_ctx_models(idx, E4, require_test=False, min_oof_auc=0.78)
    eq10 = pd.read_pickle(OUT / "exp005_embed_q10_oof.pkl").loc[idx]
    lgb_o = pd.read_pickle(OUT / "exp005_tab_lgbm_oof.pkl").loc[idx]
    xgb_o = pd.read_pickle(OUT / "exp005_tab_xgb_oof.pkl").loc[idx]
    hgb_o = pd.read_pickle(OUT / "exp005_tab_hgb_oof.pkl").loc[idx]
    q10_df = build_compact_q10(idx)

    step2_stems = ("exp007_oa_ref_knn", "exp007_oa_sparse_linear", "exp007_oa_gbdt_noq10", "exp007_oa_gbdt")
    step2_oofs = {st: pd.read_pickle(OUT / f"{st}_oof.pkl").loc[idx] for st in step2_stems}

    def stack_s0(extra_dfs: list[pd.DataFrame], label: str) -> dict:
        idx_df0 = idx_s0.to_frame(index=False)
        y0 = E4_s0["label"].to_numpy(int)
        yb0, yg0 = (y0 > 1).astype(int), (y0 - 1) / 4.0

        def sub(df_in):
            return df_in.loc[idx_s0]

        z_e4 = logit(E4_s0.pb.to_numpy())
        g_e4 = E4_s0.eg.to_numpy()
        z_eq10 = logit(np.clip(sub(eq10).pb.to_numpy(), 1e-6, 1.0 - 1e-6))
        g_eq10 = sub(eq10).eg.to_numpy()
        z_gbdt = np.mean([logit(np.clip(sub(x).pb.to_numpy(), 1e-6, 1.0 - 1e-6)) for x in (lgb_o, xgb_o, hgb_o)], axis=0)
        g_gbdt = np.mean([sub(x).eg.to_numpy() for x in (lgb_o, xgb_o, hgb_o)], axis=0)
        g_ctx = np.mean([sub(df).eg.to_numpy() for df, _ in ctx_models.values()], axis=0)
        q10_0 = q10_df.loc[idx_s0].to_numpy(float)

        cols = (
            [z_e4]
            + [logit(np.clip(sub(ctx_models[k][0])[qc].to_numpy(), 1e-6, 1.0 - 1e-6)) for k in sorted(ctx_models) for qc in ("q2", "q3", "q4", "q5")]
            + [z_eq10, z_gbdt, g_e4, g_ctx, g_eq10, g_gbdt, q10_0]
        )
        for edf in extra_dfs:
            for qc in ("q2", "q3", "q4", "q5"):
                cols.append(logit(np.clip(edf.loc[idx_s0, qc].to_numpy(), 1e-6, 1.0 - 1e-6)))
        X0 = np.column_stack(cols)

        pb_s, eg_s = np.zeros(len(y0)), np.zeros(len(y0))
        for f in range(5):
            mv = idx_df0["fold"].to_numpy() == f
            mt = ~mv
            mu, sd = X0[mt].mean(0), X0[mt].std(0) + 1e-9
            Xtr, Xva = (X0[mt] - mu) / sd, (X0[mv] - mu) / sd
            pb_s[mv] = LogisticRegression(C=0.05, max_iter=1000).fit(Xtr, yb0[mt]).predict_proba(Xva)[:, 1]
            eg_s[mv] = Ridge(alpha=200.0).fit(Xtr, yg0[mt]).predict(Xva)
        dfc = E4_s0.copy()
        dfc["pb"] = pb_s
        dfc["eg"] = eg_s
        r = compare(label, dfc, E4_s0)
        au = print_venue_aucs(label, dfc)
        r["venue_aucs"] = au
        return r

    print("\n--- Seed-0 Gate Comparison ---", flush=True)
    r_base0 = stack_s0(list(step2_oofs.values()) + [oof_3a], "Seed0 StackQ + Step2 + 3A")
    r_plus_3b = stack_s0(list(step2_oofs.values()) + [oof_3a, oof_3b_s0], "Seed0 StackQ + Step2 + 3A + 3B")

    cv_gain = r_plus_3b["honest"] - r_base0["honest"]
    auc_gain = r_plus_3b["auc"] - r_base0["auc"]
    lc_gain = 0.5 * ((r_plus_3b["venue_aucs"]["lics"] - r_base0["venue_aucs"]["lics"]) + (r_plus_3b["venue_aucs"]["cav"] - r_base0["venue_aucs"]["cav"]))
    # Check both blend gain AND standalone competitiveness vs 3A
    keep_3b = (cv_gain > 0.0005) or (auc_gain > 0.0010) or (lc_gain > 0.0015) or (aucs_3b_s0["all"] >= aucs_3a["all"] - 0.005)
    print(f"\n[GATE DECISION] cv_gain={cv_gain:+.5f}, auc_gain={auc_gain:+.5f}, lics+cav_gain={lc_gain:+.5f} -> keep_3b={keep_3b}", flush=True)

    summary = {"3A_15f": res_3a, "3A_venue_aucs": aucs_3a, "gate_base0": r_base0, "gate_plus_3b": r_plus_3b, "keep_3b": keep_3b}

    if keep_3b:
        parts_3b = [parts_3b_s0_df := pd.concat(parts_3b_s0, ignore_index=True)]
        for seed in (1, 2):
            for k, (ia, iv) in enumerate(folds(tr, seed)):
                tf = time.time()
                f_df = tr.iloc[ia]
                v_df = tr.iloc[iv]
                v_df = v_df[scored_mask(v_df)]
                m = AbstractOrdinalSpecter2(epochs=4, bs=8, accum=4, max_len=320, lr=2e-5, head_lr=1e-3, scale=20.0, seed=seed)
                m.fit(f_df, sci_texts)
                qs = m.predict_ordinal(v_df, sci_texts)
                parts_3b.append(_make_oof_rows(seed, k, v_df, qs))
                print(f"  [3B] seed {seed} fold {k} done in {time.time() - tf:.1f}s (fold AUC={roc_auc_score(v_df['label']>1, qs[:,0]):.4f})", flush=True)
                del m
                _free_gpu()

        oof_3b = pd.concat(parts_3b, ignore_index=True).set_index(["seed", "fold", "id"]).sort_index().loc[idx]
        oof_3b.to_pickle(OUT / "exp007_ft_abs_specter2_oof.pkl")

        print("Fitting 3-seed bagged full-train exp007_ft_abs_specter2 for Test.csv...", flush=True)
        qs_te_3b = np.zeros((len(te), 4), dtype=np.float64)
        for seed in SEEDS:
            m = AbstractOrdinalSpecter2(epochs=4, bs=8, accum=4, max_len=320, lr=2e-5, head_lr=1e-3, scale=20.0, seed=seed)
            m.fit(tr, sci_texts)
            qs_te_3b += m.predict_ordinal(te, sci_texts)
            del m
            _free_gpu()
        qs_te_3b /= len(SEEDS)
        _save_test_npz("exp007_ft_abs_specter2", te["id"].to_numpy(int), qs_te_3b)

        print("\n=== BRANCH 3B (exp007_ft_abs_specter2) FULL 15-FOLD RESULTS ===", flush=True)
        summary["3B_15f"] = compare("exp007_ft_abs_specter2", oof_3b, E4)
        summary["3B_venue_aucs"] = print_venue_aucs("exp007_ft_abs_specter2", oof_3b)

    (OUT / "exp007_step3_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nStep 3 finished in {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
