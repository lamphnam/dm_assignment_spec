"""Production Context-Aware Ordinal Multi-Task Fine-Tuning (EXP-005, FR-04 Classification + Ordinal).

Mirrors `research/finetune_ordinal_cv.py`:
  - Q-10 neighbor context input: "<venue> <year> p<decile>/10 <doi_type>: <title> | prev: <prev> | next: <next>"
    (computed strictly from unsupervised train+test metadata, disclosed under NFR-05, Q-10 approved 2026-11-25).
  - 4-head cumulative ordinal BCE (y >= 2, 3, 4, 5) with weights (1.5, 1.0, 1.0, 1.0):
    pb = P(y >= 2), eg = mean_k P(y >= k) = E[(y - 1) / 4].
"""
from __future__ import annotations

import gc
import math
import os

import numpy as np
import pandas as pd

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

from src.embeddings import MODELS as BASE_MODELS
from src.embeddings import PREFIX
from src.features_q10 import parse_doi

ORD_MODELS = {
    **BASE_MODELS,
    "deberta_v3_base": "microsoft/deberta-v3-base",
    "roberta_base": "FacebookAI/roberta-base",
    "modernbert": "answerdotai/ModernBERT-base",
}
LOSS_WEIGHTS = (1.5, 1.0, 1.0, 1.0)


def _device() -> str:
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def _free_gpu():
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def build_context_texts(all_meta: pd.DataFrame, enc_prefix: str = "") -> dict[int, str]:
    """Map paper id -> Q-10 neighbor-context text within each (venue, year)."""
    df = all_meta.sort_values("id").reset_index(drop=True)
    texts: dict[int, str] = {}
    for (v, yr), g in df.groupby(["venue", "year"]):
        g = g.reset_index(drop=True)
        cnt = len(g)
        for i in range(cnt):
            r = g.iloc[i]
            pid = int(r["id"])
            decile = int(i * 10 / max(cnt, 1)) + 1
            _, _, dtype = parse_doi(r["doi"])
            prev_t = g.iloc[i - 1]["title"][:70] if i > 0 else "START"
            next_t = g.iloc[i + 1]["title"][:70] if i + 1 < cnt else "END"
            texts[pid] = (
                f"{enc_prefix}{v} {yr} p{decile}/10 {dtype}: {r['title']} "
                f"| prev: {prev_t} | next: {next_t}"
            )
    return texts


def _mean_pool(last_hidden, attention_mask):
    import torch

    mask = attention_mask.unsqueeze(-1).type_as(last_hidden)
    summed = (last_hidden * mask).sum(dim=1)
    denom = mask.sum(dim=1).clamp(min=1e-9)
    return summed / denom


class ContextOrdinalEncoder:
    """Encoder + 4-head cumulative ordinal linear head kept on CPU between fit/predict."""

    def __init__(
        self,
        key: str,
        epochs: int = 4,
        bs: int = 16,
        accum: int = 2,
        max_len: int = 160,
        lr: float = 2e-5,
        head_lr: float = 1e-3,
        scale: float = 20.0,
        seed: int = 0,
    ):
        self.key = key
        self.epochs = epochs
        self.bs = bs
        self.accum = accum
        self.max_len = max_len
        self.lr = lr
        self.head_lr = head_lr
        self.scale = scale
        self.seed = seed

    def fit(self, df: pd.DataFrame, text_map: dict[int, str]) -> "ContextOrdinalEncoder":
        import torch
        from transformers import AutoModel, AutoTokenizer

        dev = _device()
        torch.manual_seed(self.seed)
        torch.use_deterministic_algorithms(True, warn_only=True)
        model_name = ORD_MODELS[self.key]
        tok = AutoTokenizer.from_pretrained(model_name)
        enc = AutoModel.from_pretrained(model_name, dtype=torch.float32).to(dev)
        head = torch.nn.Linear(enc.config.hidden_size, 4).to(dev)

        opt = torch.optim.AdamW(
            [{"params": enc.parameters(), "lr": self.lr}, {"params": head.parameters(), "lr": self.head_lr}],
            lr=self.lr,
            weight_decay=0.01,
            fused=(dev == "cuda"),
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

        rng = np.random.default_rng(self.seed)
        enc.train()
        head.train()
        opt.zero_grad(set_to_none=True)

        for _ in range(self.epochs):
            order = rng.permutation(len(y))
            n_batches = math.ceil(len(y) / self.bs)
            for b_idx in range(n_batches):
                bi = order[b_idx * self.bs : (b_idx + 1) * self.bs]
                inp = tok([train_texts[i] for i in bi], padding=True, truncation=True, max_length=self.max_len, return_tensors="pt")
                inp = {k: v.to(dev) for k, v in inp.items()}
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev == "cuda")):
                    out_enc = enc(**inp)
                    pooled = _mean_pool(out_enc.last_hidden_state, inp["attention_mask"]).float()
                emb = torch.nn.functional.normalize(pooled, dim=-1)
                logits = head(self.scale * emb)
                loss_mat = torch.nn.functional.binary_cross_entropy_with_logits(logits, yt[bi], reduction="none")
                loss = (loss_mat * lw).mean() / self.accum
                loss.backward()
                if (b_idx + 1) % self.accum == 0 or (b_idx + 1) == n_batches:
                    opt.step()
                    sch.step()
                    opt.zero_grad(set_to_none=True)

        enc.eval()
        head.eval()
        del opt, sch, yt, lw
        self.tok_ = tok
        self.enc_ = enc.to("cpu")
        self.head_ = head.to("cpu")
        _free_gpu()
        return self

    def predict_ordinal(self, df: pd.DataFrame, text_map: dict[int, str]) -> np.ndarray:
        """Predict 4 cumulative ordinal probabilities [P(y>=2..5)] for each row."""
        import torch

        dev = _device()
        texts = [text_map[int(i)] for i in df["id"]]
        self.enc_.to(dev)
        self.head_.to(dev)
        preds = []
        with torch.no_grad():
            for s in range(0, len(texts), 64):
                inp = self.tok_(texts[s : s + 64], padding=True, truncation=True, max_length=self.max_len, return_tensors="pt")
                inp = {k: v.to(dev) for k, v in inp.items()}
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev == "cuda")):
                    out_enc = self.enc_(**inp)
                    pooled = _mean_pool(out_enc.last_hidden_state, inp["attention_mask"]).float()
                emb = torch.nn.functional.normalize(pooled, dim=-1)
                q = torch.sigmoid(self.head_(self.scale * emb)).float().cpu().numpy()
                preds.append(q)
        self.enc_.to("cpu")
        self.head_.to("cpu")
        _free_gpu()
        return np.vstack(preds)

    def predict(self, df: pd.DataFrame, text_map: dict[int, str]) -> tuple[np.ndarray, np.ndarray]:
        q_all = self.predict_ordinal(df, text_map)
        return q_all.mean(axis=1), q_all[:, 0]
