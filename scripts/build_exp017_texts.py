"""Build clean `data/interim/exp017_texts.csv` with `ctx_text` and `ctx_rich_text` (0% S2-TLDR, 0% abstract).

    .venv-gpu\\Scripts\\python.exe -m scripts.build_exp017_texts
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.data import ROOT, load_all

INTERIM = ROOT / "data" / "interim"
COLS = ["id", "split", "orig_pos", "venue", "year", "label", "has_abs", "ctx_text", "ctx_rich_text"]


def _strip_abstract(t: str) -> str:
    lines = [ln for ln in str(t).splitlines() if not ln.startswith("Abstract:")]
    return "\n".join(lines).strip()


def main() -> int:
    _, te = load_all(check=True)
    df = pd.read_csv(INTERIM / "exp016_texts.csv")
    df["ctx_rich_text"] = df["joint_text"].map(_strip_abstract)
    df = df[COLS].copy()

    assert len(df) == 3090, f"Expected 3090 rows, got {len(df)}"
    for col in ("ctx_text", "ctx_rich_text"):
        assert df[col].notna().all(), f"NaN found in {col}"
        assert (df[col].astype(str).str.len() > 20).all(), f"Short string (<21 chars) found in {col}"

    max_words = int(df["ctx_rich_text"].astype(str).str.split().str.len().max())
    assert max_words <= 130, f"Unexpectedly long ctx_rich_text max_words={max_words} > 130"

    te_sub = df[df["split"] == "test"].sort_values("orig_pos").reset_index(drop=True)
    assert len(te_sub) == 596, f"Expected 596 test rows, got {len(te_sub)}"
    assert np.array_equal(te_sub["orig_pos"].to_numpy(int), np.arange(596)), "Test orig_pos not 0..595"
    assert np.array_equal(te_sub["id"].to_numpy(int), te["id"].to_numpy(int)), "Test id order mismatch"

    tr_sub = df[df["split"] == "train"]
    n_iclp = int((tr_sub["venue"] == "iclp").sum())
    n_kr24 = int(((tr_sub["venue"] == "kr") & (tr_sub["year"] >= 2024)).sum())
    assert n_iclp == 456, f"Expected 456 iclp rows, got {n_iclp}"
    assert n_kr24 == 187, f"Expected 187 kr>=2024 rows, got {n_kr24}"

    out_path = INTERIM / "exp017_texts.csv"
    df.to_csv(out_path, index=False, lineterminator="\n", encoding="utf-8")

    lens = df["ctx_rich_text"].astype(str).str.split().str.len()
    print(f"Saved {out_path} ({len(df)} rows: train={len(tr_sub)}, test={len(te_sub)})")
    print(f"Train shift groups: iclp={n_iclp}, kr>=2024={n_kr24}")
    print(f"ctx_rich_text word lengths: min={int(lens.min())}, p50={int(lens.median())}, p95={int(lens.quantile(0.95))}, max={max_words}")
    print(f"Sample ctx_rich_text[5]:\n{df['ctx_rich_text'].iloc[5]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
