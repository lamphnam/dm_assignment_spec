"""Build clean `data/interim/exp016_texts.csv` with `ctx_text` and `joint_text` (0% S2-TLDR).

    .venv-gpu\\Scripts\\python.exe -m scripts.build_exp016_texts
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.data import ROOT, load_all
from src.finetune_ordinal import build_context_texts

INTERIM = ROOT / "data" / "interim"
COLS = ["id", "split", "orig_pos", "venue", "year", "label", "has_abs", "ctx_text", "joint_text"]


def main() -> int:
    tr, te = load_all(check=True)
    all_meta = pd.concat(
        [
            tr[["id", "venue", "year", "title", "authors", "doi"]],
            te[["id", "venue", "year", "title", "authors", "doi"]],
        ],
        ignore_index=True,
    )
    ctx_map = build_context_texts(all_meta, enc_prefix="")

    df = pd.read_csv(INTERIM / "exp008_texts.csv")
    df["ctx_text"] = df["id"].astype(int).map(ctx_map)
    df = df[COLS].copy()

    assert len(df) == 3090, f"Expected 3090 rows, got {len(df)}"
    for col in ("ctx_text", "joint_text"):
        assert df[col].notna().all(), f"NaN found in {col}"
        assert (df[col].astype(str).str.strip().str.len() > 0).all(), f"Empty string found in {col}"

    te_sub = df[df["split"] == "test"].sort_values("orig_pos").reset_index(drop=True)
    assert len(te_sub) == 596, f"Expected 596 test rows, got {len(te_sub)}"
    assert np.array_equal(te_sub["orig_pos"].to_numpy(int), np.arange(596)), "Test orig_pos not 0..595"
    assert np.array_equal(te_sub["id"].to_numpy(int), te["id"].to_numpy(int)), "Test id order mismatch"

    tr_sub = df[df["split"] == "train"]
    n_iclp = int((tr_sub["venue"] == "iclp").sum())
    n_kr24 = int(((tr_sub["venue"] == "kr") & (tr_sub["year"] >= 2024)).sum())
    assert n_iclp == 456, f"Expected 456 iclp rows, got {n_iclp}"
    assert n_kr24 == 187, f"Expected 187 kr>=2024 rows, got {n_kr24}"

    out_path = INTERIM / "exp016_texts.csv"
    df.to_csv(out_path, index=False, lineterminator="\n", encoding="utf-8")

    print(f"Saved {out_path} ({len(df)} rows: train={len(tr_sub)}, test={len(te_sub)})")
    print(f"Train shift groups: iclp={n_iclp}, kr>=2024={n_kr24}")
    print(f"Sample ctx_text[0]: {df['ctx_text'].iloc[0]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
