"""Build clean `data/interim/exp018_texts.csv` with `joint_abs_text` (0% S2-TLDR, FULL Abstract + `| Abs: yes/no` on Line 1).

    .venv-gpu\\Scripts\\python.exe -m scripts.build_exp018_texts
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.data import ROOT, load_all

INTERIM = ROOT / "data" / "interim"
COLS = ["id", "split", "orig_pos", "venue", "year", "label", "has_abs", "joint_abs_text"]


def _add_abs_tag(joint_text: str, has_abs: int) -> str:
    lines = str(joint_text).splitlines()
    assert lines, "Empty joint_text encountered"
    tag = " | Abs: yes" if int(has_abs) == 1 else " | Abs: no"
    lines[0] = f"{lines[0].rstrip()}{tag}"
    return "\n".join(lines).strip()


def main() -> int:
    _, te = load_all(check=True)
    df = pd.read_csv(INTERIM / "exp008_texts.csv")
    df["joint_abs_text"] = [_add_abs_tag(t, ha) for t, ha in zip(df["joint_text"], df["has_abs"])]
    df = df[COLS].copy()

    assert len(df) == 3090, f"Expected 3090 rows, got {len(df)}"
    assert df["joint_abs_text"].notna().all(), "NaN found in joint_abs_text"
    assert (df["joint_abs_text"].astype(str).str.len() > 25).all(), "Short string (<=25 chars) found"

    for idx, row in df.iterrows():
        txt = str(row["joint_abs_text"])
        ha = int(row["has_abs"])
        line1 = txt.splitlines()[0]
        if ha == 1:
            assert line1.endswith(" | Abs: yes"), f"Row {idx} has_abs=1 missing Abs: yes tag"
            assert "\nAbstract:" in txt, f"Row {idx} has_abs=1 missing Abstract: line"
        elif ha == 0:
            assert line1.endswith(" | Abs: no"), f"Row {idx} has_abs=0 missing Abs: no tag"
            assert "\nAbstract:" not in txt, f"Row {idx} has_abs=0 unexpectedly contains Abstract: line"
        else:
            raise AssertionError(f"Unexpected has_abs={ha} at row {idx}")

    te_sub = df[df["split"] == "test"].sort_values("orig_pos").reset_index(drop=True)
    assert len(te_sub) == 596, f"Expected 596 test rows, got {len(te_sub)}"
    assert np.array_equal(te_sub["orig_pos"].to_numpy(int), np.arange(596)), "Test orig_pos not 0..595"
    assert np.array_equal(te_sub["id"].to_numpy(int), te["id"].to_numpy(int)), "Test id order mismatch"

    tr_sub = df[df["split"] == "train"]
    n_iclp = int((tr_sub["venue"] == "iclp").sum())
    n_kr24 = int(((tr_sub["venue"] == "kr") & (tr_sub["year"] >= 2024)).sum())
    assert n_iclp == 456, f"Expected 456 iclp rows, got {n_iclp}"
    assert n_kr24 == 187, f"Expected 187 kr>=2024 rows, got {n_kr24}"

    out_path = INTERIM / "exp018_texts.csv"
    df.to_csv(out_path, index=False, lineterminator="\n", encoding="utf-8")

    lens = df["joint_abs_text"].astype(str).str.split().str.len()
    ha_arr = df["has_abs"].to_numpy(int) == 1
    q_all = {k: int(v) for k, v in lens.quantile([0.5, 0.75, 0.9, 0.95, 0.99, 1.0]).items()}
    print(f"Saved {out_path} ({len(df)} rows: train={len(tr_sub)}, test={len(te_sub)})")
    print(f"Train shift groups: iclp={n_iclp}, kr>=2024={n_kr24}")
    print(
        f"joint_abs_text words: p50={q_all[0.5]}, p75={q_all[0.75]}, p90={q_all[0.9]}, "
        f"p95={q_all[0.95]}, p99={q_all[0.99]}, max={q_all[1.0]}"
    )
    print(f"  has_abs=1 words: mean={lens[ha_arr].mean():.1f}, max={int(lens[ha_arr].max())}")
    print(f"  has_abs=0 words: mean={lens[~ha_arr].mean():.1f}, max={int(lens[~ha_arr].max())}")

    s1 = df.loc[df["has_abs"] == 1, "joint_abs_text"].iloc[0]
    s0 = df.loc[df["has_abs"] == 0, "joint_abs_text"].iloc[0]
    print(f"\nSample has_abs=1:\n{s1[:450]}\n")
    print(f"Sample has_abs=0:\n{s0}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
