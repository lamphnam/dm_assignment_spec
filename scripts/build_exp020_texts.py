"""Build clean untruncated `data/interim/exp020_texts.csv` with `sem_full_text` and `joint_full_text`
(0% S2-TLDR, FULL OpenAlex Abstract up to 506 words, `| Abs: yes/no` on Line 1).

    .venv-gpu\\Scripts\\python.exe -m scripts.build_exp020_texts
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import ROOT, load_all

INTERIM = ROOT / "data" / "interim"
OA_PATH = ROOT / "data" / "external" / "openalex_all.jsonl"
COLS = ["id", "split", "orig_pos", "venue", "year", "label", "has_abs", "sem_full_text", "joint_full_text"]


def _load_oa_abs() -> dict[int, str]:
    out: dict[int, str] = {}
    with open(OA_PATH, "r", encoding="utf-8") as fh:
        for line in fh:
            d = json.loads(line)
            pid = int(d["id"])
            ab = " ".join(str(d.get("abstract") or "").split())
            out[pid] = ab
    return out


def _rebuild_with_full_abs(text: str, has_abs: int, full_abs: str, is_sem: bool) -> str:
    lines = str(text).splitlines()
    assert lines, "Empty text row encountered"
    tag = " | Abs: yes" if int(has_abs) == 1 else " | Abs: no"
    lines[0] = f"{lines[0].rstrip()}{tag}"

    if int(has_abs) == 1:
        assert full_abs, "Missing OpenAlex abstract for has_abs=1 row"
        abs_idx = [i for i, ln in enumerate(lines) if ln.startswith("Abstract:")]
        assert len(abs_idx) == 1, f"Expected exactly 1 Abstract: line, got {len(abs_idx)}"
        i = abs_idx[0]
        old_abs = lines[i][len("Abstract:") :].strip()
        assert len(full_abs) >= len(old_abs) - 5, (
            f"Unexpected shorter full_abs ({len(full_abs)}) vs old ({len(old_abs)})"
        )
        lines[i] = f"Abstract: {full_abs}"
    else:
        assert not any(ln.startswith("Abstract:") for ln in lines), "Unexpected Abstract: in has_abs=0 row"

    out = "\n".join(lines).strip()
    assert "TLDR:" not in out, "Forbidden TLDR: leaked into exp020_texts"
    if is_sem:
        assert "Neighbors:" not in out and "prev=" not in out and "next=" not in out, (
            "Forbidden Prev/Next neighbor shortcut in sem_full_text"
        )
    return out


def main() -> int:
    _, te = load_all(check=True)
    df = pd.read_csv(INTERIM / "exp008_texts.csv")
    oa_abs = _load_oa_abs()

    sem_full, joint_full = [], []
    n_extended = 0
    for _, row in df.iterrows():
        pid = int(row["id"])
        ha = int(row["has_abs"])
        fa = oa_abs.get(pid, "")
        sf = _rebuild_with_full_abs(str(row["sem_text"]), ha, fa, is_sem=True)
        jf = _rebuild_with_full_abs(str(row["joint_text"]), ha, fa, is_sem=False)
        if ha == 1 and len(fa.split()) > 200:
            n_extended += 1
        sem_full.append(sf)
        joint_full.append(jf)

    df["sem_full_text"] = sem_full
    df["joint_full_text"] = joint_full
    df = df[COLS].copy()

    assert len(df) == 3090, f"Expected 3090 rows, got {len(df)}"
    assert int((df["has_abs"] == 1).sum()) == 2203
    assert int((df["has_abs"] == 0).sum()) == 887
    for col in ("sem_full_text", "joint_full_text"):
        assert df[col].notna().all(), f"NaN in {col}"
        assert (df[col].astype(str).str.len() > 25).all(), f"Too short text in {col}"
        l1 = df[col].astype(str).map(lambda s: s.splitlines()[0])
        ha_m = df["has_abs"].to_numpy(int) == 1
        assert l1[ha_m].str.endswith(" | Abs: yes").all()
        assert l1[~ha_m].str.endswith(" | Abs: no").all()
        assert df.loc[ha_m, col].astype(str).str.contains("\nAbstract:", regex=False).all()
        assert (~df.loc[~ha_m, col].astype(str).str.contains("\nAbstract:", regex=False)).all()

    te_sub = df[df["split"] == "test"].sort_values("orig_pos").reset_index(drop=True)
    assert len(te_sub) == 596
    assert np.array_equal(te_sub["orig_pos"].to_numpy(int), np.arange(596))
    assert np.array_equal(te_sub["id"].to_numpy(int), te["id"].to_numpy(int))

    tr_sub = df[df["split"] == "train"]
    n_iclp = int((tr_sub["venue"] == "iclp").sum())
    n_kr24 = int(((tr_sub["venue"] == "kr") & (tr_sub["year"] >= 2024)).sum())
    assert n_iclp == 456 and n_kr24 == 187

    out_path = INTERIM / "exp020_texts.csv"
    df.to_csv(out_path, index=False, lineterminator="\n", encoding="utf-8")

    print(f"Saved {out_path} ({len(df)} rows: train={len(tr_sub)}, test={len(te_sub)} | extended>200w={n_extended})")
    for col in ("sem_full_text", "joint_full_text"):
        lens = df[col].astype(str).str.split().str.len()
        qs = [int(lens.quantile(q)) for q in (0.5, 0.9, 0.95, 0.99, 1.0)]
        print(f"  {col:16s} words p50/p90/p95/p99/max = {qs}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
