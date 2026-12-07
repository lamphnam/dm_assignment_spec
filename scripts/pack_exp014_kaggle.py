"""Build data/interim/exp014_texts.csv for EXP-014 (EXP-011 recipe + S2 fill-in, one variable changed).

    .venv-gpu\\Scripts\\python.exe -m scripts.pack_exp014_kaggle

Rule: start from exp008_texts.csv (the exact text EXP-011 trained on). Only for papers WITHOUT an OpenAlex
abstract (has_abs == 0) that have Semantic Scholar text, APPEND (at the end, so title/topics/neighbours are never
truncated) `TLDR:` and `Abstract:` lines to `joint_text` and `sem_text`. Papers with an OA abstract are unchanged.
Everything else (row order, ids, columns, folds) is identical to exp008_texts.csv. No label information is used.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from scripts.pack_exp008_kaggle import _cap_words
from src.data import ROOT

INTERIM = ROOT / "data" / "interim"


def _clean(v) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return ""
    return " ".join(str(v).split()).strip()


def main() -> int:
    t8 = pd.read_csv(INTERIM / "exp008_texts.csv")
    t12 = pd.read_csv(INTERIM / "exp012_texts_s2.csv")
    assert len(t8) == len(t12) == 3090
    assert np.array_equal(t8["id"].to_numpy(), t12["id"].to_numpy()), "row/id order differs"
    assert np.array_equal(t8["split"].to_numpy(), t12["split"].to_numpy())

    oa_has = t12["oa_abs"].map(lambda x: bool(_clean(x))).to_numpy()
    mismatch = int((oa_has != (t8["has_abs"].to_numpy() == 1)).sum())
    print(f"has_abs (exp008) vs oa_abs (exp012) mismatches: {mismatch}")

    out = t8.copy()
    n_fill = n_tldr_only = 0
    jt, st = out["joint_text"].tolist(), out["sem_text"].tolist()
    for i in range(len(out)):
        if int(t8["has_abs"].iloc[i]) == 1:
            continue
        tldr = _clean(t12["s2_tldr"].iloc[i])
        s2a = _clean(t12["s2_abs"].iloc[i])
        extra = []
        if tldr:
            extra.append(f"TLDR: {tldr}")
        if s2a:
            extra.append(f"Abstract: {_cap_words(s2a, 220)}")
        if not extra:
            continue
        n_fill += 1
        n_tldr_only += int(not s2a)
        suffix = "\n" + "\n".join(extra)
        jt[i] = jt[i] + suffix
        st[i] = st[i] + suffix
    out["joint_text"], out["sem_text"] = jt, st
    out["has_s2_fill"] = 0
    out.loc[[i for i in range(len(out)) if jt[i] != t8["joint_text"].iloc[i]], "has_s2_fill"] = 1

    dst = INTERIM / "exp014_texts.csv"
    out.to_csv(dst, index=False)
    chk = pd.read_csv(dst)
    assert len(chk) == 3090 and np.array_equal(chk["id"].to_numpy(), t8["id"].to_numpy())
    changed = int(chk["has_s2_fill"].sum())
    for sp in ("train", "test"):
        m = (chk["split"] == sp).to_numpy()
        print(f"{sp}: n={m.sum()} OA-abstract={float((t8['has_abs'][m]==1).mean()):.3f} "
              f"-> OA-or-S2 text={float(((t8['has_abs'][m]==1)|(chk['has_s2_fill'][m]==1)).mean()):.3f} | rows changed={int(chk['has_s2_fill'][m].sum())}")
    print(f"total rows changed={changed} (TLDR-only among them: {n_tldr_only}) -> {dst}")
    words = chk["joint_text"].str.split().str.len()
    print(f"mean words joint_text: before={t8['joint_text'].str.split().str.len().mean():.1f} after={words.mean():.1f}, max={words.max()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
