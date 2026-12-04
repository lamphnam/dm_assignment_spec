"""Export canonical local 15-fold split + EXP-008 texts (pure semantic & joint Q-10+Abstract) and build Kaggle dataset zip.

    .venv-gpu\\Scripts\\python.exe -m scripts.pack_exp008_kaggle

Outputs:
  - data/interim/folds_15.csv              (7,482 rows: seed, fold, id)
  - data/interim/exp008_texts.csv          (3,090 rows: id, split, orig_pos, venue, year, label, has_abs, sem_text, joint_text)
  - co3029_exp008_kaggle_dataset.zip       (Private dataset zip with POSIX '/' paths, zero .pkl files)
"""
from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from research.ens_compare import exp004
from src.data import ROOT, load_all
from src.features_openalex import format_topics_text, load_oa_records
from src.features_q10 import parse_doi
from src.validation import SEEDS, folds

DATA_INTERIM = ROOT / "data" / "interim"
ZIP_PATH = ROOT / "co3029_exp008_kaggle_dataset.zip"


def export_folds_csv(tr: pd.DataFrame, out_path: Path) -> pd.DataFrame:
    rows = []
    for seed in SEEDS:
        for fold_idx, (_, va_idx) in enumerate(folds(tr, seed)):
            for pid in tr.iloc[va_idx]["id"].to_numpy(int):
                rows.append((int(seed), int(fold_idx), int(pid)))
    df_folds = pd.DataFrame(rows, columns=["seed", "fold", "id"])
    assert len(df_folds) == len(SEEDS) * len(tr), f"Unexpected folds_15 row count: {len(df_folds)}"

    _, E4 = exp004()
    non_iclp = set(tr.loc[tr["venue"] != "iclp", "id"].to_numpy(int))
    val_idx = pd.MultiIndex.from_frame(df_folds[df_folds["id"].isin(non_iclp)][["seed", "fold", "id"]]).sort_values()
    assert val_idx.equals(E4.index.sort_values()), "folds_15.csv non-iclp rows do not match E4.index 100%!"
    assert len(val_idx) == 6114

    out_path.parent.mkdir(parents=True, exist_ok=True)
    df_folds.to_csv(out_path, index=False)
    return df_folds


def _fmt_authors(authors_val) -> str:
    if isinstance(authors_val, (list, tuple)):
        names = [" ".join(str(x).split()) for x in authors_val if str(x).strip()]
    elif isinstance(authors_val, str) and authors_val.strip():
        names = [x.strip() for x in authors_val.split(",") if x.strip()]
    else:
        names = []
    if not names:
        return "Unknown"
    if len(names) > 6:
        return ", ".join(names[:6]) + " et al."
    return ", ".join(names)


def _cap_words(text: str, max_words: int = 220) -> str:
    words = text.split()
    if len(words) <= max_words:
        return " ".join(words)
    return " ".join(words[:max_words])


def _build_unsupervised_q10_ctx(all_meta: pd.DataFrame) -> dict[int, tuple[int, str, str, str]]:
    """Compute unsupervised proceedings context (decile, doi_type, prev_title, next_title) per paper id."""
    df = all_meta[["id", "venue", "year", "doi", "title"]].sort_values("id").reset_index(drop=True)
    ctx_map: dict[int, tuple[int, str, str, str]] = {}
    for (_, _), g in df.groupby(["venue", "year"]):
        g = g.reset_index(drop=True)
        cnt = len(g)
        for i in range(cnt):
            r = g.iloc[i]
            pid = int(r["id"])
            decile = int(i * 10 / max(cnt, 1)) + 1
            _, _, dtype = parse_doi(r["doi"])
            prev_t = " ".join(str(g.iloc[i - 1]["title"]).split())[:80] if i > 0 else "START"
            next_t = " ".join(str(g.iloc[i + 1]["title"]).split())[:80] if i + 1 < cnt else "END"
            ctx_map[pid] = (decile, str(dtype), prev_t, next_t)
    return ctx_map


def export_texts_csv(tr: pd.DataFrame, te: pd.DataFrame, oa_map: dict[int, dict], out_path: Path) -> pd.DataFrame:
    tr_part = tr[["id", "title", "venue", "year", "authors", "doi", "label"]].copy()
    tr_part["split"] = "train"
    tr_part["orig_pos"] = np.arange(len(tr_part), dtype=int)

    te_part = te[["id", "title", "venue", "year", "authors", "doi"]].copy()
    te_part["label"] = -1
    te_part["split"] = "test"
    te_part["orig_pos"] = np.arange(len(te_part), dtype=int)

    df_all = pd.concat([tr_part, te_part], ignore_index=True)
    ctx_map = _build_unsupervised_q10_ctx(df_all)

    rows = []
    for r in df_all.itertuples(index=False):
        pid = int(r.id)
        rec = oa_map.get(pid) or {}
        title = " ".join(str(r.title).split()).strip()
        venue = str(r.venue).strip()
        year = int(r.year)
        authors_str = _fmt_authors(r.authors)
        topics_str = format_topics_text(rec, max_topics=3, max_kw=5) or f"{venue} {year}"
        abs_raw = " ".join(str(rec.get("abstract") or "").split()).strip()
        has_abs = int(bool(abs_raw))
        abs_cap = _cap_words(abs_raw, max_words=220) if has_abs else ""

        sem_lines = [
            f"Venue: {venue} ({year})",
            f"Title: {title}",
            f"Authors: {authors_str}",
            f"Topics: {topics_str}",
        ]
        if has_abs:
            sem_lines.append(f"Abstract: {abs_cap}")
        sem_text = "\n".join(sem_lines)

        decile, dtype, prev_t, next_t = ctx_map[pid]
        joint_lines = [
            f"Venue: {venue} ({year}) | Pos: p{decile}/10 | Source: {dtype}",
            f"Title: {title}",
            f"Authors: {authors_str}",
            f"Topics: {topics_str}",
            f'Neighbors: prev="{prev_t}" | next="{next_t}"',
        ]
        if has_abs:
            joint_lines.append(f"Abstract: {abs_cap}")
        joint_text = "\n".join(joint_lines)

        rows.append({
            "id": pid,
            "split": str(r.split),
            "orig_pos": int(r.orig_pos),
            "venue": venue,
            "year": year,
            "label": int(r.label),
            "has_abs": has_abs,
            "sem_text": sem_text,
            "joint_text": joint_text,
        })

    df_txt = pd.DataFrame(rows)
    assert len(df_txt) == 3090 and df_txt["id"].is_unique
    assert (df_txt["split"] == "test").sum() == 596
    assert np.array_equal(
        df_txt.loc[df_txt["split"] == "test"].sort_values("orig_pos")["id"].to_numpy(int),
        te["id"].to_numpy(int),
    ), "Test orig_pos order does not match Test.csv!"
    assert df_txt["sem_text"].notna().all() and df_txt["joint_text"].notna().all()
    assert (df_txt["sem_text"].str.len() > 0).all() and (df_txt["joint_text"].str.len() > 0).all()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    df_txt.to_csv(out_path, index=False)
    return df_txt


def build_zip(zip_path: Path, files: list[tuple[Path, str]]) -> None:
    tmp = zip_path.with_suffix(".zip.tmp")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for src, arcname in files:
            assert "\\" not in arcname, f"Non-POSIX path in zip: {arcname}"
            assert not arcname.endswith(".pkl"), f"Forbidden .pkl in bundle: {arcname}"
            assert src.is_file(), f"Missing file for zip: {src}"
            zf.write(src, arcname=arcname)
    with zipfile.ZipFile(tmp, "r") as zf:
        bad = zf.testzip()
        assert bad is None, f"Corrupt zip entry: {bad}"
        names = zf.namelist()
    tmp.replace(zip_path)
    kb = zip_path.stat().st_size / 1024.0
    print(f"Created {zip_path.name} ({kb:.1f} KB, {len(names)} entries): {names}", flush=True)


def main() -> int:
    tr, te = load_all(check=True)
    oa_map = load_oa_records()

    folds_path = DATA_INTERIM / "folds_15.csv"
    texts_path = DATA_INTERIM / "exp008_texts.csv"
    df_folds = export_folds_csv(tr, folds_path)
    df_texts = export_texts_csv(tr, te, oa_map, texts_path)
    print(f"Exported {folds_path.relative_to(ROOT)} ({len(df_folds)} rows)", flush=True)
    for col in ("sem_text", "joint_text"):
        wc = df_texts[col].str.split().str.len().to_numpy()
        p50, p90, p99 = np.percentile(wc, [50, 90, 99])
        print(f"  {col:10s} words: p50={p50:.0f}, p90={p90:.0f}, p99={p99:.0f}, max={wc.max()}", flush=True)
    print(
        f"Exported {texts_path.relative_to(ROOT)} ({len(df_texts)} rows, "
        f"train has_abs={df_texts.loc[df_texts.split=='train','has_abs'].mean()*100:.1f}%, "
        f"test has_abs={df_texts.loc[df_texts.split=='test','has_abs'].mean()*100:.1f}%)",
        flush=True,
    )

    scripts_init = ROOT / "scripts" / "__init__.py"
    assert scripts_init.is_file()
    entries = [
        (scripts_init, "scripts/__init__.py"),
        (ROOT / "scripts" / "kaggle_extract_llm_emb.py", "scripts/kaggle_extract_llm_emb.py"),
        (ROOT / "scripts" / "kaggle_train_llm_ordinal.py", "scripts/kaggle_train_llm_ordinal.py"),
        (ROOT / "tools" / "score.py", "tools/score.py"),
        (folds_path, "data/interim/folds_15.csv"),
        (texts_path, "data/interim/exp008_texts.csv"),
    ]
    build_zip(ZIP_PATH, entries)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
