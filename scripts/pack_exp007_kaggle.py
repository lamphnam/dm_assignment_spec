"""Export canonical local 15-fold split + pure-semantic abstract texts as CSVs and bundle Kaggle T4x2 dataset zip.

    .venv-gpu\\Scripts\\python.exe -m scripts.pack_exp007_kaggle

Outputs:
  - data/interim/folds_15.csv              (7,482 rows: seed, fold, id)
  - data/interim/exp007_texts.csv          (3,090 rows: id, split, venue, year, label, has_abs, sci_text, roberta_text)
  - co3029_exp007_kaggle_dataset.zip       (Private dataset zip with POSIX '/' paths, zero .pkl files)
"""
from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from research.ens_compare import exp004
from src.data import ROOT, load_all
from src.features_openalex import format_topics_text, load_oa_records
from src.validation import SEEDS, folds

DATA_INTERIM = ROOT / "data" / "interim"
ZIP_PATH = ROOT / "co3029_exp007_kaggle_dataset.zip"


def export_folds_csv(tr: pd.DataFrame, out_path: Path) -> pd.DataFrame:
    rows = []
    for seed in SEEDS:
        for fold_idx, (_, va_idx) in enumerate(folds(tr, seed)):
            for pid in tr.iloc[va_idx]["id"].to_numpy(int):
                rows.append((int(seed), int(fold_idx), int(pid)))
    df_folds = pd.DataFrame(rows, columns=["seed", "fold", "id"])
    assert len(df_folds) == len(SEEDS) * len(tr), f"Unexpected folds_15 row count: {len(df_folds)}"

    # Assert exact match of non-iclp validation rows with EXP-004 index (6,114 rows)
    _, E4 = exp004()
    non_iclp = set(tr.loc[tr["venue"] != "iclp", "id"].to_numpy(int))
    val_idx = pd.MultiIndex.from_frame(df_folds[df_folds["id"].isin(non_iclp)][["seed", "fold", "id"]]).sort_values()
    e4_idx = E4.index.sort_values()
    assert val_idx.equals(e4_idx), "folds_15.csv non-iclp rows do not match E4.index 100%!"
    assert len(val_idx) == 6114

    out_path.parent.mkdir(parents=True, exist_ok=True)
    df_folds.to_csv(out_path, index=False)
    return df_folds


def export_texts_csv(tr: pd.DataFrame, te: pd.DataFrame, oa_map: dict[int, dict], out_path: Path) -> pd.DataFrame:
    df_all = pd.concat(
        [
            tr[["id", "title", "venue", "year", "label"]].assign(split="train"),
            te[["id", "title", "venue", "year"]].assign(label=-1, split="test"),
        ],
        ignore_index=True,
    ).sort_values("id").reset_index(drop=True)

    rows = []
    for r in df_all.itertuples(index=False):
        pid = int(r.id)
        rec = oa_map.get(pid) or {}
        title = str(r.title).strip()
        venue = str(r.venue).strip()
        year = int(r.year)
        topics_str = format_topics_text(rec, max_topics=3, max_kw=5) or f"{venue} {year}"
        abs_txt = " ".join(str(rec.get("abstract") or "").split()).strip()
        has_abs = int(bool(abs_txt))
        if has_abs:
            sci_text = f"{title} [SEP] {topics_str}. {abs_txt}"
            roberta_text = f"{venue} {year}: {title} | Topics: {topics_str} | Abstract: {abs_txt}"
        else:
            sci_text = f"{title} [SEP] {topics_str}. {venue} {year}"
            roberta_text = f"{venue} {year}: {title} | Topics: {topics_str}"

        rows.append({
            "id": pid,
            "split": str(r.split),
            "venue": venue,
            "year": year,
            "label": int(r.label),
            "has_abs": has_abs,
            "sci_text": sci_text,
            "roberta_text": roberta_text,
        })

    df_txt = pd.DataFrame(rows)
    assert len(df_txt) == 3090 and df_txt["id"].is_unique
    assert df_txt["sci_text"].notna().all() and df_txt["roberta_text"].notna().all()
    assert (df_txt["sci_text"].str.len() > 0).all() and (df_txt["roberta_text"].str.len() > 0).all()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    df_txt.to_csv(out_path, index=False)
    return df_txt


def build_zip(zip_path: Path, files: list[tuple[Path, str]]) -> None:
    tmp = zip_path.with_suffix(".zip.tmp")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for src, arcname in files:
            assert "\\" not in arcname, f"Non-POSIX path in zip: {arcname}"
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
    texts_path = DATA_INTERIM / "exp007_texts.csv"
    df_folds = export_folds_csv(tr, folds_path)
    df_texts = export_texts_csv(tr, te, oa_map, texts_path)
    print(f"Exported {folds_path.relative_to(ROOT)} ({len(df_folds)} rows)", flush=True)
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
        (ROOT / "scripts" / "kaggle_train_abs_ordinal.py", "scripts/kaggle_train_abs_ordinal.py"),
        (ROOT / "tools" / "score.py", "tools/score.py"),
        (folds_path, "data/interim/folds_15.csv"),
        (texts_path, "data/interim/exp007_texts.csv"),
    ]
    folds_dir = ROOT / "outputs" / "research" / "folds"
    if folds_dir.is_dir():
        for enc in ("specter2", "scincl", "roberta_large"):
            for fp in sorted(folds_dir.glob(f"exp007_abs_{enc}_s*_f*.csv")):
                entries.append((fp, f"outputs/research/folds/{fp.name}"))
    build_zip(ZIP_PATH, entries)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
