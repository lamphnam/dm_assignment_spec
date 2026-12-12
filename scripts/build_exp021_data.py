"""Build clean, 0%-leakage EXP-021 data files for parallel Kaggle T4x2 pipelines:
  - data/interim/exp021_texts.csv  (3,090 rows: meta_toc_text, cav_hybrid_text, prompt_toc, prompt_abs)
  - data/interim/exp021_knn_sim.npz (Top-48 same-venue train-only neighbors from Stage-0 7B/8B cosine blend)

Run:
    .venv-gpu\\Scripts\\python.exe -m scripts.build_exp021_data
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import ROOT, load_all
from src.features_q10 import parse_doi

INTERIM = ROOT / "data" / "interim"
OA_PATH = ROOT / "data" / "external" / "openalex_all.jsonl"

EMB_BLEND = (
    ("emb20_qwen3_8b_sem.npz", 0.40),
    ("emb20_e5_mistral_7b_sem.npz", 0.30),
    ("emb20_bge_en_icl_7b_sem.npz", 0.30),
)
TOP_K = 48

OUT_COLS = [
    "id",
    "split",
    "orig_pos",
    "venue",
    "year",
    "label",
    "has_abs",
    "meta_toc_text",
    "cav_hybrid_text",
    "prompt_toc",
    "prompt_abs",
]


def _trunc_words(text: str, max_words: int) -> str:
    ws = str(text or "").split()
    if len(ws) <= max_words:
        return " ".join(ws)
    return " ".join(ws[:max_words]) + "..."


def _load_oa_meta() -> dict[int, dict]:
    out: dict[int, dict] = {}
    with open(OA_PATH, "r", encoding="utf-8") as fh:
        for line in fh:
            d = json.loads(line)
            pid = int(d["id"])
            pt = d.get("primary_topic") or {}
            pt_name = str(pt.get("name") or "").strip() if isinstance(pt, dict) else ""
            kws = [str(k).strip() for k in (d.get("keywords") or []) if str(k).strip()]
            topics = [str(t.get("name") or "").strip() for t in (d.get("topics") or []) if isinstance(t, dict)]
            merged_topics = []
            seen = set()
            for item in ([pt_name] if pt_name else []) + topics[:3] + kws[:6]:
                low = item.lower()
                if item and low not in seen:
                    seen.add(low)
                    merged_topics.append(item)
            out[pid] = {
                "matched": bool(d.get("matched", False)),
                "abstract": " ".join(str(d.get("abstract") or "").split()),
                "cited_by": d.get("cited_by_count"),
                "refs": d.get("referenced_works_count"),
                "pages": d.get("page_count"),
                "topics_str": "; ".join(merged_topics),
            }
    return out


def _extract_existing_topics(sem_text: str) -> str:
    for ln in str(sem_text).splitlines():
        if ln.startswith("Topics:"):
            return ln[len("Topics:") :].strip()
    return ""


def _build_texts() -> pd.DataFrame:
    tr, te = load_all(check=True)
    tr_copy = tr.copy()
    tr_copy["split"] = "train"
    tr_copy["orig_pos"] = -1
    te_copy = te.copy()
    te_copy["split"] = "test"
    te_copy["orig_pos"] = np.arange(len(te_copy), dtype=int)
    te_copy["label"] = 0

    raw_all = pd.concat([tr_copy, te_copy], ignore_index=True).sort_values("id").reset_index(drop=True)
    df20 = pd.read_csv(INTERIM / "exp020_texts.csv").set_index("id")
    oa_map = _load_oa_meta()

    # Exact proceedings position within (venue, year) sorted by official id
    raw_all["vy_pos"] = raw_all.groupby(["venue", "year"]).cumcount() + 1
    raw_all["vy_cnt"] = raw_all.groupby(["venue", "year"])["id"].transform("count")

    # Extract prev/next titles within (venue, year)
    titles = raw_all["title"].tolist()
    prev_titles = ["START"] * len(raw_all)
    next_titles = ["END"] * len(raw_all)
    for (_, _), g in raw_all.groupby(["venue", "year"], sort=False):
        idxs = g.index.tolist()
        for k, row_i in enumerate(idxs):
            if k > 0:
                prev_titles[row_i] = titles[idxs[k - 1]]
            if k + 1 < len(idxs):
                next_titles[row_i] = titles[idxs[k + 1]]

    meta_toc_list, cav_hyb_list, prompt_toc_list, prompt_abs_list = [], [], [], []
    has_abs_list, orig_pos_list = [], []

    for row_i, row in raw_all.iterrows():
        pid = int(row["id"])
        r20 = df20.loc[pid]
        has_abs = int(r20["has_abs"])
        orig_pos = int(r20["orig_pos"])
        has_abs_list.append(has_abs)
        orig_pos_list.append(orig_pos)

        venue = str(row["venue"])
        year = int(row["year"])
        pos = int(row["vy_pos"])
        cnt = int(row["vy_cnt"])
        pct = int(round(100.0 * pos / max(cnt, 1)))
        doi_vol, doi_num, doi_type = parse_doi(str(row["doi"]))
        doi_vol_short = str(doi_vol).split("/")[-1][:28] if doi_vol else "none"
        num_str = f"#{doi_num}" if doi_num >= 0 else ""

        oa = oa_map.get(pid, {})
        pages_v = oa.get("pages")
        cites_v = oa.get("cited_by")
        refs_v = oa.get("refs")
        pages_str = str(int(pages_v)) if (pages_v is not None and np.isfinite(pages_v)) else "?"
        cites_str = str(int(cites_v)) if (cites_v is not None and np.isfinite(cites_v)) else "?"
        refs_str = str(int(refs_v)) if (refs_v is not None and np.isfinite(refs_v)) else "?"

        authors = row["authors"] if isinstance(row["authors"], list) else []
        authors_str = ", ".join(authors) if authors else "Unknown"
        authors_short = ", ".join(authors[:4]) + (" et al." if len(authors) > 4 else "") if authors else "Unknown"

        topics_20 = _extract_existing_topics(str(r20["sem_full_text"]))
        topics_oa = str(oa.get("topics_str") or "")
        topics_str = topics_20 if len(topics_20) >= len(topics_oa) else topics_oa
        if not topics_str:
            topics_str = f"{venue} {year}"
        topics_short = _trunc_words(topics_str, 24)

        title = str(row["title"]).strip()
        p_prev = prev_titles[row_i]
        p_next = next_titles[row_i]
        abs_tag = "yes" if has_abs == 1 else "no"
        full_abs = str(oa.get("abstract") or "").strip() if has_abs == 1 else ""
        if has_abs == 1:
            assert full_abs, f"Missing OpenAlex abstract for has_abs=1 id={pid}"

        header = (
            f"Venue: {venue} ({year}) | Pos: {pos}/{cnt} ({pct}%) | "
            f"Src: {doi_type}{num_str} ({doi_vol_short}) | "
            f"Pages: {pages_str} | Cites: {cites_str} | Refs: {refs_str} | Abs: {abs_tag}"
        )
        toc_core = (
            f"{header}\n"
            f"Title: {title}\n"
            f"Authors: {authors_str}\n"
            f"Topics: {topics_str}\n"
            f'Neighbors: prev="{p_prev}" | next="{p_next}"'
        )
        cav_core = f"{toc_core}\nAbstract: {full_abs}" if has_abs == 1 else toc_core

        p_hdr = (
            f"[{venue.upper()} {year} | pos {pos}/{cnt} ({pct}%) | {doi_type} | "
            f"pages={pages_str} | cites={cites_str} | refs={refs_str}]"
        )
        p_toc = (
            f"{p_hdr}\n"
            f"Title: {title}\n"
            f"Authors: {authors_short}\n"
            f"Topics: {topics_short}\n"
            f'Adjacent: prev="{_trunc_words(p_prev, 14)}" | next="{_trunc_words(p_next, 14)}"'
        )
        abs_snip = _trunc_words(full_abs, 140) if has_abs == 1 else "unavailable"
        p_abs = f"{p_toc}\nAbstract: {abs_snip}"

        for s in (toc_core, cav_core, p_toc, p_abs):
            assert "TLDR:" not in s, f"TLDR leaked into id={pid}"

        meta_toc_list.append(toc_core)
        cav_hyb_list.append(cav_core)
        prompt_toc_list.append(p_toc)
        prompt_abs_list.append(p_abs)

    out = pd.DataFrame({
        "id": raw_all["id"].to_numpy(int),
        "split": raw_all["split"].astype(str),
        "orig_pos": np.asarray(orig_pos_list, dtype=int),
        "venue": raw_all["venue"].astype(str),
        "year": raw_all["year"].to_numpy(int),
        "label": raw_all["label"].to_numpy(int),
        "has_abs": np.asarray(has_abs_list, dtype=int),
        "meta_toc_text": meta_toc_list,
        "cav_hybrid_text": cav_hyb_list,
        "prompt_toc": prompt_toc_list,
        "prompt_abs": prompt_abs_list,
    })[OUT_COLS]

    assert len(out) == 3090
    assert int((out["has_abs"] == 1).sum()) == 2203
    assert int((out["has_abs"] == 0).sum()) == 887
    for c in ("meta_toc_text", "cav_hybrid_text", "prompt_toc", "prompt_abs"):
        assert out[c].notna().all()
        assert (out[c].astype(str).str.len() > 30).all()
        assert (~out[c].astype(str).str.contains("TLDR:", regex=False)).all()
    assert (~out["meta_toc_text"].astype(str).str.contains("\nAbstract:", regex=False)).all()
    assert (~out["prompt_toc"].astype(str).str.contains("\nAbstract:", regex=False)).all()
    ha1 = out["has_abs"].to_numpy(int) == 1
    assert out.loc[ha1, "cav_hybrid_text"].astype(str).str.contains("\nAbstract:", regex=False).all()
    assert (~out.loc[~ha1, "cav_hybrid_text"].astype(str).str.contains("\nAbstract:", regex=False)).all()

    te_sub = out[out["split"] == "test"].sort_values("orig_pos").reset_index(drop=True)
    assert len(te_sub) == 596
    assert np.array_equal(te_sub["orig_pos"].to_numpy(int), np.arange(596))
    assert np.array_equal(te_sub["id"].to_numpy(int), te["id"].to_numpy(int))
    return out


def _build_knn(df: pd.DataFrame) -> Path:
    df_s = df.sort_values("id").reset_index(drop=True)
    ids = df_s["id"].to_numpy(np.int64)
    venues = df_s["venue"].astype(str).to_numpy()
    is_train = (df_s["split"] == "train").to_numpy()
    n = len(df_s)

    sim_total = np.zeros((n, n), dtype=np.float32)
    for fname, w in EMB_BLEND:
        z = np.load(INTERIM / fname)
        z_ids = z["id"].astype(np.int64)
        idx_map = {int(pid): i for i, pid in enumerate(z_ids)}
        order = np.array([idx_map[int(pid)] for pid in ids], dtype=np.int64)
        emb = z["emb"][order].astype(np.float32)
        emb /= np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-9)
        sim_total += float(w) * (emb @ emb.T)

    # Candidate pool: strictly same venue AND split=='train' (never test!), never self
    top_idx = np.full((n, TOP_K), -1, dtype=np.int32)
    top_sim = np.full((n, TOP_K), -1.0, dtype=np.float32)
    for i in range(n):
        cand = np.where((venues == venues[i]) & is_train & (np.arange(n) != i))[0]
        assert len(cand) >= TOP_K, f"Venue {venues[i]} has only {len(cand)} train candidates < {TOP_K}"
        sc = sim_total[i, cand]
        ord_c = np.argsort(-sc, kind="mergesort")[:TOP_K]
        top_idx[i] = cand[ord_c].astype(np.int32)
        top_sim[i] = sc[ord_c].astype(np.float32)

    # Verify zero-leakage coverage across all 15 CV folds & all 596 test papers
    folds = pd.read_csv(INTERIM / "folds_15.csv")
    id_to_pos = {int(pid): i for i, pid in enumerate(ids)}
    min_fold_nb = TOP_K
    for (s, k), g in folds.groupby(["seed", "fold"]):
        va_set = set(g["id"].astype(int).tolist())
        va_scored = df_s[df_s["id"].isin(va_set) & (df_s["venue"] != "iclp")]
        for pid in va_scored["id"].astype(int):
            row_i = id_to_pos[pid]
            nbs = [int(ids[j]) for j in top_idx[row_i]]
            assert pid not in nbs, "Self in neighbor list"
            valid = [nid for nid in nbs if nid not in va_set]
            assert venues[id_to_pos[valid[0]]] == venues[row_i]
            min_fold_nb = min(min_fold_nb, len(valid))
    assert min_fold_nb >= 12, f"Too few non-val train neighbors in a fold: min={min_fold_nb}"

    te_rows = df_s[df_s["split"] == "test"]
    for pid in te_rows["id"].astype(int):
        row_i = id_to_pos[pid]
        for j in top_idx[row_i]:
            assert is_train[j], "Test row leaked into neighbor list!"
            assert venues[j] == venues[row_i], "Cross-venue neighbor leaked!"

    knn_path = INTERIM / "exp021_knn_sim.npz"
    np.savez_compressed(knn_path, ids=ids, top_idx=top_idx, top_sim=top_sim)
    print(f"Saved {knn_path} (shape={top_idx.shape}, min_fold_train_neighbors={min_fold_nb})")
    return knn_path


def main() -> int:
    df = _build_texts()
    out_csv = INTERIM / "exp021_texts.csv"
    df.to_csv(out_csv, index=False, lineterminator="\n", encoding="utf-8")
    print(f"Saved {out_csv} ({len(df)} rows)")
    for col in ("meta_toc_text", "cav_hybrid_text", "prompt_toc", "prompt_abs"):
        lens = df[col].astype(str).str.split().str.len()
        qs = [int(lens.quantile(q)) for q in (0.5, 0.9, 0.99, 1.0)]
        print(f"  {col:16s} words p50/p90/p99/max = {qs}")
    _build_knn(df)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
