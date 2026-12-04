"""Build Semantic Scholar enriched texts and zero-leakage per-fold kNN retrieval pack for EXP-012.

    .venv-gpu\\Scripts\\python.exe -m scripts.pack_exp012_kaggle

Outputs:
  - data/interim/exp012_texts_s2.csv       (3,090 rows: Train + Test with OA + S2 abstract/TLDR/metadata)
  - data/interim/exp012_knn_neighbors.csv  (6,710 rows: 6,114 non-iclp 15-fold OOF + 596 Test, strictly zero-leakage)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from research.ens_compare import exp004
from scripts.pack_exp008_kaggle import _build_unsupervised_q10_ctx, _cap_words, _fmt_authors
from src.data import ROOT, load_all
from src.features_openalex import format_topics_text, load_oa_records

DATA_EXT = ROOT / "data" / "external"
DATA_INTERIM = ROOT / "data" / "interim"


def _clean_str(val) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return ""
    return " ".join(str(val).split()).strip()


def _load_s2_jsonl(path: Path) -> dict[int, dict]:
    out: dict[int, dict] = {}
    if not path.is_file():
        return out
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rec = json.loads(line)
                out[int(rec["id"])] = rec
    return out


def _fmt_list_field(val) -> str:
    if not val:
        return ""
    if isinstance(val, (list, tuple)):
        items = [_clean_str(x) for x in val if _clean_str(x)]
        return ", ".join(items)
    return _clean_str(val)


def _l2_normalize(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return x / norms


def build_texts_s2(tr: pd.DataFrame, te: pd.DataFrame) -> pd.DataFrame:
    oa_map = load_oa_records()
    s2_tr = _load_s2_jsonl(DATA_EXT / "s2_train.jsonl")
    s2_te = _load_s2_jsonl(DATA_EXT / "s2_test.jsonl")
    assert set(s2_te.keys()).issubset(set(te["id"].astype(int))), "s2_test.jsonl contains unknown IDs!"
    s2_map = {**s2_tr, **s2_te}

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
        oa_rec = oa_map.get(pid) or {}
        s2_rec = s2_map.get(pid) or {}

        title = _clean_str(r.title)
        venue = str(r.venue).strip()
        year = int(r.year)
        authors_str = _fmt_authors(r.authors)
        topics_str = format_topics_text(oa_rec, max_topics=3, max_kw=5) or f"{venue} {year}"

        oa_abs = _clean_str(oa_rec.get("abstract"))
        s2_abs = _clean_str(s2_rec.get("abstract"))
        s2_tldr = _clean_str(s2_rec.get("tldr"))
        best_abs = oa_abs if oa_abs else s2_abs

        has_abs_oa = int(bool(oa_abs))
        has_abs_s2 = int(bool(s2_abs))
        has_tldr = int(bool(s2_tldr))
        has_any_text = int(bool(best_abs or s2_tldr))

        s2_fields = _fmt_list_field(s2_rec.get("fieldsOfStudy"))
        s2_pubtypes = _fmt_list_field(s2_rec.get("publicationTypes"))
        raw_cites = s2_rec.get("citationCount")
        s2_cites = int(raw_cites) if raw_cites is not None and not pd.isna(raw_cites) else -1

        sem_lines = [
            f"Venue: {venue} ({year})",
            f"Title: {title}",
            f"Authors: {authors_str}",
            f"Topics: {topics_str}",
        ]
        if s2_fields:
            sem_lines.append(f"Fields: {s2_fields}")
        if s2_tldr:
            sem_lines.append(f"TLDR: {s2_tldr}")
        if best_abs:
            sem_lines.append(f"Abstract: {_cap_words(best_abs, max_words=240)}")
        sem_text_s2 = "\n".join(sem_lines)

        decile, dtype, prev_t, next_t = ctx_map[pid]
        prefix = f"Proceedings: {venue} {year} | Decile {decile}/10 | DOI {dtype} | Prev: {prev_t} | Next: {next_t}"
        joint_text_s2 = f"{prefix}\n{sem_text_s2}"

        snippet = s2_tldr if s2_tldr else (_cap_words(best_abs, max_words=30) if best_abs else topics_str)
        short_card = _cap_words(f"[{venue} {year}] {title} | {snippet}", max_words=55)

        rows.append(
            {
                "id": pid,
                "split": str(r.split),
                "orig_pos": int(r.orig_pos),
                "venue": venue,
                "year": year,
                "label": int(r.label),
                "title": title,
                "authors_str": authors_str,
                "topics_str": topics_str,
                "oa_abs": oa_abs,
                "s2_abs": s2_abs,
                "s2_tldr": s2_tldr,
                "best_abs": best_abs,
                "has_abs_oa": has_abs_oa,
                "has_abs_s2": has_abs_s2,
                "has_tldr": has_tldr,
                "has_any_text": has_any_text,
                "s2_fields": s2_fields,
                "s2_pubtypes": s2_pubtypes,
                "s2_cites": s2_cites,
                "sem_text_s2": sem_text_s2,
                "joint_text_s2": joint_text_s2,
                "short_card": short_card,
            }
        )

    df_txt = pd.DataFrame(rows)
    assert len(df_txt) == 3090 and df_txt["id"].is_unique
    assert (df_txt["split"] == "train").sum() == 2494 and (df_txt["split"] == "test").sum() == 596
    te_sorted = df_txt.loc[df_txt["split"] == "test"].sort_values("orig_pos")
    assert np.array_equal(te_sorted["id"].to_numpy(int), te["id"].to_numpy(int)), "Test orig_pos mismatch!"
    assert df_txt["sem_text_s2"].str.len().gt(0).all()
    assert df_txt["joint_text_s2"].str.len().gt(0).all()
    assert df_txt["short_card"].str.len().gt(0).all()

    out_path = DATA_INTERIM / "exp012_texts_s2.csv"
    df_txt.to_csv(out_path, index=False)
    print(f"Saved {out_path.relative_to(ROOT)} ({len(df_txt)} rows, {out_path.stat().st_size / 1e6:.2f} MB)", flush=True)
    for sp in ("train", "test"):
        sub = df_txt[df_txt["split"] == sp]
        print(
            f"  {sp:5s} ({len(sub)}): oa_abs={sub['has_abs_oa'].mean():.1%} | "
            f"s2_abs={sub['has_abs_s2'].mean():.1%} | s2_tldr={sub['has_tldr'].mean():.1%} | "
            f"any_text={sub['has_any_text'].mean():.1%}",
            flush=True,
        )
    return df_txt


def _load_aligned_embeddings(ordered_ids: np.ndarray) -> np.ndarray:
    qwen_npz = np.load(DATA_INTERIM / "emb_exp008_qwen3_4b.npz")
    sp_npz = np.load(DATA_INTERIM / "emb_oa_specter2.npz")

    q_id_to_idx = {int(pid): idx for idx, pid in enumerate(qwen_npz["id"].astype(int))}
    s_id_to_idx = {int(pid): idx for idx, pid in enumerate(sp_npz["ids"].astype(int))}
    assert len(q_id_to_idx) == 3090 and len(s_id_to_idx) == 3090

    q_idx = [q_id_to_idx[int(pid)] for pid in ordered_ids]
    s_idx = [s_id_to_idx[int(pid)] for pid in ordered_ids]

    q_emb = _l2_normalize(qwen_npz["emb"][q_idx].astype(np.float32))
    s_emb = _l2_normalize(sp_npz["emb"][s_idx].astype(np.float32))
    comb = np.concatenate([0.6 * q_emb, 0.4 * s_emb], axis=1).astype(np.float32)
    return _l2_normalize(comb)


def _format_neighbors(
    target_ids: np.ndarray,
    cand_ids: np.ndarray,
    sim_mat: np.ndarray,
    k: int,
) -> tuple[list[str], list[str], list[list[int]]]:
    """Extract top-k neighbors per target row from candidate pool and similarity matrix."""
    # argpartition if large, then exact sort
    k_eff = min(k, len(cand_ids))
    ids_out, sims_out, raw_lists = [], [], []
    for row_idx in range(len(target_ids)):
        sims = sim_mat[row_idx]
        if len(cand_ids) > k_eff:
            top_local = np.argpartition(-sims, k_eff - 1)[:k_eff]
            top_local = top_local[np.argsort(-sims[top_local], kind="stable")]
        else:
            top_local = np.argsort(-sims, kind="stable")
        picked = [int(cand_ids[j]) for j in top_local]
        picked_s = [f"{float(sims[j]):.4f}" for j in top_local]
        ids_out.append("|".join(map(str, picked)))
        sims_out.append("|".join(picked_s))
        raw_lists.append(picked)
    return ids_out, sims_out, raw_lists


def build_knn_neighbors(tr: pd.DataFrame, te: pd.DataFrame, df_txt: pd.DataFrame) -> pd.DataFrame:
    df_folds = pd.read_csv(DATA_INTERIM / "folds_15.csv")
    _, E4 = exp004()

    all_ids = df_txt["id"].to_numpy(int)
    id_to_pos = {int(pid): idx for idx, pid in enumerate(all_ids)}
    E = _load_aligned_embeddings(all_ids)

    tr_ids = tr["id"].to_numpy(int)
    tr_labels = dict(zip(tr_ids, tr["label"].to_numpy(int)))
    tr_venues = dict(zip(tr_ids, tr["venue"].astype(str)))
    non_iclp_set = {pid for pid, v in tr_venues.items() if v != "iclp"}

    val_non_iclp = df_folds[df_folds["id"].isin(non_iclp_set)]
    assert pd.MultiIndex.from_frame(val_non_iclp[["seed", "fold", "id"]]).sort_values().equals(
        E4.index.sort_values()
    ), "folds_15 non_iclp does not match E4.index!"

    rows = []
    tr_id_set = set(map(int, tr_ids))

    # 15 outer folds (6,114 non-iclp targets)
    for (seed, fold), g in df_folds.groupby(["seed", "fold"], sort=True):
        iv_ids = g["id"].to_numpy(int)
        iv_set = set(map(int, iv_ids))
        target_ids = np.array([int(pid) for pid in iv_ids if pid in non_iclp_set], dtype=int)
        ia_ids = np.array([int(pid) for pid in tr_ids if pid not in iv_set], dtype=int)

        pos_mask = np.array([tr_labels[int(pid)] >= 4 for pid in ia_ids], dtype=bool)
        neg_mask = np.array([tr_labels[int(pid)] == 1 for pid in ia_ids], dtype=bool)
        ia_pos_ids = ia_ids[pos_mask]
        ia_neg_ids = ia_ids[neg_mask]

        E_t = E[[id_to_pos[pid] for pid in target_ids]]
        E_ia = E[[id_to_pos[pid] for pid in ia_ids]]
        E_pos = E[[id_to_pos[pid] for pid in ia_pos_ids]]
        E_neg = E[[id_to_pos[pid] for pid in ia_neg_ids]]

        S_all = E_t @ E_ia.T
        S_pos = E_t @ E_pos.T
        S_neg = E_t @ E_neg.T

        t6_ids, t6_sims, t6_raw = _format_neighbors(target_ids, ia_ids, S_all, 6)
        p4_ids, p4_sims, p4_raw = _format_neighbors(target_ids, ia_pos_ids, S_pos, 4)
        n4_ids, n4_sims, n4_raw = _format_neighbors(target_ids, ia_neg_ids, S_neg, 4)

        for idx, pid in enumerate(target_ids):
            pid_int = int(pid)
            assert pid_int not in t6_raw[idx] and pid_int not in p4_raw[idx] and pid_int not in n4_raw[idx]
            assert set(t6_raw[idx]).isdisjoint(iv_set)
            assert set(p4_raw[idx]).isdisjoint(iv_set)
            assert set(n4_raw[idx]).isdisjoint(iv_set)
            assert all(tr_labels[n] >= 4 for n in p4_raw[idx])
            assert all(tr_labels[n] == 1 for n in n4_raw[idx])
            assert set(t6_raw[idx]).issubset(tr_id_set)

            t6_lbls = "|".join(str(tr_labels[n]) for n in t6_raw[idx])
            rows.append(
                {
                    "seed": int(seed),
                    "fold": int(fold),
                    "id": pid_int,
                    "label": int(tr_labels[pid_int]),
                    "top6_ids": t6_ids[idx],
                    "top6_sims": t6_sims[idx],
                    "top6_labels": t6_lbls,
                    "pos4_ids": p4_ids[idx],
                    "pos4_sims": p4_sims[idx],
                    "neg4_ids": n4_ids[idx],
                    "neg4_sims": n4_sims[idx],
                }
            )

    # Full Test (596 targets, exact Test.csv order, seed=-1, fold=-1)
    te_ids = te["id"].to_numpy(int)
    pos_mask_all = np.array([tr_labels[int(pid)] >= 4 for pid in tr_ids], dtype=bool)
    neg_mask_all = np.array([tr_labels[int(pid)] == 1 for pid in tr_ids], dtype=bool)
    ia_pos_all = tr_ids[pos_mask_all]
    ia_neg_all = tr_ids[neg_mask_all]

    E_te = E[[id_to_pos[int(pid)] for pid in te_ids]]
    E_tr = E[[id_to_pos[int(pid)] for pid in tr_ids]]
    E_tr_pos = E[[id_to_pos[int(pid)] for pid in ia_pos_all]]
    E_tr_neg = E[[id_to_pos[int(pid)] for pid in ia_neg_all]]

    t6_ids, t6_sims, t6_raw = _format_neighbors(te_ids, tr_ids, E_te @ E_tr.T, 6)
    p4_ids, p4_sims, p4_raw = _format_neighbors(te_ids, ia_pos_all, E_te @ E_tr_pos.T, 4)
    n4_ids, n4_sims, n4_raw = _format_neighbors(te_ids, ia_neg_all, E_te @ E_tr_neg.T, 4)

    for idx, pid in enumerate(te_ids):
        pid_int = int(pid)
        assert pid_int not in t6_raw[idx] and pid_int not in p4_raw[idx] and pid_int not in n4_raw[idx]
        assert set(t6_raw[idx]).issubset(tr_id_set)
        assert all(tr_labels[n] >= 4 for n in p4_raw[idx])
        assert all(tr_labels[n] == 1 for n in n4_raw[idx])
        t6_lbls = "|".join(str(tr_labels[n]) for n in t6_raw[idx])
        rows.append(
            {
                "seed": -1,
                "fold": -1,
                "id": pid_int,
                "label": -1,
                "top6_ids": t6_ids[idx],
                "top6_sims": t6_sims[idx],
                "top6_labels": t6_lbls,
                "pos4_ids": p4_ids[idx],
                "pos4_sims": p4_sims[idx],
                "neg4_ids": n4_ids[idx],
                "neg4_sims": n4_sims[idx],
            }
        )

    df_knn = pd.DataFrame(rows)
    assert len(df_knn) == 6710, f"Expected 6710 rows, got {len(df_knn)}"
    assert (df_knn["seed"] >= 0).sum() == 6114
    assert (df_knn["seed"] == -1).sum() == 596
    assert np.array_equal(df_knn.loc[df_knn["seed"] == -1, "id"].to_numpy(int), te_ids)

    out_path = DATA_INTERIM / "exp012_knn_neighbors.csv"
    df_knn.to_csv(out_path, index=False)
    print(f"Saved {out_path.relative_to(ROOT)} ({len(df_knn)} rows, {out_path.stat().st_size / 1e6:.2f} MB)", flush=True)
    return df_knn


def main() -> int:
    tr, te = load_all(check=True)
    df_txt = build_texts_s2(tr, te)
    df_knn = build_knn_neighbors(tr, te, df_txt)
    print(f"PACK EXP-012 DONE: texts={len(df_txt)}, knn={len(df_knn)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
