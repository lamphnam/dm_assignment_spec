"""Build zero-leakage multi-view kNN neighbor index and metadata for EXP-019 (`kNN-In-Context`).

Outputs:
  - data/interim/exp019_knn_sim.npz (`ids`, `top_idx` (3090, 24), `top_sim` (3090, 24))
  - data/interim/exp019_meta.csv (`id, split, orig_pos, venue, year, label, has_abs, title, joint_abs_text`)

    .venv-gpu\\Scripts\\python.exe -m scripts.build_exp019_knn_pack
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.data import ROOT, load_all

INTERIM = ROOT / "data" / "interim"
TOP_K_STORE = 24


def _load_norm_emb(fname: str, id_key: str, target_ids: np.ndarray) -> np.ndarray:
    d = np.load(INTERIM / fname)
    eids = d[id_key].astype(np.int64)
    emb = d["emb"].astype(np.float32)
    pos_map = {int(v): p for p, v in enumerate(eids)}
    assert len(pos_map) == len(eids), f"Duplicate ids in {fname}"
    order = [pos_map[int(i)] for i in target_ids]
    out = emb[order]
    norms = np.linalg.norm(out, axis=1, keepdims=True).clip(min=1e-9)
    return out / norms


def main() -> int:
    tr, te = load_all(check=True)
    df18 = pd.read_csv(INTERIM / "exp018_texts.csv")
    df_folds = pd.read_csv(INTERIM / "folds_15.csv")

    assert len(df18) == 3090, f"Expected 3090 rows, got {len(df18)}"
    ids = df18["id"].to_numpy(np.int64)

    title_map: dict[int, str] = {}
    for df_src in (tr, te):
        for pid, ttl in zip(df_src["id"].to_numpy(int), df_src["title"].fillna("").astype(str)):
            clean_ttl = " ".join(ttl.split()).strip()
            title_map[int(pid)] = clean_ttl if clean_ttl else "Untitled paper"

    titles = [title_map[int(i)] for i in ids]
    meta = df18[["id", "split", "orig_pos", "venue", "year", "label", "has_abs", "joint_abs_text"]].copy()
    meta.insert(7, "title", titles)

    # Strictly label-free multi-view cosine similarity from frozen pretrained encoders
    e_q4 = _load_norm_emb("emb_exp008_qwen3_4b.npz", "id", ids)
    e_m3 = _load_norm_emb("emb_exp008_bge_m3.npz", "id", ids)
    e_sp = _load_norm_emb("emb_oa_specter2.npz", "ids", ids)

    sim_mat = 0.45 * (e_q4 @ e_q4.T) + 0.35 * (e_m3 @ e_m3.T) + 0.20 * (e_sp @ e_sp.T)
    assert np.isfinite(sim_mat).all(), "Non-finite cosine similarities"

    is_train = (meta["split"].astype(str) == "train").to_numpy()
    non_train_mask = ~is_train

    top_idx = np.zeros((len(ids), TOP_K_STORE), dtype=np.int16)
    top_sim = np.zeros((len(ids), TOP_K_STORE), dtype=np.float16)

    for i in range(len(ids)):
        row_s = sim_mat[i].copy()
        row_s[non_train_mask] = -1e9
        row_s[i] = -1e9
        cand = np.argpartition(-row_s, TOP_K_STORE)[:TOP_K_STORE]
        cand = cand[np.argsort(-row_s[cand], kind="mergesort")]
        top_idx[i] = cand.astype(np.int16)
        top_sim[i] = row_s[cand].astype(np.float16)

    # Integrity & zero-leakage verification across all 15 folds
    assert (is_train[top_idx]).all(), "Non-train index leaked into top_idx!"
    for i in range(len(ids)):
        assert i not in top_idx[i], f"Self-index {i} leaked into top_idx[{i}]!"
    assert np.isfinite(top_sim).all(), "Non-finite top_sim"

    id_to_pos = {int(pid): pos for pos, pid in enumerate(ids)}
    min_valid_all = TOP_K_STORE
    for s in (0, 1, 2):
        for k in range(5):
            va_ids = set(df_folds.loc[(df_folds["seed"] == s) & (df_folds["fold"] == k), "id"].to_numpy(int))
            va_pos = {id_to_pos[int(pid)] for pid in va_ids}
            for i in range(len(ids)):
                if not is_train[i]:
                    continue
                valid_cnt = sum(1 for nbr in top_idx[i].tolist() if nbr not in va_pos)
                if valid_cnt < min_valid_all:
                    min_valid_all = valid_cnt
    assert min_valid_all >= 6, f"Insufficient in-fold neighbors: min_valid_all={min_valid_all} < 6"

    te_sub = meta[meta["split"] == "test"].sort_values("orig_pos").reset_index(drop=True)
    assert len(te_sub) == 596 and np.array_equal(te_sub["id"].to_numpy(np.int64), te["id"].to_numpy(np.int64))

    out_meta = INTERIM / "exp019_meta.csv"
    out_npz = INTERIM / "exp019_knn_sim.npz"
    meta.to_csv(out_meta, index=False, lineterminator="\n", encoding="utf-8")
    np.savez_compressed(out_npz, ids=ids, top_idx=top_idx, top_sim=top_sim)

    print(f"Saved {out_meta} ({len(meta)} rows, cols={list(meta.columns)})")
    print(f"Saved {out_npz} (top_idx={top_idx.shape}, min_in_fold_valid={min_valid_all}/24)")
    print(f"Mean top-1..5 train sims on Test: {np.round(top_sim[~is_train, :5].astype(np.float32).mean(axis=0), 4)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
