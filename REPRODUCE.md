# Full End-to-End Reproduction Guide (`EXP-001` → `EXP-020 v2`)

This runbook describes how to reproduce the final submissions starting from a clean clone and the raw Kaggle competition files:

| Role | File | Public LB | SHA-256 |
|---|---|---:|---|
| **Final best** | `submissions/exp019_v1.csv` | `0.68095` | `425852384ea38810314510b7656bb752bcf6168251fee5f57ffda67170b249ef` |
| Top-3 #2 | `submissions/exp020_v2.csv` | `0.68087` | `8a2ad2e38a4d9bd11a5b5c15179b29fa2b3a569e16cc55df3b3d5b921c78752e` |
| Top-3 #3 | `submissions/exp018_v3.csv` | `0.68086` | `602772a2d39b991f9154b51680b3a9b595148081166bc0e70841331905205552` |

> **Fast check:** If you already have the trained 15-fold OOF/test artifacts under `outputs/research/` and `data/interim/exp018_texts.csv`, skip directly to **Stage 11** (`python -m scripts.reproduce_final`).
>
> **Kaggle stages:** each Kaggle notebook expects a private Kaggle dataset containing the repository's `scripts/` and `tools/` folders plus the `data/interim/` files listed for that stage. Notebooks run on the default Kaggle GPU image (it provides `accelerate`, needed for `device_map="auto"` in Stage 10). Download the kernel outputs and copy the listed OOF CSVs and `test_pred_*.npz` files into `outputs/research/`.

---

## Stage 0 — Environment & Competition Data

1. **Create virtual environment & install pinned dependencies:**
   ```powershell
   # CPU environment (sufficient for Stage 0, 1, 3, and Stage 11 ensembling)
   python -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt

   # GPU environment (required if running Transformer fine-tuning locally instead of Kaggle T4 x2)
   python -m venv .venv-gpu
   .\.venv-gpu\Scripts\python.exe -m pip install -r requirements-gpu.txt
   ```

2. **Download official Kaggle competition data into `data/raw/`:**
   - Download `assignment-data-mining-261.zip` from `https://www.kaggle.com/competitions/assignment-data-mining-261/data` using your Kaggle account (or `kaggle competitions download -c assignment-data-mining-261 -p data/raw`).
   - Extract `train.csv`, `Test.csv`, and `Submission.csv` into `data/raw/`.

3. **Verify data integrity & official metric scorer:**
   ```powershell
   python -m scripts.check_data
   python tools/inspect_data.py data/raw
   python tools/score.py selftest
   ```

---

## Stage 1 — CPU Baselines (`EXP-001` → `EXP-003`)

- **Hardware:** CPU only (~3 minutes total).
- **Produces:** `submissions/exp001_venue_mean.csv`, `submissions/exp002_logreg_text.csv`, `submissions/exp003_embed_v1.csv`, and corresponding `outputs/<name>/report.json`.

```powershell
python -m scripts.run_experiment --model venue_mean --name exp001_venue_mean
python -m scripts.run_experiment --model logreg_text --name exp002_logreg_text
python -m scripts.run_experiment --model embed_v1 --name exp003_embed_v1
```
*(Note: `EXP-003` downloads `all-MiniLM-L6-v2`, `all-mpnet-base-v2`, and `allenai-specter` from HuggingFace on first run and caches embeddings in `data/interim/`.)*

---

## Stage 2 — Fine-Tuned Title Encoders (`EXP-004`)

- **Hardware:** Single GPU (~1–2 hours total across 15 folds × 4 encoders).
- **Produces:** `outputs/research/finetune_{minilm,mpnet,specter,scincl}*_oof.pkl` and `outputs/exp004_ft_ens_v1/test_predictions.npz`.

Run 15-fold fine-tuning for the 4 encoders (`research/finetune_cv.py`), then assemble `exp004_ft_ens_v1`:
```powershell
python -m research.finetune_cv --enc minilm --methods ce --seeds 0
python -m research.finetune_cv --enc minilm --methods ce5 --seeds 0
python -m research.finetune_cv --enc minilm --methods ce ce5 --seeds 1 2 --out finetune_minilm_s12

python -m research.finetune_cv --enc mpnet --methods ce --seeds 0 --out finetune_mpnet_ce
python -m research.finetune_cv --enc mpnet --methods ce5 --seeds 0 --out finetune_mpnet_ce5
python -m research.finetune_cv --enc mpnet --methods ce ce5 --seeds 1 2 --out finetune_mpnet_s12

python -m research.finetune_cv --enc specter --methods ce --seeds 0 --out finetune_specter_ce
python -m research.finetune_cv --enc specter --methods ce --seeds 1 2 --out finetune_specter_s12

python -m research.finetune_cv --enc scincl --methods ce --seeds 0 --out finetune_scincl_ce
python -m research.finetune_cv --enc scincl --methods ce --seeds 1 2 --out finetune_scincl_s12

python -m scripts.finalize_from_oof --model ft_ens_v1 --name exp004_ft_ens_v1
```

---

## Stage 3 — Public External Metadata Acquisition

- **Hardware:** CPU + Internet (~15–25 minutes).
- **Produces:** `data/external/openalex_all.jsonl`, `data/external/s2_train.jsonl`, `data/external/s2_test.jsonl`.

```powershell
python -m scripts.fetch_openalex
python -m research.fetch_s2 train
python -m research.fetch_s2 test --i-asked-q07
```

---

## Stage 4 — Context-Aware Ordinal Encoders (`EXP-006`)

- **Hardware:** Kaggle GPU T4 × 2 (or Colab/local GPU, ~3 hours).
- **Notebook / Script:** [`notebooks/kaggle_exp006.ipynb`](notebooks/kaggle_exp006.ipynb) / [`scripts/colab_train_ordinal.py`](scripts/colab_train_ordinal.py).
- **Produces in `outputs/research/`:**
  - `ft_ord_ctx_{roberta_base,roberta_large,specter2}_oof.pkl`
  - `test_pred_ft_ord_ctx_{roberta_base,roberta_large,specter2}.npz`

Train the 3 context-aware ordinal models (`specter2`, `roberta_base`, `roberta_large`), place their OOF `.pkl` and `test_pred_*.npz` files into `outputs/research/`, and optionally verify `EXP-006`:
```powershell
python -m scripts.blend_exp006_local --dry-run
```

---

## Stage 5 — OpenAlex Abstract Encoder & Reference-Graph kNN (`EXP-007`)

- **Hardware:** CPU packing + Kaggle T4 × 2 (~1.5 hours) + CPU graph kNN (~2 minutes).
- **Scripts / Notebook:** `scripts/pack_exp007_kaggle.py`, `notebooks/kaggle_exp007.ipynb` (`scripts/kaggle_train_abs_ordinal.py`), `research/exp007_graph_cv.py`.
- **Produces in `outputs/research/`:**
  - `exp007_abs_specter2_oof.csv` + `test_pred_exp007_abs_specter2.npz`
  - `exp007_oa_ref_knn_oof.pkl` + `test_pred_exp007_oa_ref_knn.npz`

```powershell
python -m scripts.pack_exp007_kaggle
# Upload co3029_exp007_kaggle_dataset.zip as a private Kaggle dataset and run notebooks/kaggle_exp007.ipynb
# Place downloaded exp007_abs_specter2_oof.csv & test_pred_exp007_abs_specter2.npz in outputs/research/

python -m research.exp007_graph_cv --save-oof
python -m scripts.blend_exp007_local --dry-run

# OpenAlex abstract embedding caches data/interim/emb_oa_{specter2,scincl,bge_large}.npz
# (needed by Stage 6 pack_exp012_kaggle and Stage 9 build_exp019_knn_pack). The caches are written
# first; you can stop the script once "cached -> emb_oa_bge_large.npz" is printed. The rest of the
# script is the EXP-007 abstract ablation and is not needed for the final.
python -m research.exp007_abstract_cv
```

---

## Stage 6 — Joint Q-10 + Abstract Encoders & S2 Embeddings (`EXP-008`, `EXP-011`, `EXP-012a`, `EXP-013`)

- **Hardware:** Kaggle T4 × 2 (~8–10 hours total across notebooks) + CPU (~5 minutes).
- **Produces:**
  - `data/interim/folds_15.csv`, `data/interim/exp008_texts.csv`, `data/interim/exp012_texts_s2.csv`
  - `data/interim/emb_exp008_*.npz` and `data/interim/emb_exp013_*_s2.npz`
  - `outputs/research/{joint_pl_specter2,joint_pl_bge_large,joint_e5_large}_oof.csv` + `test_pred_*.npz`
  - `outputs/research/exp012a_s2_text_lin_oof.pkl` + `test_pred_exp012a_s2_text_lin.npz`
  - `outputs/research/exp013_embed_q10_s2_v2_iw_oof.pkl` + `test_pred_exp013_embed_q10_s2_v2_iw.npz`

1. **Pack `EXP-008` texts & extract LLM/BGE embeddings:**
   ```powershell
   python -m scripts.pack_exp008_kaggle
   # Run notebooks/kaggle_exp008.ipynb (scripts/kaggle_extract_llm_emb.py) -> emb_exp008_*.npz in data/interim/
   ```
2. **Train `EXP-011` Joint Q-10 + Abstract encoders (5 Stage-1 models -> pseudo-labels -> Stage-2 PL):**
   - Run `notebooks/kaggle_exp011_joint_pl.ipynb` (`scripts/kaggle_train_joint_pl.py`) on `co3029_exp008_kaggle_dataset.zip`.
   - Copy `joint_pl_specter2`, `joint_pl_bge_large`, `joint_e5_large` (and `joint_specter2`, `joint_bge_large`, needed as teacher inputs in Stage 7) OOF CSVs and `test_pred_*.npz` into `outputs/research/`.
3. **Train `EXP-012a` S2 text linear model & `EXP-013` S2 embeddings:**
   ```powershell
   python -m research.exp012a_s2_tabular_cv
   python -m scripts.pack_exp012_kaggle
   # Run Stage 0 of notebooks/kaggle_exp013_s2_iw_suite.ipynb -> emb_exp013_{qwen3_4b,bge_m3,specter2}_s2.npz in data/interim/
   python -m research.exp013_audit_local
   ```

---

## Stage 7 — Fold-Isolated Teacher & Importance-Weighted `ctx` + `BGE-M3` (`EXP-016`)

- **Hardware:** CPU (~2 minutes) + Kaggle T4 × 2 (~7 hours).
- **Produces:**
  - `data/interim/exp015_pseudo/` (15 fold-isolated pseudo-label `.npy` arrays)
  - `data/interim/exp016_texts.csv`
  - `outputs/research/{ctx_iw_e5_large,ctx_iw_bge_m3,ctx_iw_specter2,ctx_iw_scibert,ctx_iw_bge_large,joint_iw_bge_m3}_oof.csv` + `test_pred_*.npz`

```powershell
python -m scripts.build_exp015_teacher_pseudo
python -m scripts.build_exp016_texts
# Package data/interim/{folds_15.csv,exp016_texts.csv,exp015_pseudo/} into a Kaggle dataset
# and run notebooks/kaggle_exp016_ctx_bge.ipynb (scripts/kaggle_exp016_ctx_bge.py)
# Copy the 6 OOF CSVs + test_pred_*.npz into outputs/research/
```

---

## Stage 8 — Multi-Architecture Retrieval Encoders (`EXP-017` & `EXP-018`)

- **Hardware:** Kaggle T4 × 2 (~6.5 hours for `EXP-017`, ~9.5 hours for `EXP-018`).
- **Produces:**
  - `data/interim/exp017_texts.csv` and `data/interim/exp018_texts.csv`
  - `outputs/research/{rich_hard_bge_m3,rich_hard_gte_large,rich_hard_arctic_l_v2,rich_hard_me5_large,rich_hard_qwen3_06b}_oof.csv` + `test_pred_*.npz`
  - `outputs/research/{j18_e5_large,j18_gte_large,j18_specter2}_oof.csv` + `test_pred_*.npz`

```powershell
python -m scripts.build_exp017_texts
# Package data/interim/{folds_15.csv,exp017_texts.csv} and run notebooks/kaggle_exp017_multiarch.ipynb
# Copy the 5 rich_hard_* OOF CSVs + test_pred_*.npz into outputs/research/

python -m scripts.build_exp018_texts
# Package data/interim/{folds_15.csv,exp018_texts.csv} and run notebooks/kaggle_exp018_joint_multiarch.ipynb
# Copy j18_e5_large, j18_gte_large, j18_specter2 OOF CSVs + test_pred_*.npz into outputs/research/
```

---

## Stage 9 — kNN-in-Context Retrieval-Augmented Cross-Encoder (`EXP-019`)

- **Hardware:** CPU (~1 minute) + Kaggle T4 × 2 (~9.3 hours for all 6 presets; only `knn19_specter2` is used in the final).
- **Inputs:** `data/interim/exp018_texts.csv`, `data/interim/folds_15.csv`, `data/interim/emb_exp008_qwen3_4b.npz`, `data/interim/emb_exp008_bge_m3.npz` (Stage 6), `data/interim/emb_oa_specter2.npz` (Stage 5).
- **Produces:**
  - `data/interim/exp019_meta.csv`, `data/interim/exp019_knn_sim.npz` (top-24 label-free training neighbors per paper, `0.45 * Qwen3-4B + 0.35 * BGE-M3 + 0.20 * OpenAlex SPECTER2` cosine)
  - `outputs/research/knn19_specter2_oof.csv` + `test_pred_knn19_specter2.npz`

```powershell
python -m scripts.build_exp019_knn_pack
# Package scripts/, tools/ and data/interim/{exp019_meta.csv,exp019_knn_sim.npz,folds_15.csv} as a private
# Kaggle dataset and run notebooks/kaggle_exp019_knn_ctx.ipynb (scripts/kaggle_exp019_knn_ctx.py).
# Copy knn19_specter2_oof.csv + test_pred_knn19_specter2.npz into outputs/research/

# Optional: rebuild the final-best CSV directly (refuses to overwrite an existing submissions/exp019_v1.csv)
python -m scripts.build_exp019_submission
```

At training and inference time, `kaggle_exp019_knn_ctx.py` only inserts neighbors that belong to the current fold's training split (at most 4, `min_valid = 10/24`), so validation and test labels never enter the input text.

---

## Stage 10 — 4B–8B LLM Embeddings & Full-Abstract Encoders (`EXP-020`)

- **Hardware:** CPU (~1 minute) + Kaggle T4 × 2 (~9.9 hours) + CPU.
- **Inputs:** `data/external/openalex_all.jsonl` (Stage 3), `data/interim/exp008_texts.csv` (Stage 6), `data/interim/folds_15.csv`.
- **Produces:**
  - `data/interim/exp020_texts.csv` (untruncated OpenAlex abstracts, 0% S2-TLDR)
  - `data/interim/emb20_{qwen3_8b_sem,qwen3_8b_joint,e5_mistral_7b_sem,e5_mistral_7b_joint,bge_en_icl_7b_sem,qwen3_4b_sem,qwen3_4b_joint}.npz`
  - `outputs/research/{sem20_arctic_l_v2,j20_qwen3_06b_lora}_oof.csv` + `test_pred_*.npz`
  - `outputs/research/exp020_embed_q10_8b_iw_oof.pkl` + `test_pred_exp020_embed_q10_8b_iw.npz`

```powershell
python -m scripts.build_exp020_texts
# Package scripts/, tools/ and data/interim/{exp020_texts.csv,folds_15.csv} as a private Kaggle dataset and run
# notebooks/kaggle_exp020_final_boss.ipynb (scripts/kaggle_exp020_final_boss.py).
# Copy the 7 emb20_*.npz files into data/interim/ and the sem20_arctic_l_v2 / j20_qwen3_06b_lora
# OOF CSVs + test_pred_*.npz into outputs/research/

# Fold-isolated, importance-weighted LogReg on the 4B-8B embeddings (CPU). It also trains the
# exp020_llm8b_* models used only by the non-final exp020_v1.
python -m research.exp020_llm_emb_cv

# Optional: rebuild the Top-3 #2 CSV directly (refuses to overwrite an existing submissions/exp020_v2.csv)
python -m scripts.build_exp020_v2_submission
```

---

## Stage 11 — Final Ensemble, Local CV Audit & Byte-Exact SHA-256 Verification

- **Hardware:** CPU only (~1 minute).
- **Produces:** `outputs/reproduced/{exp016_v1,exp017_v1,exp018_v3,exp018_v4,exp019_v1,exp020_v2}.csv` and `outputs/reproduced/reproduction_summary.json`. `submissions/` is never written.

```powershell
python -m scripts.reproduce_final              # full reproduction
python -m scripts.reproduce_final --check-only # data checksums + scorer self-test + artifact check only
```

The script verifies the raw-data checksums, runs `tools/score.py selftest` (T1–T9), checks all 68 required OOF/test artifacts, recomputes every checkpoint, runs `tools/validate_submission.py` on each reproduced CSV and asserts a byte-exact SHA-256 match with the shipped file in `submissions/`. Expected output for the Top-3 finals (one line per checkpoint is printed; `exp016_v1`, `exp017_v1` and `exp018_v4` lines are omitted here):

```text
[exp018_v3] [TOP-3 FINAL] Score=0.63859+/-0.00702 (Q=0.51747+/-0.01484, R=0.83483+/-0.01717) | SmoothT=0.63788 | NoKR24=0.63667 | TestW_NoKR24=0.63782 | AUC=0.82775 | selected=363/596 | SHA256_MATCH=OK (602772a2d39b991f...)
[exp019_v1] [FINAL BEST] Score=0.63861+/-0.00704 (Q=0.51750+/-0.01488, R=0.83483+/-0.01717) | SmoothT=0.63791 | NoKR24=0.63666 | TestW_NoKR24=0.63782 | AUC=0.82775 | selected=363/596 | SHA256_MATCH=OK (425852384ea38810...)
[exp020_v2] [TOP-3 FINAL] Score=0.63878+/-0.00701 (Q=0.51773+/-0.01485, R=0.83483+/-0.01717) | SmoothT=0.63808 | NoKR24=0.63682 | TestW_NoKR24=0.63802 | AUC=0.82775 | selected=363/596 | SHA256_MATCH=OK (8a2ad2e38a4d9bd1...)
All 6 checkpoints reproduced byte-for-byte into outputs\reproduced/ (final best: exp019_v1).
```

Metric definitions: `Score`, `Q`, `R` are mean ± std over the 15 folds at the fixed threshold `0.540`. `SmoothT` averages the 15-fold score over the six thresholds `0.51–0.56` around `0.540`. `NoKR24` excludes validation `kr` papers from 2024 onward. `TestW_NoKR24` additionally resamples each validation fold to a test-like venue mix of 298 papers (`cav 110, lics 94, kr 76, lpnmr 18`, 20 draws per fold). `AUC` is the OOF ROC-AUC of `P(label > 1)`.
