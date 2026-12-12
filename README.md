# CO3029 Data Mining — Academic Paper Recommendation & Prioritization

Solution repository for the **CO3029 Data Mining** course competition ([`assignment-data-mining-261`](https://www.kaggle.com/competitions/assignment-data-mining-261)): recommending worthwhile computer science research papers (`priority > 0` vs `0`) and ranking them in a useful reading order across 596 test papers (`id,priority`), evaluated by the harmonic mean of **Relevance (`Q`)** and **Coverage (`R`)**.

---

## 1. Team & Final Submission Summary

- **Competition:** [`assignment-data-mining-261`](https://www.kaggle.com/competitions/assignment-data-mining-261)
- **Kaggle Team Name:** `3 Người 2 Tuất`
- **Best / Primary Final Submission:** [`submissions/exp019_v1.csv`](submissions/exp019_v1.csv) (`EXP-019 v1`, formula `G17_k19sp2_10`)
  - **Public Leaderboard Score:** `0.68095` (Rank **#2**, observed 2026-12-10)
  - **Kaggle Submission ID:** `59631600`
  - **Local 15-fold CV (FixedT=0.540):** `0.63861 ± 0.00704` (`Q = 0.51750 ± 0.01488`, `R = 0.83483 ± 0.01717`, `SmoothT = 0.63791`, `NoKR24 = 0.63666`, `TestW_NoKR24 = 0.63782`, `AUC = 0.82775`)
  - **Recommended Papers:** `363 / 596` (`60.9%`: 237 with abstract + 126 without), `0` priority ties
  - **SHA-256:** `425852384ea38810314510b7656bb752bcf6168251fee5f57ffda67170b249ef`
- **Top-3 Final Submissions** (no manual selection was made on Kaggle; with fewer than 3 selected, Kaggle auto-selects the best-scoring submissions, which are these three):

| # | File | Public LB | Kaggle ID | Local CV (`Score ± std`) | `Q ± std` | `R ± std` | SHA-256 (first 16) |
|---|---|---:|---|---:|---:|---:|---|
| 1 | [`submissions/exp019_v1.csv`](submissions/exp019_v1.csv) | `0.68095` | `59631600` | `0.63861 ± 0.00704` | `0.51750 ± 0.01488` | `0.83483 ± 0.01717` | `425852384ea38810` |
| 2 | [`submissions/exp020_v2.csv`](submissions/exp020_v2.csv) | `0.68087` | not recorded | `0.63878 ± 0.00701` | `0.51773 ± 0.01485` | `0.83483 ± 0.01717` | `8a2ad2e38a4d9bd1` |
| 3 | [`submissions/exp018_v3.csv`](submissions/exp018_v3.csv) | `0.68086` | `59608315` | `0.63859 ± 0.00702` | `0.51747 ± 0.01484` | `0.83483 ± 0.01717` | `602772a2d39b991f` |

> All three share the exact same 363 recommended papers and differ only in reading order (`eg`). The Kaggle submission ID of `exp020_v2` (submitted 2026-12-10 ~13:57 UTC) was not recorded; read it from the Kaggle Submissions page. Complete metadata and full SHA-256 hashes are in [`submissions/manifest.json`](submissions/manifest.json).

### Team Members

*(Update Student IDs and final Git commit hash in the report before LMS submission.)*

| Name | Kaggle Account | Student ID | Contribution |
|---|---|---|---|
| Nam Phạm Hoàng | `namphmhong1` | *(see report)* | Pipeline architecture, feature engineering, validation harness, Kaggle GPU training, final ensembling |
| Khánh Trần Võ Đại | *(team member)* | *(see report)* | Experiments, GPU training & submission runs |
| Nguyễn Công Tuấn | *(team member)* | *(see report)* | Experiments & submission runs |
| *(Member 4)* | *(team member)* | *(see report)* | Data analysis, experiments, report |
| *(Member 5)* | *(team member)* | *(see report)* | Data analysis, experiments, report |

---

## 2. Repository Structure

```text
.
├── README.md                  # Project overview, methodology, data/models, validation & quickstart
├── REPRODUCE.md               # End-to-end Stage 0 -> Stage 11 training & reproduction runbook
├── requirements.txt           # Pinned CPU Python dependencies (Python 3.14.5)
├── requirements-gpu.txt       # Pinned CUDA 13.2 Python dependencies
├── src/                       # Core production modules
│   ├── data.py                # Checksum-verified loader & anchor-based Test.csv parser
│   ├── embeddings.py          # Deterministic SentenceTransformer embedding cache
│   ├── features_openalex.py   # OpenAlex abstract/topic formatting & citation-graph kNN
│   ├── features_q10.py        # Proceedings ordering, DOI & co-author graph features
│   ├── finetune.py            # In-fold title encoder fine-tuning (CE / CE5)
│   ├── finetune_ordinal.py    # Context-aware ordinal encoder fine-tuning
│   ├── metric.py              # Competition Relevance (Q), Coverage (R), harmonic mean
│   ├── models.py              # Baseline & tabular/embedding/fine-tuned model classes
│   └── validation.py          # Fixed 5-fold StratifiedGroupKFold x 3 seeds protocol
├── scripts/                   # CLI pipelines, Kaggle dataset packers, trainers & builders
│   ├── check_data.py          # Verify raw files & SHA-256 checksums
│   ├── run_experiment.py      # End-to-end CPU/local experiment runner (EXP-001..003)
│   ├── finalize_from_oof.py   # Build EXP-004 from 15-fold research OOFs
│   ├── fetch_openalex.py      # Fetch & cache OpenAlex + Crossref metadata (3,090 papers)
│   ├── reproduce_final.py     # Byte-exact reproduction of the Top-3 finals (exp019_v1, exp020_v2, exp018_v3) + milestones
│   ├── build_exp019_knn_pack.py    # Label-free multi-view kNN neighbor index for EXP-019
│   ├── kaggle_exp019_knn_ctx.py    # EXP-019 kNN-in-context cross-encoder trainer (Kaggle T4 x2)
│   ├── build_exp019_submission.py  # Final best builder (exp019_v1) with 15-fold audit
│   ├── build_exp020_texts.py       # Untruncated full-abstract texts for EXP-020
│   ├── kaggle_exp020_final_boss.py # EXP-020 4B-8B LLM embeddings + fine-tuned encoders (Kaggle T4 x2)
│   └── build_exp020_v2_submission.py  # Top-3 #2 builder (exp020_v2) with 15-fold audit
├── notebooks/                 # Kaggle GPU T4 x2 training notebooks (EXP-006..020)
├── research/                  # Supporting research trainers, tabular CV & audit modules
├── tools/                     # Standalone verification tools (inspect_data, score, validate_submission)
├── submissions/               # Exact shipped CSVs + manifest.json
└── outputs/                   # Per-experiment JSON reports & model summaries
```

---

## 3. Methodology & Course Techniques Used

### 3.1 Course-Taught Data Mining Methods (Substantive Core)
1. **Multinomial & Binary Logistic Regression + TF-IDF / Feature Engineering:**
   - **Word & Character n-gram TF-IDF + Metadata Logistic Regression** (`src/models.py::LogRegText`, `EXP-002`): combines title word/char TF-IDF vectors with venue, year, and author statistics via multinomial (`label 1..5`) and binary (`label > 1`) logistic regression.
   - **Embedding + kNN + Metadata Logistic Regression** (`src/models.py::EmbedLogReg`, `EXP-003`): L2-normalized frozen sentence embeddings (`MiniLM`, `MPNet`, `SPECTER`) concatenated with cosine kNN label-similarity features and proceedings/author features.
   - **Residual Logistic Regression Stacker** (`src/models.py::CompactQ10Residual`, `strict_nested_q10_residual`): strictly fold-nested out-of-fold logistic regression combining proceedings structure, DOI prefix series, author target statistics, and local neighborhood features.
   - **High-Coverage Semantic Scholar Text & Embedding Logistic Regression** (`research/exp012a_s2_tabular_cv.py`, `research/exp013_audit_local.py`): TF-IDF (`exp012a_s2_text_lin`) and importance-weighted embedding logistic regression (`exp013_embed_q10_s2_v2_iw`) on 94%-coverage S2-enriched representations.
2. **k-Nearest Neighbors & Citation/Co-author Graph Similarity:**
   - **Embedding kNN** inside `EmbedLogReg` and `Q10FeatureExtractor` (cosine similarity in embedding space to in-fold labeled neighbors).
   - **OpenAlex Reference-Graph kNN** (`research/exp007_graph_cv.py::exp007_oa_ref_knn`, `src/features_openalex.py`): similarity over bibliographic reference vectors (`referenced_works`) and shared co-authorship/venue structure strictly computed within each training fold.
   - **kNN-in-Context Retrieval** (`scripts/build_exp019_knn_pack.py`, `EXP-019`): for every paper, the top-24 most similar *training* papers under a label-free multi-view cosine similarity (`0.45 * Qwen3-4B + 0.35 * BGE-M3 + 0.20 * OpenAlex SPECTER2` embeddings). During training and inference, only neighbors inside the current fold's training split are used (at most 4, with their labels), so no validation or test label ever leaks into the input.

### 3.2 Complementary Techniques & Final Ensemble (`exp019_v1`)
- **Ordinal & Pairwise Fine-Tuning of Pretrained Encoders:**
  - Title-only encoders (`EXP-004`: `MiniLM`, `MPNet`, `SPECTER`, `SciNCL`), context-aware ordinal encoders (`EXP-006`: `roberta-base`, `roberta-large`, `specter2_base`), OpenAlex abstract ordinal encoders (`EXP-007`), joint proceedings+abstract encoders (`EXP-011`, `EXP-016`, `EXP-018`), and rich context encoders (`EXP-017`).
  - Trained with 4 ordinal binary heads $P(y \ge k)$ for $k \in \{2, 3, 4, 5\}$ (loss weights `(1.5, 1.0, 1.0, 1.0)`), RankNet pairwise ranking loss, Layer-wise Learning Rate Decay (LLRD), and snapshot averaging (`0.35 * epoch3 + 0.65 * epoch4` in `EXP-018`).
- **Test-Aligned Importance Weighting:** Down-weights out-of-distribution training groups (`iclp = 0.35`, `kr >= 2024 = 0.50`) during training because `Test.csv` contains zero `iclp` papers and a different `kr` year distribution.
- **Decoupled Selection (`pb`) vs. Ranking (`eg`) Ensemble & `has_abs`-Gated Blending:**
  - Selection probability `pb = sigmoid(z)` decides *which* papers are recommended (`pb >= 0.540`), while expected gain `eg` determines the *reading order* (mapped monotonically with zero rounding ties into `[1.0, 10.0]` via `to_priority_notie`).
  - Because `has_abs = 0` (papers missing OpenAlex abstracts) exhibits a systematic base-rate shift between OOF and Test under importance weighting, the selection logit keeps `has_abs = 0` locked to the clean `exp017_v1` logit `z17` and applies mean-aligned logit blending strictly on `has_abs = 1`.
- **Retrieval-Augmented Cross-Encoder (`EXP-019`, `knn19_specter2`):** `allenai/specter2_base` fine-tuned on `joint_abs_text` with a `Similar Labeled Papers:` block (top-4 in-fold neighbors from §3.1), 0% pseudo-labels, test-aligned importance weighting and snapshot averaging (`0.35 * epoch3 + 0.65 * epoch4`).

**Final ensemble formula** (all three Top-3 finals share the same selection; reproduced by `scripts/reproduce_final.py`):

```text
z17      = EXP-017 v1 selection logit (EXP-013 base blend + 15% BGE-M3 ctx/joint IW)
g17      = EXP-017 v1 expected gain (0.65 * g16 + 0.35 * mean of 5 EXP-017 rich encoders)
z_final  = 0.85*z17 + 0.10*(z_j18_e5_large - off_e5) + 0.05*(z_j18_specter2 - off_sp2)   if has_abs = 1
         = z17                                                                          if has_abs = 0
recommend  <=>  sigmoid(z_final) >= 0.540          (363 / 596 test papers)

exp018_v3 (#3):  eg = 0.90*g17 + 0.10*eg_j18_gte_large
exp019_v1 (#1):  eg = 0.90*g17 + 0.10*eg_knn19_specter2                       = g19   (FINAL BEST)
exp020_v2 (#2):  eg = 0.75*g19 + 0.12*eg_exp020_embed_q10_8b_iw + 0.07*eg_j20_qwen3_06b_lora + 0.06*eg_sem20_arctic_l_v2
priority   = to_priority_notie(eg, recommend)   (monotone map to [1, 10], 0 for non-recommended, no 6-decimal ties)
```

`off_e5` and `off_sp2` are the label-free mean logit differences to `z17` over all OOF rows. Replacing `j18_gte_large` with `knn19_specter2` in `eg` (`exp018_v3` → `exp019_v1`) improved Public LB by `+0.00009` on an identical recommended set; `exp018_v2` had already shown that `j18_gte_large` hurts ranking quality on Test (`−0.00027`).

---

## 4. Data, External Sources & Unsupervised Test Metadata Disclosure

### 4.1 Official Competition Data (Not Committed)
Download `assignment-data-mining-261.zip` using your own Kaggle account from [the competition Data page](https://www.kaggle.com/competitions/assignment-data-mining-261/data) and extract into `data/raw/`:

| File | Rows | SHA-256 (Verified by `src/data.py`) |
|---|---:|---|
| `data/raw/train.csv` | 2,494 | `d591c126e1a7554895a72749f04ea95be199526d1b05ebe42803783d8be4822a` |
| `data/raw/Test.csv` | 596 | `61d655b2512d8bd27ec593e8a149e172e0e3283e618e1ea0b5840e5f717399d6` |
| `data/raw/Submission.csv` | 596 | `88a1d0ff0b3b00b8a380fe87d1b353e6cdf2045ef06a571c1149e2ffb8e38816` |

**`Test.csv` Parsing Note:** Unlike `train.csv`, `Test.csv` is unquoted and contains commas inside `title` and `authors` fields (6–16 CSV fields per row). `src/data.py::load_test` parses every row deterministically by anchoring on the unique `(venue, 4-digit year)` pair, applying HTML unescape + Unicode NFC normalization, and restoring missing post-comma spaces in titles.

### 4.2 Public External Data Sources
- **OpenAlex & Crossref APIs** (`scripts/fetch_openalex.py`): Public scholarly metadata (abstracts, topics, keywords, referenced works) queried uniformly by DOI/title for all 3,090 papers and cached in `data/external/openalex_all.jsonl`. Cite: Priem et al. (2022), *OpenAlex: A fully-open index of scholarly works, authors, venues, institutions, and concepts* (`arXiv:2205.01833`).
- **Semantic Scholar Academic Graph API** (`research/fetch_s2.py`): Public abstracts/TLDRs cached in `data/external/s2_train.jsonl` and `data/external/s2_test.jsonl` (test metadata acquisition permitted after lecturer clarification of Q-07). Cite: Kinney et al. (2023), *The Semantic Scholar Open Data Platform* (`arXiv:2301.10140`).

### 4.3 Public Pretrained Models Used
All pretrained weights are downloaded automatically from HuggingFace Hub during training/feature extraction:

| Role in Pipeline | HuggingFace Model ID |
|---|---|
| Frozen & fine-tuned title/abstract encoders (`EXP-003`, `EXP-004`) | `sentence-transformers/all-MiniLM-L6-v2`, `sentence-transformers/all-mpnet-base-v2`, `sentence-transformers/allenai-specter`, `malteos/scincl` |
| Context-aware ordinal encoders (`EXP-006`) | `FacebookAI/roberta-base`, `FacebookAI/roberta-large`, `allenai/specter2_base` |
| Joint & pseudo-labeled encoders (`EXP-007`, `EXP-011`, `EXP-016`) | `allenai/specter2_base`, `allenai/scibert_scivocab_uncased`, `BAAI/bge-large-en-v1.5`, `intfloat/e5-large-v2`, `BAAI/bge-m3` |
| LLM & S2 embeddings (`EXP-008`, `EXP-013`) | `Qwen/Qwen3-Embedding-4B`, `BAAI/bge-m3`, `allenai/specter2_base` |
| Multi-architecture retrieval encoders (`EXP-017`, `EXP-018`) | `BAAI/bge-m3`, `Alibaba-NLP/gte-large-en-v1.5`, `Snowflake/snowflake-arctic-embed-l-v2.0`, `intfloat/multilingual-e5-large`, `Qwen/Qwen3-Embedding-0.6B`, `intfloat/e5-large-v2`, `allenai/specter2_base` |
| kNN-in-context cross-encoder used in the final (`EXP-019`, `knn19_specter2`) | `allenai/specter2_base` (other presets trained but not used in the final: `Snowflake/snowflake-arctic-embed-l-v2.0`, `intfloat/e5-large-v2`, `BAAI/bge-m3`, `intfloat/multilingual-e5-large`, `allenai/scibert_scivocab_uncased`) |
| Frozen 4B–8B LLM retrieval embeddings (`EXP-020`, input to `exp020_embed_q10_8b_iw`) | `Qwen/Qwen3-Embedding-8B`, `intfloat/e5-mistral-7b-instruct`, `BAAI/bge-en-icl`, `Qwen/Qwen3-Embedding-4B` |
| Full-abstract fine-tuned encoders used in `exp020_v2` (`EXP-020`) | `Snowflake/snowflake-arctic-embed-l-v2.0` (`sem20_arctic_l_v2`), `Qwen/Qwen3-Embedding-0.6B` + LoRA (`j20_qwen3_06b_lora`) |

### 4.4 Unsupervised Test Metadata Disclosure
Certain structural features use **unlabeled** metadata (`id`, `venue`, `year`, `title`, `authors`, `doi`) jointly across train and test papers:
1. Within-`(venue, year)` proceedings position decile, adjacent `Prev:`/`Next:` paper titles, and DOI series prefix (`Q-10` proceedings structure).
2. Unsupervised author-frequency / co-author graph degrees and unsupervised TF-IDF/embedding similarities.

No test labels exist or are used, and the **exact same unsupervised feature protocol** is applied inside every local CV fold (`strict_nested_q10_residual` and `build_context_texts`).

---

## 5. Environment & Determinism

- **Python Version:** `3.14.5`
- **CPU Environment:** `requirements.txt` (pinned versions, PyTorch `2.15.0+cpu`, scikit-learn `1.9.1`, numpy `2.5.4`, pandas `3.1.1`, lightgbm `4.7.0`, xgboost `3.4.1`, transformers `5.23.0`, sentence-transformers `6.3.0`)
- **GPU Environment:** `requirements-gpu.txt` (identical pins with `torch==2.15.0+cu132`)
- **Random Seeds:** `SEEDS = (0, 1, 2)` across all 5-fold splits and model initializations (`src/validation.py`).
- **Determinism Controls:** `threadpool_limits(limits=1)` for BLAS stability, sorted author/metadata iteration, and deterministic tie-breaking via `to_priority_notie` (`2e-6 * rank` micro-perturbation when needed to guarantee zero 6-decimal collisions).

```powershell
# Windows PowerShell setup (CPU verification & baselines)
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# Optional GPU environment (for local Transformer fine-tuning)
python -m venv .venv-gpu
.\.venv-gpu\Scripts\python.exe -m pip install -r requirements-gpu.txt
```

---

## 6. Local Validation Protocol & Results Progression

### 6.1 Validation Protocol
- **Splitter (`src/validation.py`):** 5-fold `StratifiedGroupKFold` stratified on `label` (`1..5`) and grouped by normalized title (`title_key`) so duplicate titles never split across train and validation folds, repeated over seeds `0, 1, 2` (**15 folds total**).
- **Target Alignment:** Training folds include all venues (`cav`, `iclp`, `kr`, `lics`, `lpnmr`), while validation scoring evaluates **only non-`iclp` papers** (~405 scored papers per fold) because `Test.csv` contains zero `iclp` papers.
- **Official Metric (`tools/score.py`):** Harmonic mean of **Relevance (`Q`)** (normalized DCG-like rank quality over recommended papers) and **Coverage (`R`)** (recall of papers with `label > 1`).

### 6.2 Reference Bounds (`tools/score.py bounds --train data/raw/train.csv`)
- Recommend all, random order (achievable floor): `0.5259 ± 0.0230` (`Q = 0.3571`, `R = 1.0000`)
- Recommend all, constant priority (`id`-text tie-break): `0.5320 ± 0.0230` (`Q = 0.3627`, `R = 1.0000`)
- Oracle drop `label == 1`, sort by true label (unreachable upper bound): `0.7798 ± 0.0135` (`Q = 0.6392`, `R = 1.0000`)

### 6.3 Model Evolution (Same 15-Fold Protocol)

| ID | Description | Threshold | Local CV (`Score ± std`) | Relevance (`Q`) | Coverage (`R`) | Selected | Public LB |
|---|---|---:|---:|---:|---:|---:|---:|
| `EXP-001` | Venue-mean baseline (`venue_mean`) | `0.00` | `0.5247 ± 0.0125` | `0.3557` | `1.0000` | `596/596` | — |
| `EXP-002` | TF-IDF + metadata LogReg (`logreg_text`) | `0.50` | `0.5768 ± 0.0111` | `0.4508` | `0.8021` | `416/596` | `0.59467` |
| `EXP-003` | Frozen embeddings + kNN + LogReg (`embed_v1`) | `0.55` | `0.6178 ± 0.0097` | `0.5153` | `0.7729` | `363/596` | `0.64656` |
| `EXP-004` | `EXP-003` + 4 fine-tuned title encoders (`ft_ens_v1`) | `0.60` | `0.6302 ± 0.0091` | `0.5226` | `0.7955` | `353/596` | `0.66918` |
| `EXP-005` | `+` context ordinal encoders + `CompactQ10Residual` | `0.55` | `0.6355 ± 0.0077` | `0.5178` | `0.8241` | `353/596` | `0.67214` |
| `EXP-006` | `HybQ(C=0.05)` + top-3 context ordinal encoders | `0.55` | `0.6361 ± 0.0081` | `0.5233` | `0.8124` | `356/596` | `0.67286` |
| `EXP-007` (`v2`) | `+` OpenAlex abstract `SPECTER2` + ref-graph kNN | `0.55` | `0.63768` | `0.51978` | `0.82606` | `354/596` | `0.67489` |
| `EXP-011` (`v2`) | `+` joint pseudo-labeled encoders + S2 linear + IW emb | `0.55` | `0.63800` | `0.51920` | `0.82840` | `354/596` | `0.67796` |
| `EXP-013` (`v1`) | `+` S2 94%-coverage IW embedding LogReg (`eq13`) | `0.55` | `0.63784` | — | — | `354/596` | `0.67799` |
| `EXP-016` (`v1`) | `+` `BAAI/bge-m3` dual IW + `ctx_iw` 5-enc `eg` | `0.54` | `0.63808 ± 0.00785` | `0.51626` | `0.83639` | `358/596` | `0.68012` |
| `EXP-017` (`v1`) | `+` 5-arch `EXP-017` `eg` ranking upgrade | `0.54` | `0.63829 ± 0.00799` | `0.51654` | `0.83639` | `358/596` | `0.68027` |
| `EXP-018` (`v3`) | `+` `has_abs=1` logit blend (`e5`, `specter2`) + `gte` `eg` (Top-3 #3) | `0.54` | `0.63859 ± 0.00702` | `0.51747` | `0.83483` | `363/596` | `0.68086` |
| `EXP-018` (`v4`) | Ablation: `exp018_v3` selection, pure `g17` `eg` (never submitted) | `0.54` | `0.63855 ± 0.00705` | `0.51742` | `0.83483` | `363/596` | — |
| **`EXP-019` (`v1`)** | **`exp018_v3` selection, `eg = 0.90*g17 + 0.10*knn19_specter2` (FINAL BEST)** | **`0.54`** | **`0.63861 ± 0.00704`** | **`0.51750`** | **`0.83483`** | **`363/596`** | **`0.68095`** |
| `EXP-020` (`v1`) | `+5%` 4B–8B LLM-embedding models in selection (submitted; not shipped) | `0.54` | `0.63897` | `0.51689` | `0.83775` | `368/596` | `0.67818` |
| `EXP-020` (`v2`) | `exp019_v1` selection, `eg` + 4B–8B LLM-emb LogReg + Qwen3-0.6B LoRA + arctic (Top-3 #2) | `0.54` | `0.63878 ± 0.00701` | `0.51773` | `0.83483` | `363/596` | `0.68087` |

**Local CV vs Public LB.** Public LB is computed on roughly 298 test papers, so differences below ~`0.001` are within noise. `EXP-020 v1` is the cautionary case: its local CV was the highest (`0.63897`), but it changed the recommended set (`+7 / −2` papers versus `exp019_v1`) and lost `−0.00277` on Public LB. For this reason, every Top-3 final keeps the same audited 363-paper selection and changes only the ranking.

---

## 7. Quickstart & Verification Commands

### 7.1 Verify Data, Scorer & Shipped Submission CSV
```powershell
python -m scripts.check_data
python tools/score.py selftest
python tools/validate_submission.py submissions/exp019_v1.csv --test data/raw/Test.csv
```

### 7.2 Run CPU Baselines (`EXP-001` through `EXP-003`)
```powershell
python -m scripts.run_experiment --model venue_mean --name exp001_venue_mean
python -m scripts.run_experiment --model logreg_text --name exp002_logreg_text
python -m scripts.run_experiment --model embed_v1 --name exp003_embed_v1
```

### 7.3 Reproduce the Final Submissions (`exp019_v1`, `exp020_v2`, `exp018_v3`)
```powershell
python -m scripts.reproduce_final
```
When all 68 15-fold OOF and test prediction artifacts are present in `outputs/research/` (plus `data/interim/exp018_texts.csv` and `outputs/exp004_ft_ens_v1/test_predictions.npz`), `scripts/reproduce_final.py` runs in about a minute on CPU. It prints the 15-fold CV metrics for 6 checkpoints (`exp016_v1`, `exp017_v1`, `exp018_v3`, `exp018_v4`, `exp019_v1`, `exp020_v2`), writes them to `outputs/reproduced/` (never to `submissions/`), validates each CSV, and confirms a byte-exact SHA-256 match with the shipped file (`SHA256_MATCH=OK`). Use `--check-only` to verify data, scorer and artifacts without recomputing.

To regenerate every intermediate OOF, embedding, and Kaggle GPU artifact from raw data (`data/raw/` only), follow the full end-to-end runbook in **[`REPRODUCE.md`](REPRODUCE.md)**.

---

## 8. Hardware, Runtime & Reproducibility Notes

- **CPU Verification & Ensembling:** Any modern multi-core CPU with 16 GB RAM reproduces `EXP-001..003` (~3 minutes total) and `scripts/reproduce_final.py` (~1 minute).
- **Full GPU Training from Scratch (`EXP-004` through `EXP-020`):** Trained on Kaggle **NVIDIA Tesla T4 × 2** (16 GB VRAM each) across modular stages (`EXP-006`, `007`, `008`, `011`, `013`, `016`, `017`, `018`, `019`, `020`), totaling ~55–60 GPU-hours (`EXP-019` ≈ 9.3 h, `EXP-020` ≈ 9.9 h).
- **Practical Reproducibility Caveats:**
  - Deep Transformer fine-tuning across CUDA driver/hardware revisions can exhibit minor floating-point non-determinism (~`±1e-4` in fold AUC/logits) even with fixed seeds.
  - External API calls (`fetch_openalex.py`, `fetch_s2.py`) reflect live public OpenAlex/Semantic Scholar snapshots at acquisition time; minor metadata updates on upstream servers can slightly change backfill counts if re-fetched later.
  - All CPU stacking, calibration, threshold application, and tie-free priority generation (`scripts/reproduce_final.py`) are 100% deterministic (`threadpool_limits(1)`).
