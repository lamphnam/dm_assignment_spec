# `research/` — Supporting CV, Feature & Audit Modules

Supporting modules used by the main training and ensemble pipeline (`scripts/` and `src/`).

| Module | Role |
|---|---|
| `finetune_cv.py`, `finetune_combine.py`, `ens_compare.py` | 15-fold fine-tuning & paired comparison for `EXP-004` (`ft_ens_v1`) |
| `abstract_cv.py`, `abstract_feasibility.py`, `fetch_s2.py` | Semantic Scholar API fetcher & abstract feasibility checks |
| `exp005_ensemble.py`, `exp005_tabular_cv.py`, `exp006_policy_audit.py` | `CompactQ10Residual`, tabular CV helpers, and selection threshold policies |
| `exp007_graph_cv.py` | OpenAlex bibliographic reference-graph kNN (`exp007_oa_ref_knn`) |
| `exp007_abstract_cv.py` | OpenAlex abstract embedding caches `data/interim/emb_oa_{specter2,scincl,bge_large}.npz` (input to `EXP-012` packing and the `EXP-019` kNN index) plus the `EXP-007` abstract ablation |
| `exp008_llm_emb_cv.py`, `exp010_audit_local.py` | Aligned LLM embedding loaders, `subsample_298_win_rate`, and `fast_t55_eval` |
| `exp012_audit_local.py`, `exp012a_s2_tabular_cv.py`, `exp012b_iw_calib_ablation.py`, `exp013_audit_local.py` | 94%-coverage S2 linear/embedding models & importance-weighting audit |
| `exp016_audit_local.py`, `exp017_audit_local.py`, `exp018_audit_local.py` | Model group definitions and 15-fold shift/calibration audits (`SmoothT`, `NoKR24`) |
| `exp018_step0_calib_audit.py` | `has_abs`-group calibration audit (`nested_align_by_abs`) used by the `EXP-019` / `EXP-020` audits |
| `exp019_audit_local.py` | 15-fold audit that selected `exp019_v1` (`G17_k19sp2_10`: `eg = 0.90*g17 + 0.10*knn19_specter2`); output `outputs/research/exp019_local_audit.json` |
| `exp020_llm_emb_cv.py` | Fold-isolated, importance-weighted models on the 4B–8B LLM embeddings; `exp020_embed_q10_8b_iw` is used in `exp020_v2` |
| `exp020_audit_local.py` | 15-fold win/tie/loss audit that selected `exp020_v2` (`EG1_75g19_12eq_07qw_06ar`); output `outputs/research/exp020_local_audit.json` |
