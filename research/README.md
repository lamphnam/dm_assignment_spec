# `research/` — Supporting CV, Feature & Audit Modules

Supporting modules used by the main training and ensemble pipeline (`scripts/` and `src/`).

| Module | Role |
|---|---|
| `finetune_cv.py`, `finetune_combine.py`, `ens_compare.py` | 15-fold fine-tuning & paired comparison for `EXP-004` (`ft_ens_v1`) |
| `abstract_cv.py`, `abstract_feasibility.py`, `fetch_s2.py` | Semantic Scholar API fetcher & abstract feasibility checks |
| `exp005_ensemble.py`, `exp005_tabular_cv.py`, `exp006_policy_audit.py` | `CompactQ10Residual`, tabular CV helpers, and selection threshold policies |
| `exp007_graph_cv.py` | OpenAlex bibliographic reference-graph kNN (`exp007_oa_ref_knn`) |
| `exp008_llm_emb_cv.py`, `exp010_audit_local.py` | Aligned LLM embedding loaders, `subsample_298_win_rate`, and `fast_t55_eval` |
| `exp012_audit_local.py`, `exp012a_s2_tabular_cv.py`, `exp012b_iw_calib_ablation.py`, `exp013_audit_local.py` | 94%-coverage S2 linear/embedding models & importance-weighting audit |
| `exp016_audit_local.py`, `exp017_audit_local.py`, `exp018_audit_local.py` | Model group definitions and 15-fold shift/calibration audits (`SmoothT`, `NoKR24`) |
