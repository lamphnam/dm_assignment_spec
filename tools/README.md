# `tools/` — Standalone Verification Utilities

Read-only verification scripts using Python standard library only (`Python >= 3.9`).

| Script | Purpose | Command |
|---|---|---|
| `inspect_data.py` | Verifies SHA-256 checksums, schema, anchor-based `Test.csv` parsing, field boundaries, duplicates, and distribution shifts | `python tools/inspect_data.py data/raw` |
| `score.py` | Official metric implementation (`selftest` T1–T9, local `score` against validation labels, and achievable/oracle `bounds`) | `python tools/score.py selftest` |
| `validate_submission.py` | Validates `id,priority` CSVs (exact 596 test IDs, finite non-negative priorities, zero NaN/Inf) and prints SHA-256 | `python tools/validate_submission.py submissions/exp018_v3.csv --test data/raw/Test.csv` |
