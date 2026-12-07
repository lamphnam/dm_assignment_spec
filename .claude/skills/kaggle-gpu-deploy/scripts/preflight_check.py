"""Offline CPU-only pre-flight validator for Kaggle dataset + notebook staging bundles.

Usage:
    python .claude/skills/kaggle-gpu-deploy/scripts/preflight_check.py \
        --data-dir outputs/kaggle_staging/exp015_data \
        --nb-dir outputs/kaggle_staging/exp015_nb \
        [--run-selftest-cmd "..."]
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SECRET_PATTERNS = [
    ("Kaggle token (KGAT_)", re.compile(r"KGAT_[A-Za-z0-9]{10,}")),
    ("HuggingFace token (hf_)", re.compile(r"hf_[A-Za-z0-9]{10,}")),
    ("OpenAI/API secret (sk-)", re.compile(r"sk-[A-Za-z0-9]{16,}")),
    ("Hardcoded KAGGLE_KEY", re.compile(r"KAGGLE_KEY\s*=\s*['\"][^'\"]+['\"]")),
]
SLUG_RE = re.compile(r"^[a-z0-9-]+/[a-z0-9-]+$")
FORBIDDEN_NAMES = {".env", "kaggle.json", "access_token"}
FORBIDDEN_SUFFIXES = (".pkl", ".pickle", ".pyc", ".lock", ".token")


class Report:
    def __init__(self) -> None:
        self.passes: list[str] = []
        self.warns: list[str] = []
        self.errors: list[str] = []

    def ok(self, msg: str) -> None:
        self.passes.append(msg)
        print(f"[PASS] {msg}")

    def warn(self, msg: str) -> None:
        self.warns.append(msg)
        print(f"[WARN] {msg}")

    def fail(self, msg: str) -> None:
        self.errors.append(msg)
        print(f"[FAIL] {msg}")


def _scan_secrets(text: str, label: str, rep: Report) -> None:
    for sname, pat in SECRET_PATTERNS:
        if pat.search(text):
            rep.fail(f"Potential secret detected ({sname}) in {label}")


def _check_metadata(data_dir: Path, nb_dir: Path, rep: Report) -> tuple[str | None, Path | None]:
    dm_path = data_dir / "dataset-metadata.json"
    km_path = nb_dir / "kernel-metadata.json"
    ds_id: str | None = None
    nb_path: Path | None = None

    if not dm_path.is_file():
        rep.fail(f"Missing {dm_path}")
    else:
        try:
            dm = json.loads(dm_path.read_text(encoding="utf-8"))
            ds_id = dm.get("id", "")
            if not SLUG_RE.match(str(ds_id)):
                rep.fail(f"dataset-metadata.json invalid id={ds_id!r} (expected owner/slug lowercase)")
            elif not dm.get("title") or not dm.get("licenses"):
                rep.fail("dataset-metadata.json missing non-empty 'title' or 'licenses'")
            else:
                rep.ok(f"dataset-metadata.json valid ({ds_id})")
        except Exception as exc:
            rep.fail(f"Invalid JSON in {dm_path}: {exc}")

    if not km_path.is_file():
        rep.fail(f"Missing {km_path}")
    else:
        try:
            km = json.loads(km_path.read_text(encoding="utf-8"))
            if km.get("is_private") is not True:
                rep.fail(f"kernel-metadata.json MUST have is_private=true (got {km.get('is_private')!r})")
            if km.get("enable_gpu") is not True:
                rep.fail(f"kernel-metadata.json must have enable_gpu=true (got {km.get('enable_gpu')!r})")
            if km.get("enable_tpu") is not False:
                rep.fail(f"kernel-metadata.json must have enable_tpu=false (got {km.get('enable_tpu')!r})")
            if km.get("enable_internet") is not True:
                rep.fail(f"kernel-metadata.json must have enable_internet=true (got {km.get('enable_internet')!r})")

            shape = km.get("machine_shape")
            if shape == "NvidiaTeslaP100":
                rep.fail("kernel-metadata.json uses retired machine_shape='NvidiaTeslaP100'")
            elif shape != "NvidiaTeslaT4":
                rep.warn(f"kernel-metadata.json machine_shape={shape!r} (expected 'NvidiaTeslaT4')")

            cf = km.get("code_file", "")
            cand_nb = nb_dir / cf
            if not cf or not cand_nb.is_file():
                rep.fail(f"kernel-metadata.json code_file missing: {cand_nb}")
            else:
                nb_path = cand_nb

            sources = km.get("dataset_sources") or []
            if ds_id and ds_id not in sources:
                rep.fail(f"kernel-metadata.json dataset_sources {sources} does not include {ds_id!r}")
            elif km.get("is_private") is True and nb_path is not None:
                rep.ok(f"kernel-metadata.json valid & private ({km.get('id')}, shape={shape})")
        except Exception as exc:
            rep.fail(f"Invalid JSON in {km_path}: {exc}")

    return ds_id, nb_path


def _check_hygiene(data_dir: Path, nb_dir: Path, rep: Report) -> None:
    total_bytes = 0
    bad_found = False
    for root in (data_dir, nb_dir):
        for p in root.rglob("*"):
            rel = p.relative_to(root)
            if "__pycache__" in p.parts:
                rep.fail(f"Forbidden __pycache__ in staging: {p}")
                bad_found = True
                continue
            if p.is_file():
                if root == data_dir:
                    total_bytes += p.stat().st_size
                low = p.name.lower()
                if low in FORBIDDEN_NAMES or low.startswith(".env."):
                    rep.fail(f"Forbidden credential/env file in staging: {p}")
                    bad_found = True
                elif low.endswith(FORBIDDEN_SUFFIXES) or ".tmp." in low:
                    rep.fail(f"Forbidden artifact/pickle/lock file in staging: {p} (note: .pkl breaks pandas 2.x on Kaggle)")
                    bad_found = True
                elif rel.name.startswith("._"):
                    rep.warn(f"Hidden macOS resource fork file: {p}")

    mb = total_bytes / (1024 * 1024)
    if total_bytes > 5 * 1024**3:
        rep.fail(f"Staged dataset too large ({mb:.1f} MB > 5 GB limit)")
    elif total_bytes > 500 * 1024**2:
        rep.warn(f"Staged dataset is large ({mb:.1f} MB > 500 MB); upload may take time")
    elif not bad_found:
        rep.ok(f"Staging hygiene clean (dataset size={mb:.2f} MB, 0 forbidden files)")


def _check_python_files(data_dir: Path, rep: Report) -> dict[str, dict[str, str]]:
    """Validate Python files and return {filename: {flag: nargs}} from argparse definitions."""
    py_files = sorted(data_dir.rglob("*.py"))
    arg_specs: dict[str, dict[str, str]] = {}
    if not py_files:
        rep.warn("No .py files found in data-dir")
        return arg_specs

    add_arg_re = re.compile(r"add_argument\(([^)]+)\)", re.DOTALL)
    flag_re = re.compile(r"['\"](--[a-zA-Z0-9_-]+)['\"]")
    nargs_re = re.compile(r"nargs\s*=\s*['\"]([*+?])['\"]")

    for py in py_files:
        raw = py.read_bytes()
        rel = py.relative_to(data_dir).as_posix()
        if raw.startswith(b"\xef\xbb\xbf"):
            rep.fail(f"UTF-8 BOM detected in {rel} (must be UTF-8 without BOM)")
        if b"\r\n" in raw:
            rep.warn(f"CRLF line endings in {rel} (prefer LF)")
        try:
            txt = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            rep.fail(f"Non-UTF8 file {rel}: {exc}")
            continue

        try:
            ast.parse(txt, filename=rel)
        except SyntaxError as exc:
            rep.fail(f"SyntaxError in {rel} line {exc.lineno}: {exc.msg}")

        _scan_secrets(txt, rel, rep)

        if "bfloat16" in txt and ("get_device_capability" not in txt and "major >= 8" not in txt):
            rep.fail(f"{rel} references bfloat16 without CUDA cc >= 8 guard (causes 8x slowdown on T4 cc=7.5)")

        specs: dict[str, str] = {}
        for m in add_arg_re.finditer(txt):
            body = m.group(1)
            fm = flag_re.search(body)
            nm = nargs_re.search(body)
            if fm and nm:
                specs[fm.group(1)] = nm.group(1)
        arg_specs[py.name] = specs

    rep.ok(f"Checked {len(py_files)} Python file(s) in dataset")
    return arg_specs


def _check_notebook(nb_path: Path, data_dir: Path, arg_specs: dict[str, dict[str, str]], rep: Report) -> None:
    try:
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
    except Exception as exc:
        rep.fail(f"Invalid notebook JSON {nb_path.name}: {exc}")
        return

    if int(nb.get("nbformat", 0)) < 4:
        rep.fail(f"Notebook nbformat < 4 in {nb_path.name}")

    all_code_parts: list[str] = []
    dirty_cells = 0
    magic_cells = 0
    data_basenames = {p.name for p in data_dir.rglob("*") if p.is_file()}

    for ci, cell in enumerate(nb.get("cells", [])):
        if cell.get("cell_type") != "code":
            continue
        if cell.get("outputs") or cell.get("execution_count") is not None:
            dirty_cells += 1
        src = "".join(cell.get("source", []))
        all_code_parts.append(src)
        _scan_secrets(src, f"{nb_path.name} cell[{ci}]", rep)

        clean_lines = []
        for line in src.splitlines():
            s = line.lstrip()
            if s.startswith("%") or s.startswith("!"):
                magic_cells += 1
            else:
                clean_lines.append(line)
        try:
            ast.parse("\n".join(clean_lines), filename=f"{nb_path.name}#cell{ci}")
        except SyntaxError as exc:
            rep.fail(f"SyntaxError in {nb_path.name} cell[{ci}] line {exc.lineno}: {exc.msg}")

    if dirty_cells:
        rep.warn(f"{nb_path.name} has {dirty_cells} code cell(s) with non-empty outputs or execution_count")
    if magic_cells:
        rep.warn(f"{nb_path.name} uses {magic_cells} shell/magic line(s) (% or !); prefer subprocess.run")

    full_src = "\n".join(all_code_parts)
    if "DEADLINE_EPOCH" not in full_src:
        rep.warn(f"{nb_path.name} has no DEADLINE_EPOCH soft stop before Kaggle 12h wall-clock kill")
    if ("transformers" in full_src or "huggingface_hub" in full_src or "snapshot_download" in full_src) and (
        "/tmp/hf_cache" not in full_src and "clear_hf_cache" not in full_src
    ):
        rep.warn(f"{nb_path.name} downloads HF models without /tmp/hf_cache or clear_hf_cache() (risks disk full)")

    # Cross-check explicit dataset file lookups (rglob, read_csv, script paths) against staged data_dir
    ref_patterns = [
        re.compile(r"""\.rglob\(\s*['"]([^'"*?{}]+)['"]\s*\)"""),
        re.compile(r"""sys\.executable\s*,\s*['"]([^'"*?{}]+\.py)['"]"""),
        re.compile(r"""['"]([A-Za-z0-9_.-]+\.(?:csv|npy|npz))['"]"""),
    ]
    checked_refs: set[str] = set()
    for pat in ref_patterns:
        for m in pat.finditer(full_src):
            ref = m.group(1)
            base = Path(ref).name
            # Ignore common output patterns assembled on Kaggle
            if base in checked_refs or base.endswith(("_oof.csv", "_summary.json")):
                continue
            checked_refs.add(base)
            # Only require existence for input-looking refs from rglob/sys.executable or explicit data files
            if pat is ref_patterns[0] or pat is ref_patterns[1] or base.startswith(("exp", "folds_", "pseudo_")):
                if base not in data_basenames and not (data_dir / ref).is_file():
                    rep.fail(f"Notebook references {ref!r} which is missing from staged dataset {data_dir}")

    # Check argparse nargs="+" called with empty flag list in notebook command lists
    list_blocks = re.findall(r"\[([^\[\]]{20,1200})\]", full_src, re.DOTALL)
    for blk in list_blocks:
        strs = re.findall(r"""['"]([^'"]+)['"]""", blk)
        py_hits = [Path(s).name for s in strs if s.endswith(".py")]
        if not py_hits:
            continue
        specs = arg_specs.get(py_hits[0], {})
        for idx_s, tok in enumerate(strs):
            if tok.startswith("--") and specs.get(tok) == "+":
                nxt = strs[idx_s + 1] if idx_s + 1 < len(strs) else None
                if nxt is None or nxt.startswith("--"):
                    rep.fail(f"Notebook calls {py_hits[0]} with empty flag {tok!r}, but {py_hits[0]} sets nargs='+' (must be '*')")

    rep.ok(f"Checked notebook {nb_path.name} ({len(nb.get('cells', []))} cells)")


def _check_data_files(data_dir: Path, rep: Report) -> None:
    csv_files = sorted(data_dir.rglob("*.csv"))
    for cf in csv_files:
        rel = cf.relative_to(data_dir).as_posix()
        try:
            df = pd.read_csv(cf)
            if len(df) == 0:
                rep.fail(f"Empty CSV: {rel}")
                continue
            if {"split", "orig_pos", "id"}.issubset(df.columns):
                te = df[df["split"] == "test"]
                if len(te) == 0:
                    rep.fail(f"{rel}: 0 test rows")
                else:
                    pos = np.sort(te["orig_pos"].to_numpy(int))
                    if not np.array_equal(pos, np.arange(len(te))):
                        rep.fail(f"{rel}: test orig_pos is not contiguous 0..{len(te) - 1}")
                    if te["id"].isna().any() or te["id"].duplicated().any():
                        rep.fail(f"{rel}: NaN or duplicate test id")
            if {"seed", "fold", "id"}.issubset(df.columns):
                if df[["seed", "fold", "id"]].isna().any().any():
                    rep.fail(f"{rel}: NaNs in seed/fold/id")
        except Exception as exc:
            rep.fail(f"Failed reading CSV {rel}: {exc}")

    npy_files = sorted(data_dir.rglob("*.npy"))
    for nf in npy_files:
        rel = nf.relative_to(data_dir).as_posix()
        try:
            arr = np.load(nf)
            if arr.size == 0 or not np.isfinite(arr).all():
                rep.fail(f"Empty or non-finite values in NPY: {rel}")
                continue
            if nf.name.startswith("pseudo_") and arr.ndim == 2 and arr.shape[1] == 4:
                if not (arr[:, :-1] >= arr[:, 1:] - 1e-7).all():
                    rep.fail(f"Non-monotone ordinal pseudo-labels in {rel}")
                if (arr <= 0.0).any() or (arr >= 1.0).any():
                    rep.fail(f"Out-of-range (0,1) values in pseudo-labels {rel}")
        except Exception as exc:
            rep.fail(f"Failed reading NPY {rel}: {exc}")

    npz_files = sorted(data_dir.rglob("*.npz"))
    for zf in npz_files:
        rel = zf.relative_to(data_dir).as_posix()
        try:
            with np.load(zf) as z:
                for k in z.files:
                    arr = z[k]
                    if np.issubdtype(arr.dtype, np.number) and not np.isfinite(arr).all():
                        rep.fail(f"Non-finite values in NPZ {rel}[{k}]")
        except Exception as exc:
            rep.fail(f"Failed reading NPZ {rel}: {exc}")

    rep.ok(f"Checked data files: {len(csv_files)} CSV, {len(npy_files)} NPY, {len(npz_files)} NPZ")


def _run_cpu_selftest(cmd: str, rep: Report) -> None:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    print(f"[INFO] Running CPU-only self-test (CUDA_VISIBLE_DEVICES=-1): {cmd}", flush=True)
    proc = subprocess.run(cmd, shell=True, env=env)
    if proc.returncode != 0:
        rep.fail(f"Self-test command exited with code {proc.returncode}")
    else:
        rep.ok("Local CPU-only self-test passed (exit 0)")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True, help="Staged Kaggle dataset directory")
    ap.add_argument("--nb-dir", required=True, help="Staged Kaggle kernel/notebook directory")
    ap.add_argument("--run-selftest-cmd", default="", help="Optional CPU-only self-test command")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    nb_dir = Path(args.nb_dir)
    rep = Report()

    if not data_dir.is_dir():
        rep.fail(f"Missing --data-dir: {data_dir}")
    if not nb_dir.is_dir():
        rep.fail(f"Missing --nb-dir: {nb_dir}")

    if data_dir.is_dir() and nb_dir.is_dir():
        _, nb_path = _check_metadata(data_dir, nb_dir, rep)
        _check_hygiene(data_dir, nb_dir, rep)
        arg_specs = _check_python_files(data_dir, rep)
        if nb_path is not None:
            _check_notebook(nb_path, data_dir, arg_specs, rep)
        _check_data_files(data_dir, rep)
        if args.run_selftest_cmd and not rep.errors:
            _run_cpu_selftest(args.run_selftest_cmd, rep)

    print(
        f"\nPREFLIGHT SUMMARY: {len(rep.passes)} PASS | {len(rep.warns)} WARN | {len(rep.errors)} FAIL",
        flush=True,
    )
    if rep.errors:
        print("RESULT: PREFLIGHT FAILED — DO NOT PUSH TO KAGGLE.", flush=True)
        return 1
    print("RESULT: PREFLIGHT PASSED — SAFE TO UPLOAD & PUSH.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
