"""Stage EXP-017 private Kaggle dataset + notebook (Multi-Arch Retrieval + `ctx_rich_text` + 0% PL + IW).

    .venv-gpu\\Scripts\\python.exe -m scripts.stage_exp017_kaggle
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

R = Path(__file__).resolve().parents[1]
S = R / "outputs" / "kaggle_staging"
D = S / "exp017_data"
K = S / "exp017_nb"


def _make_notebook() -> dict:
    cells = [
        {
            "cell_type": "markdown",
            "id": "md-exp017-header",
            "metadata": {},
            "source": [
                "# EXP-017: Multi-Arch Retrieval Encoders + `ctx_rich_text` + `0% PL` + Importance Weighting (`GPU T4 x2`)\n\n",
                "- **Clean text:** `data/interim/exp017_texts.csv` (`ctx_rich_text` = Venue/Pos/Source + Title + Authors + Topics + Neighbors, 0% abstract, 0% S2-TLDR).\n",
                "- **Pure hard-label + IW (`0% PL`):** `iclp=0.35`, `kr>=2024=0.50`, removing cross-family PL collinearity.\n",
                "- **Priority 1 (Full):** `rich_hard_bge_m3` (`BAAI/bge-m3`).\n",
                "- **Priorities 2-6 (Seed-0 Gated `--min-auc 0.785`):** `rich_hard_gte_large`, `rich_hard_arctic_l_v2`, `rich_hard_me5_large`, `rich_hard_qwen3_06b`, `ctx_hard_bge_m3`.\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "id": "cell-1-env",
            "metadata": {},
            "outputs": [],
            "source": [
                "import os\n",
                "import shutil\n",
                "import subprocess\n",
                "import sys\n",
                "import time\n",
                "from pathlib import Path\n",
                "\n",
                "START_TIME = time.time()\n",
                "DEADLINE_EPOCH = START_TIME + 10.5 * 3600.0\n",
                "\n",
                'os.environ["HF_HOME"] = "/tmp/hf_cache"\n',
                'os.environ["TOKENIZERS_PARALLELISM"] = "false"\n',
                'os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"\n',
                'os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"\n',
                "\n",
                'if shutil.which("nvidia-smi"):\n',
                "    subprocess.run(\n",
                '        ["nvidia-smi", "--query-gpu=index,name,memory.total,memory.free", "--format=csv,noheader"],\n',
                "        check=False,\n",
                "    )\n",
                "\n",
                'subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "torchao"], check=False)\n',
                "\n",
                "import torch\n",
                "import transformers\n",
                "\n",
                "n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0\n",
                'print(f"Python={sys.version.split()[0]} | torch={torch.__version__} | transformers={transformers.__version__} | GPUs={n_gpus}")\n',
                "for i in range(n_gpus):\n",
                "    p = torch.cuda.get_device_properties(i)\n",
                '    print(f"  GPU {i}: {p.name} ({p.total_memory / (1024**3):.1f} GB, cc={p.major}.{p.minor})")\n',
                "\n",
                "def clear_hf_cache() -> None:\n",
                '    for sub in ("hub", "xet"):\n',
                '        shutil.rmtree(Path(os.environ["HF_HOME"]) / sub, ignore_errors=True)\n',
                "\n",
                'for p in ("/tmp", "/kaggle/working"):\n',
                "    if os.path.exists(p):\n",
                "        u = shutil.disk_usage(p)\n",
                '        print(f"[Disk] {p}: {u.free / (1024**3):.1f} GB free / {u.total / (1024**3):.1f} GB total")\n',
                "clear_hf_cache()\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "id": "cell-2-prep-selftest",
            "metadata": {},
            "outputs": [],
            "source": [
                'INPUT_ROOT = Path("/kaggle/input")\n',
                'WORK_DIR = Path("/kaggle/working/exp017_code")\n',
                'DATA_DIR = WORK_DIR / "data" / "interim"\n',
                'OUT_DIR = Path("/kaggle/working/exp017_outputs")\n',
                'for d in (DATA_DIR, OUT_DIR, OUT_DIR / "folds", OUT_DIR / "locks"):\n',
                "    d.mkdir(parents=True, exist_ok=True)\n",
                "\n",
                "candidates = [\n",
                "    p.parent.parent\n",
                '    for p in INPUT_ROOT.rglob("kaggle_exp017_multiarch.py")\n',
                '    if p.parent.name == "scripts"\n',
                "]\n",
                "if not candidates:\n",
                '    raise FileNotFoundError("Missing scripts/kaggle_exp017_multiarch.py under /kaggle/input!")\n',
                "code_root = sorted(candidates, key=lambda p: len(p.parts))[0]\n",
                'print("Found code_root:", code_root, flush=True)\n',
                "\n",
                'for sub in ("scripts", "tools"):\n',
                "    shutil.copytree(code_root / sub, WORK_DIR / sub, dirs_exist_ok=True)\n",
                'for fname in ("exp017_texts.csv", "folds_15.csv"):\n',
                '    src_f = code_root / "data" / "interim" / fname\n',
                "    if not src_f.is_file():\n",
                "        src_f = next(INPUT_ROOT.rglob(fname))\n",
                "    shutil.copy2(src_f, DATA_DIR / fname)\n",
                "\n",
                'for lp in (OUT_DIR / "locks").glob("*.lock"):\n',
                "    lp.unlink(missing_ok=True)\n",
                "\n",
                "os.chdir(WORK_DIR)\n",
                "subprocess.check_call([\n",
                '    sys.executable, "scripts/kaggle_exp017_multiarch.py",\n',
                '    "--mode", "self_test",\n',
                '    "--data-dir", str(DATA_DIR),\n',
                '    "--out-dir", str(OUT_DIR),\n',
                "])\n",
                "clear_hf_cache()\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "id": "cell-3-priority1-bgem3",
            "metadata": {},
            "outputs": [],
            "source": [
                "import threading\n",
                "from huggingface_hub import snapshot_download\n",
                "from scripts.kaggle_exp017_multiarch import PRESETS\n",
                "\n",
                "def run_dual_workers(gpu_cmds: list[tuple[int, str, list[str]]]) -> dict[str, int]:\n",
                "    procs, threads, rcs = [], [], {}\n",
                "    for gpu_idx, label, cmd in gpu_cmds:\n",
                "        env = os.environ.copy()\n",
                '        env["CUDA_VISIBLE_DEVICES"] = str(gpu_idx % max(1, n_gpus))\n',
                "        p = subprocess.Popen(\n",
                "            cmd, cwd=str(WORK_DIR), env=env,\n",
                "            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,\n",
                "            text=True, bufsize=1,\n",
                "        )\n",
                "        procs.append((label, p))\n",
                "        def _pump(pipe, tag):\n",
                "            for line in pipe:\n",
                '                print(f"[{tag}] {line}", end="", flush=True)\n',
                "            pipe.close()\n",
                "        t = threading.Thread(target=_pump, args=(p.stdout, label), daemon=True)\n",
                "        t.start()\n",
                "        threads.append(t)\n",
                "    for label, p in procs:\n",
                "        rcs[label] = p.wait()\n",
                "    for t in threads:\n",
                "        t.join()\n",
                "    return rcs\n",
                "\n",
                'P1 = "rich_hard_bge_m3"\n',
                'print("=== EXP-017 PRIORITY 1: rich_hard_bge_m3 (0% PL, iclp=0.35, kr24=0.50) ===", flush=True)\n',
                'if time.time() < DEADLINE_EPOCH - 900:\n',
                '    cfg = PRESETS[P1]\n',
                '    print(f"\\n--- {P1} ({cfg[\'model_name\']}) ---", flush=True)\n',
                '    snapshot_download(cfg["model_name"])\n',
                "    cmd_p1 = [\n",
                '        sys.executable, "scripts/kaggle_exp017_multiarch.py",\n',
                '        "--mode", "worker", "--preset", P1,\n',
                '        "--data-dir", str(DATA_DIR), "--out-dir", str(OUT_DIR),\n',
                '        "--iclp-w", "0.35", "--kr24-w", "0.50",\n',
                '        "--seeds", "0", "1", "2", "--test-seeds", "0", "1", "2",\n',
                '        "--deadline-epoch", str(int(DEADLINE_EPOCH)),\n',
                "    ]\n",
                '    rcs = run_dual_workers([(g, f"GPU{g}|{P1}", list(cmd_p1)) for g in range(max(1, min(2, n_gpus)))])\n',
                '    print(f"{P1} workers exited: {rcs}", flush=True)\n',
                "    subprocess.run([\n",
                '        sys.executable, "scripts/kaggle_exp017_multiarch.py",\n',
                '        "--mode", "assemble", "--preset", P1,\n',
                '        "--data-dir", str(DATA_DIR), "--out-dir", str(OUT_DIR),\n',
                "    ], check=False)\n",
                "    clear_hf_cache()\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "id": "cell-4-priorities-2-6-gated",
            "metadata": {},
            "outputs": [],
            "source": [
                "GATED_PRESETS = [\n",
                '    ("rich_hard_gte_large", 900),\n',
                '    ("rich_hard_arctic_l_v2", 900),\n',
                '    ("rich_hard_me5_large", 900),\n',
                '    ("rich_hard_qwen3_06b", 1200),\n',
                '    ("ctx_hard_bge_m3", 900),\n',
                "]\n",
                'print("\\n=== EXP-017 PRIORITIES 2-6: Seed-0 Gated (--min-auc 0.785) ===", flush=True)\n',
                "for preset, min_rem_sec in GATED_PRESETS:\n",
                "    cfg = PRESETS[preset]\n",
                '    if (OUT_DIR / f"{preset}_skip.txt").exists():\n',
                '        print(f"[SKIP] {preset}: {preset}_skip.txt present from self_test.", flush=True)\n',
                "        continue\n",
                "    if time.time() >= DEADLINE_EPOCH - min_rem_sec:\n",
                '        print(f"[DEADLINE] Not enough budget remaining for {preset}.", flush=True)\n',
                "        continue\n",
                '    print(f"\\n--- {preset} ({cfg[\'model_name\']}) [Seed-0 Gate] ---", flush=True)\n',
                '    snapshot_download(cfg["model_name"])\n',
                "    cmd_s0 = [\n",
                '        sys.executable, "scripts/kaggle_exp017_multiarch.py",\n',
                '        "--mode", "worker", "--preset", preset,\n',
                '        "--data-dir", str(DATA_DIR), "--out-dir", str(OUT_DIR),\n',
                '        "--iclp-w", "0.35", "--kr24-w", "0.50",\n',
                '        "--seeds", "0", "--test-seeds",\n',
                '        "--deadline-epoch", str(int(DEADLINE_EPOCH)),\n',
                "    ]\n",
                '    rcs0 = run_dual_workers([(g, f"GPU{g}|{preset}_s0", list(cmd_s0)) for g in range(max(1, min(2, n_gpus)))])\n',
                '    print(f"{preset} Seed-0 workers exited: {rcs0}", flush=True)\n',
                "    subprocess.check_call([\n",
                '        sys.executable, "scripts/kaggle_exp017_multiarch.py",\n',
                '        "--mode", "seed0_gate", "--preset", preset,\n',
                '        "--data-dir", str(DATA_DIR), "--out-dir", str(OUT_DIR), "--min-auc", "0.785",\n',
                "    ])\n",
                '    if not (OUT_DIR / f"{preset}_gate_fail.txt").exists() and time.time() < DEADLINE_EPOCH - 900:\n',
                "        cmd_rest = [\n",
                '            sys.executable, "scripts/kaggle_exp017_multiarch.py",\n',
                '            "--mode", "worker", "--preset", preset,\n',
                '            "--data-dir", str(DATA_DIR), "--out-dir", str(OUT_DIR),\n',
                '            "--iclp-w", "0.35", "--kr24-w", "0.50",\n',
                '            "--seeds", "1", "2", "--test-seeds", "0", "1", "2",\n',
                '            "--deadline-epoch", str(int(DEADLINE_EPOCH)),\n',
                "        ]\n",
                '        rcs_r = run_dual_workers([(g, f"GPU{g}|{preset}_rest", list(cmd_rest)) for g in range(max(1, min(2, n_gpus)))])\n',
                '        print(f"{preset} Seeds 1-2 + Test exited: {rcs_r}", flush=True)\n',
                "        subprocess.run([\n",
                '            sys.executable, "scripts/kaggle_exp017_multiarch.py",\n',
                '            "--mode", "assemble", "--preset", preset,\n',
                '            "--data-dir", str(DATA_DIR), "--out-dir", str(OUT_DIR),\n',
                "        ], check=False)\n",
                "    clear_hf_cache()\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "id": "cell-5-manifest",
            "metadata": {},
            "outputs": [],
            "source": [
                "import json\n",
                "\n",
                'print(f"\\n=== EXP-017 FINAL SUMMARY (elapsed {(time.time() - START_TIME)/60:.1f} min) ===")\n',
                'for sp in sorted(OUT_DIR.glob("*_summary.json")):\n',
                '    sm = json.loads(sp.read_text(encoding="utf-8"))\n',
                '    a = sm["aucs"]\n',
                '    print(f"  {sm[\'preset\']:24s} | AUC={a[\'all\']:.4f} abs1={a[\'has_abs_1\']:.4f} abs0={a[\'has_abs_0\']:.4f} lics={a[\'lics\']:.4f} cav={a[\'cav\']:.4f} | T55={sm[\'fixed_t55\']:.5f} (ts={sm[\'n_test_seeds\']})")\n',
                'print("\\nOutput files:")\n',
                'for p in sorted(OUT_DIR.glob("*")):\n',
                "    if p.is_file():\n",
                '        print(f"  {p.name:42s} {p.stat().st_size / 1024:8.1f} KB")\n',
            ],
        },
    ]
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.13"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main() -> int:
    if D.exists():
        shutil.rmtree(D)
    (D / "scripts").mkdir(parents=True)
    (D / "tools").mkdir()
    (D / "data" / "interim").mkdir(parents=True)

    for rel_src in (Path("scripts/kaggle_exp017_multiarch.py"), Path("tools/score.py")):
        src_p = R / rel_src
        txt = src_p.read_text(encoding="utf-8-sig").replace("\r\n", "\n")
        if rel_src.parts[0] == "scripts":
            src_p.write_text(txt, encoding="utf-8", newline="\n")
        (D / rel_src).write_text(txt, encoding="utf-8", newline="\n")

    (D / "scripts" / "__init__.py").write_text("", encoding="utf-8", newline="\n")

    for f in ("exp017_texts.csv", "folds_15.csv"):
        src_f = R / "data" / "interim" / f
        assert src_f.is_file(), f"Missing {src_f}"
        shutil.copy2(src_f, D / "data" / "interim" / f)

    (D / "dataset-metadata.json").write_text(
        json.dumps({
            "title": "co3029-exp017-multiarch-data",
            "id": "namphmhong1/co3029-exp017-multiarch-data",
            "licenses": [{"name": "CC0-1.0"}],
        }, indent=2),
        encoding="utf-8",
        newline="\n",
    )

    if K.exists():
        shutil.rmtree(K)
    K.mkdir(parents=True)
    nb = _make_notebook()
    nb_path = K / "co3029-exp017-multiarch-t4x2.ipynb"
    nb_path.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8", newline="\n")
    (K / "kernel-metadata.json").write_text(
        json.dumps({
            "id": "namphmhong1/co3029-exp017-multiarch-t4x2",
            "title": "co3029-exp017-multiarch-t4x2",
            "code_file": "co3029-exp017-multiarch-t4x2.ipynb",
            "language": "python",
            "kernel_type": "notebook",
            "is_private": True,
            "enable_gpu": True,
            "enable_tpu": False,
            "enable_internet": True,
            "keywords": ["gpu"],
            "dataset_sources": ["namphmhong1/co3029-exp017-multiarch-data"],
            "kernel_sources": [],
            "competition_sources": [],
            "model_sources": [],
            "machine_shape": "NvidiaTeslaT4",
        }, indent=2),
        encoding="utf-8",
        newline="\n",
    )
    shutil.copy2(nb_path, R / "notebooks" / "kaggle_exp017_multiarch.ipynb")
    print("Staged EXP-017 dataset:", D)
    print("Staged EXP-017 kernel :", K)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
