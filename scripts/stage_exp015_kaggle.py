"""Stage EXP-015 private Kaggle dataset + notebook (Cross-Family Teacher Distillation).

    .venv-gpu\\Scripts\\python.exe -m scripts.stage_exp015_kaggle
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

R = Path(__file__).resolve().parents[1]
S = R / "outputs" / "kaggle_staging"
D = S / "exp015_data"
K = S / "exp015_nb"


def _make_notebook() -> dict:
    cells = [
        {
            "cell_type": "markdown",
            "id": "md-exp015-header",
            "metadata": {},
            "source": [
                "# EXP-015: Strictly Fold-Isolated Cross-Family Teacher Distillation (`GPU T4 x2`)\n\n",
                "- **Clean text:** `data/interim/exp008_texts.csv` (0% S2-TLDR fill-in).\n",
                "- **Teacher:** Strictly fold-isolated Cross-Family ensemble (`j3 + eq05 + eq08 + A + oa_knn + q10_ord_res`, 15-fold OOF `AUC ~0.8202`, `FixedT55 ~0.6315`), precomputed into 16 `.npy` files (`pseudo_s{s}_f{k}.npy` + `pseudo_full.npy`).\n",
                "- **Priorities 1-5 (`--pl-weight 0.45`):** `xf_pl_e5_large`, `xf_pl_roberta_large`, `xf_pl_specter2`, `xf_pl_bge_large`, `xf_pl_scibert`.\n",
                "- **Priority 6 (Seed-0 Gated):** `xf_pl_deberta_v3_large` (`--min-auc 0.785`).\n",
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
                'WORK_DIR = Path("/kaggle/working/exp015_code")\n',
                'DATA_DIR = WORK_DIR / "data" / "interim"\n',
                'PSEUDO_DIR = WORK_DIR / "data" / "pseudo"\n',
                'OUT_DIR = Path("/kaggle/working/exp015_outputs")\n',
                'for d in (DATA_DIR, PSEUDO_DIR, OUT_DIR, OUT_DIR / "folds", OUT_DIR / "locks"):\n',
                "    d.mkdir(parents=True, exist_ok=True)\n",
                "\n",
                "candidates = [\n",
                "    p.parent.parent\n",
                '    for p in INPUT_ROOT.rglob("kaggle_exp015_xf_pl.py")\n',
                '    if p.parent.name == "scripts"\n',
                "]\n",
                "if not candidates:\n",
                '    raise FileNotFoundError("Missing scripts/kaggle_exp015_xf_pl.py under /kaggle/input!")\n',
                "code_root = sorted(candidates, key=lambda p: len(p.parts))[0]\n",
                'print("Found code_root:", code_root, flush=True)\n',
                "\n",
                'for sub in ("scripts", "tools"):\n',
                "    shutil.copytree(code_root / sub, WORK_DIR / sub, dirs_exist_ok=True)\n",
                'for fname in ("exp008_texts.csv", "folds_15.csv"):\n',
                '    src_f = code_root / "data" / "interim" / fname\n',
                "    if not src_f.is_file():\n",
                "        src_f = next(INPUT_ROOT.rglob(fname))\n",
                "    shutil.copy2(src_f, DATA_DIR / fname)\n",
                "\n",
                'pseudo_full_cand = next(INPUT_ROOT.rglob("pseudo_full.npy"), None)\n',
                "if pseudo_full_cand is None:\n",
                '    raise FileNotFoundError("Missing pseudo_full.npy under /kaggle/input!")\n',
                "src_pseudo_dir = pseudo_full_cand.parent\n",
                'print("Found pseudo_dir:", src_pseudo_dir, flush=True)\n',
                'for pf in src_pseudo_dir.glob("*"):\n',
                "    if pf.is_file():\n",
                "        shutil.copy2(pf, PSEUDO_DIR / pf.name)\n",
                "\n",
                'for lp in (OUT_DIR / "locks").glob("*.lock"):\n',
                "    lp.unlink(missing_ok=True)\n",
                "\n",
                "os.chdir(WORK_DIR)\n",
                "subprocess.check_call([\n",
                '    sys.executable, "scripts/kaggle_exp015_xf_pl.py",\n',
                '    "--mode", "self_test",\n',
                '    "--data-dir", str(DATA_DIR),\n',
                '    "--pseudo-dir", str(PSEUDO_DIR),\n',
                '    "--out-dir", str(OUT_DIR),\n',
                "])\n",
                "clear_hf_cache()\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "id": "cell-3-priorities-1-5",
            "metadata": {},
            "outputs": [],
            "source": [
                "import threading\n",
                "from huggingface_hub import snapshot_download\n",
                "from scripts.kaggle_exp015_xf_pl import PRESETS\n",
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
                "MAIN_PRESETS = [\n",
                '    "xf_pl_e5_large",\n',
                '    "xf_pl_roberta_large",\n',
                '    "xf_pl_specter2",\n',
                '    "xf_pl_bge_large",\n',
                '    "xf_pl_scibert",\n',
                "]\n",
                'print("=== EXP-015 PRIORITIES 1-5: Cross-Family Teacher Distillation (pl_weight=0.45) ===", flush=True)\n',
                "for preset in MAIN_PRESETS:\n",
                "    if time.time() >= DEADLINE_EPOCH - 900:\n",
                '        print(f"[DEADLINE] Stopping before {preset}.", flush=True)\n',
                "        break\n",
                "    cfg = PRESETS[preset]\n",
                '    print(f"\\n--- {preset} ({cfg[\'model_name\']}) ---", flush=True)\n',
                '    snapshot_download(cfg["model_name"])\n',
                "    cmd = [\n",
                '        sys.executable, "scripts/kaggle_exp015_xf_pl.py",\n',
                '        "--mode", "worker", "--preset", preset,\n',
                '        "--data-dir", str(DATA_DIR), "--pseudo-dir", str(PSEUDO_DIR),\n',
                '        "--out-dir", str(OUT_DIR), "--pl-weight", "0.45",\n',
                '        "--seeds", "0", "1", "2", "--test-seeds", "0", "1", "2",\n',
                '        "--deadline-epoch", str(int(DEADLINE_EPOCH)),\n',
                "    ]\n",
                '    rcs = run_dual_workers([(g, f"GPU{g}|{preset}", list(cmd)) for g in range(max(1, min(2, n_gpus)))])\n',
                '    print(f"{preset} workers exited: {rcs}", flush=True)\n',
                "    subprocess.run([\n",
                '        sys.executable, "scripts/kaggle_exp015_xf_pl.py",\n',
                '        "--mode", "assemble", "--preset", preset,\n',
                '        "--data-dir", str(DATA_DIR), "--out-dir", str(OUT_DIR),\n',
                "    ], check=False)\n",
                "    clear_hf_cache()\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "id": "cell-4-priority6-deberta-gated",
            "metadata": {},
            "outputs": [],
            "source": [
                'DEB_PRESET = "xf_pl_deberta_v3_large"\n',
                'print("\\n=== PRIORITY 6: Seed-0 Gated DeBERTa-v3-large ===", flush=True)\n',
                'if (OUT_DIR / "deberta_skip.txt").exists():\n',
                '    print("[SKIP] deberta_skip.txt present from self_test.", flush=True)\n',
                "elif time.time() >= DEADLINE_EPOCH - 3600:\n",
                '    print("[DEADLINE] Not enough budget remaining (< 60 min) for DeBERTa-v3-large.", flush=True)\n',
                "else:\n",
                '    snapshot_download(PRESETS[DEB_PRESET]["model_name"])\n',
                "    cmd_s0 = [\n",
                '        sys.executable, "scripts/kaggle_exp015_xf_pl.py",\n',
                '        "--mode", "worker", "--preset", DEB_PRESET,\n',
                '        "--data-dir", str(DATA_DIR), "--pseudo-dir", str(PSEUDO_DIR),\n',
                '        "--out-dir", str(OUT_DIR), "--pl-weight", "0.45",\n',
                '        "--seeds", "0", "--test-seeds",\n',
                '        "--deadline-epoch", str(int(DEADLINE_EPOCH)),\n',
                "    ]\n",
                '    rcs0 = run_dual_workers([(g, f"GPU{g}|{DEB_PRESET}_s0", list(cmd_s0)) for g in range(max(1, min(2, n_gpus)))])\n',
                '    print(f"{DEB_PRESET} Seed-0 workers exited: {rcs0}", flush=True)\n',
                "    subprocess.check_call([\n",
                '        sys.executable, "scripts/kaggle_exp015_xf_pl.py",\n',
                '        "--mode", "seed0_gate", "--preset", DEB_PRESET,\n',
                '        "--data-dir", str(DATA_DIR), "--out-dir", str(OUT_DIR), "--min-auc", "0.785",\n',
                "    ])\n",
                '    if not (OUT_DIR / f"{DEB_PRESET}_gate_fail.txt").exists() and time.time() < DEADLINE_EPOCH - 1200:\n',
                "        cmd_rest = [\n",
                '            sys.executable, "scripts/kaggle_exp015_xf_pl.py",\n',
                '            "--mode", "worker", "--preset", DEB_PRESET,\n',
                '            "--data-dir", str(DATA_DIR), "--pseudo-dir", str(PSEUDO_DIR),\n',
                '            "--out-dir", str(OUT_DIR), "--pl-weight", "0.45",\n',
                '            "--seeds", "1", "2", "--test-seeds", "0", "1", "2",\n',
                '            "--deadline-epoch", str(int(DEADLINE_EPOCH)),\n',
                "        ]\n",
                '        rcs_r = run_dual_workers([(g, f"GPU{g}|{DEB_PRESET}_rest", list(cmd_rest)) for g in range(max(1, min(2, n_gpus)))])\n',
                '        print(f"{DEB_PRESET} Seeds 1-2 + Test exited: {rcs_r}", flush=True)\n',
                "        subprocess.run([\n",
                '            sys.executable, "scripts/kaggle_exp015_xf_pl.py",\n',
                '            "--mode", "assemble", "--preset", DEB_PRESET,\n',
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
                'print(f"\\n=== EXP-015 FINAL SUMMARY (elapsed {(time.time() - START_TIME)/60:.1f} min) ===")\n',
                'for sp in sorted(OUT_DIR.glob("*_summary.json")):\n',
                '    sm = json.loads(sp.read_text(encoding="utf-8"))\n',
                '    a = sm["aucs"]\n',
                '    print(f"  {sm[\'preset\']:26s} | AUC={a[\'all\']:.4f} abs1={a[\'has_abs_1\']:.4f} abs0={a[\'has_abs_0\']:.4f} lics={a[\'lics\']:.4f} cav={a[\'cav\']:.4f} | T55={sm[\'fixed_t55\']:.5f} (ts={sm[\'n_test_seeds\']})")\n',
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
    (D / "data" / "pseudo").mkdir(parents=True)

    # Trainer without BOM, LF line endings
    trainer_src = R / "scripts" / "kaggle_exp015_xf_pl.py"
    trainer_txt = trainer_src.read_text(encoding="utf-8-sig").replace("\r\n", "\n")
    trainer_src.write_text(trainer_txt, encoding="utf-8", newline="\n")
    shutil.copy2(trainer_src, D / "scripts" / "kaggle_exp015_xf_pl.py")
    (D / "scripts" / "__init__.py").write_text("", encoding="utf-8", newline="\n")
    shutil.copy2(R / "tools" / "score.py", D / "tools" / "score.py")

    for f in ("exp008_texts.csv", "folds_15.csv"):
        shutil.copy2(R / "data" / "interim" / f, D / "data" / "interim" / f)

    pseudo_src = R / "data" / "interim" / "exp015_pseudo"
    pseudo_files = sorted(pseudo_src.glob("*.npy")) + [pseudo_src / "pseudo_meta.json"]
    assert len(list(pseudo_src.glob("*.npy"))) == 16, "Expected 16 pseudo .npy files in data/interim/exp015_pseudo/"
    for pf in pseudo_files:
        assert pf.is_file(), f"Missing {pf}"
        shutil.copy2(pf, D / "data" / "pseudo" / pf.name)

    (D / "dataset-metadata.json").write_text(
        json.dumps({
            "title": "co3029-exp015-xfpl-data",
            "id": "namphmhong1/co3029-exp015-xfpl-data",
            "licenses": [{"name": "CC0-1.0"}],
        }, indent=2),
        encoding="utf-8",
        newline="\n",
    )

    if K.exists():
        shutil.rmtree(K)
    K.mkdir(parents=True)
    nb = _make_notebook()
    nb_path = K / "co3029-exp015-xfpl-t4x2.ipynb"
    nb_path.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8", newline="\n")
    (K / "kernel-metadata.json").write_text(
        json.dumps({
            "id": "namphmhong1/co3029-exp015-xfpl-t4x2",
            "title": "co3029-exp015-xfpl-t4x2",
            "code_file": "co3029-exp015-xfpl-t4x2.ipynb",
            "language": "python",
            "kernel_type": "notebook",
            "is_private": True,
            "enable_gpu": True,
            "enable_tpu": False,
            "enable_internet": True,
            "keywords": ["gpu"],
            "dataset_sources": ["namphmhong1/co3029-exp015-xfpl-data"],
            "kernel_sources": [],
            "competition_sources": [],
            "model_sources": [],
            "machine_shape": "NvidiaTeslaT4",
        }, indent=2),
        encoding="utf-8",
        newline="\n",
    )
    shutil.copy2(nb_path, R / "notebooks" / "kaggle_exp015_xfpl.ipynb")
    print("Staged EXP-015 dataset:", D)
    print("Staged EXP-015 kernel :", K)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
