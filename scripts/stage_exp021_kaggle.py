"""Stage shared EXP-021 Private Kaggle dataset + TWO parallel T4x2 notebooks:
  - Dataset:    khnhtrnvi/co3029-exp021-top1-data   (outputs/kaggle_staging/exp021_data)
  - Notebook A: khnhtrnvi/co3029-exp021a-llm-judge-t4x2  (outputs/kaggle_staging/exp021a_nb)
  - Notebook B: khnhtrnvi/co3029-exp021b-venue-toc-t4x2  (outputs/kaggle_staging/exp021b_nb)

Run:
    .venv-gpu\\Scripts\\python.exe -m scripts.stage_exp021_kaggle [--owner khnhtrnvi]
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

R = Path(__file__).resolve().parents[1]
S = R / "outputs" / "kaggle_staging"
D = S / "exp021_data"
KA = S / "exp021a_nb"
KB = S / "exp021b_nb"


def _common_env_cell(cutoff_hours: float = 9.5) -> dict:
    return {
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
            f"DEADLINE_EPOCH = START_TIME + {cutoff_hours} * 3600.0\n",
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
    }


def _prep_cell(tag: str, trainer_file: str, extra_data_files: tuple[str, ...]) -> dict:
    files_tuple = ", ".join(f'"{f}"' for f in extra_data_files)
    return {
        "cell_type": "code",
        "execution_count": None,
        "id": "cell-2-prep-selftest",
        "metadata": {},
        "outputs": [],
        "source": [
            'INPUT_ROOT = Path("/kaggle/input")\n',
            f'WORK_DIR = Path("/kaggle/working/{tag}_code")\n',
            'DATA_DIR = WORK_DIR / "data" / "interim"\n',
            f'OUT_DIR = Path("/kaggle/working/{tag}_outputs")\n',
            'for d in (DATA_DIR, OUT_DIR, OUT_DIR / "folds", OUT_DIR / "locks"):\n',
            "    d.mkdir(parents=True, exist_ok=True)\n",
            "\n",
            "candidates = [\n",
            "    p.parent.parent\n",
            f'    for p in INPUT_ROOT.rglob("{trainer_file}")\n',
            '    if p.parent.name == "scripts"\n',
            "]\n",
            "if not candidates:\n",
            f'    raise FileNotFoundError("Missing scripts/{trainer_file} under /kaggle/input!")\n',
            "code_root = sorted(candidates, key=lambda p: len(p.parts))[0]\n",
            'print("Found code_root:", code_root, flush=True)\n',
            "\n",
            'for sub in ("scripts", "tools"):\n',
            "    shutil.copytree(code_root / sub, WORK_DIR / sub, dirs_exist_ok=True)\n",
            f'for fname in ({files_tuple}):\n',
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
            f'    sys.executable, "scripts/{trainer_file}",\n',
            '    "--mode", "self_test",\n',
            '    "--data-dir", str(DATA_DIR),\n',
            '    "--out-dir", str(OUT_DIR),\n',
            "])\n",
            "clear_hf_cache()\n",
        ],
    }


def _make_nb_021a() -> dict:
    cells = [
        {
            "cell_type": "markdown",
            "id": "md-exp021a-header",
            "metadata": {},
            "source": [
                "# EXP-021a: Zero-Leakage Same-Venue Few-Shot LLM Judge (`GPU T4 x2`, Cutoff 9.5h)\n\n",
                "- Pure FP16 `device_map=\"auto\"` next-token log-prob calibration over `{'1'..'5'}` (no quantization/bitsandbytes).\n",
                "- 6 fold-isolated same-venue nearest neighbors from Stage-0 7B/8B blend, 0% TLDR, 0% leakage.\n",
                "- Priority order: `Qwen2.5-7B` (TOC -> ABS), `Qwen3-8B` (TOC -> ABS), `OLMo-2-7B` (TOC), `Phi-4-mini` (TOC).\n",
            ],
        },
        _common_env_cell(9.5),
        _prep_cell("exp021a", "kaggle_exp021a_llm_judge.py", ("exp021_texts.csv", "exp021_knn_sim.npz", "folds_15.csv")),
        {
            "cell_type": "code",
            "execution_count": None,
            "id": "cell-3-run-judges",
            "metadata": {},
            "outputs": [],
            "source": [
                "from scripts.kaggle_exp021a_llm_judge import LLM_PRESETS\n",
                "\n",
                "PRESET_ORDER = [\n",
                '    "llmj21_qwen25_7b_toc",\n',
                '    "llmj21_qwen3_8b_toc",\n',
                '    "llmj21_qwen25_7b_abs",\n',
                '    "llmj21_qwen3_8b_abs",\n',
                '    "llmj21_olmo2_7b_toc",\n',
                '    "llmj21_phi4mini_toc",\n',
                "]\n",
                "\n",
                "for preset in PRESET_ORDER:\n",
                "    cfg = LLM_PRESETS[preset]\n",
                "    rem_sec = DEADLINE_EPOCH - time.time()\n",
                "    min_rem = float(cfg['min_rem_sec'])\n",
                '    print(f"\\n[BUDGET] elapsed={(time.time()-START_TIME)/3600:.2f}h | rem_to_9.5h={rem_sec/3600:.2f}h | preset={preset}", flush=True)\n',
                "    if rem_sec < min_rem:\n",
                '        print(f"[DEADLINE] Skipping {preset} (remaining {rem_sec/60:.1f}m < {min_rem/60:.1f}m).", flush=True)\n',
                "        continue\n",
                "    try:\n",
                "        rc = subprocess.run([\n",
                '            sys.executable, "scripts/kaggle_exp021a_llm_judge.py",\n',
                '            "--mode", "run_preset",\n',
                '            "--preset", preset,\n',
                '            "--data-dir", str(DATA_DIR),\n',
                '            "--out-dir", str(OUT_DIR),\n',
                '            "--deadline-epoch", str(int(DEADLINE_EPOCH)),\n',
                "        ], check=False).returncode\n",
                '        print(f"[EXIT] {preset}: rc={rc}", flush=True)\n',
                "    except Exception as exc:\n",
                '        print(f"[WARN] {preset} raised {exc}; continuing.", flush=True)\n',
                "    clear_hf_cache()\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "id": "cell-4-manifest",
            "metadata": {},
            "outputs": [],
            "source": [
                "import json\n",
                'print(f"\\n=== EXP-021a SUMMARY (elapsed {(time.time()-START_TIME)/3600:.2f}h) ===")\n',
                'for sp in sorted(OUT_DIR.glob("*_summary.json")):\n',
                '    sm = json.loads(sp.read_text(encoding="utf-8"))\n',
                '    a = sm["aucs"]\n',
                "    print(\n",
                '        f"  {sm[\'preset\']:22s} | seeds={sm[\'completed_seeds\']} test={sm[\'has_test\']} | "\n',
                '        f"AUC={a[\'all\']:.4f} abs1={a[\'has_abs_1\']:.4f} abs0={a[\'has_abs_0\']:.4f} "\n',
                '        f"lics={a[\'lics\']:.4f} cav={a[\'cav\']:.4f} | T55={sm[\'fixed_t55\']:.5f}"\n',
                "    )\n",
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


def _make_nb_021b() -> dict:
    cells = [
        {
            "cell_type": "markdown",
            "id": "md-exp021b-header",
            "metadata": {},
            "source": [
                "# EXP-021b: Venue-Decoupled & TOC Multi-Arch Fine-Tuning (`GPU T4 x2`, Cutoff 9.5h)\n\n",
                "- Uniform 0%-abstract `meta_toc_text` (incl. OpenAlex Pages/Cites/Refs, Pos, Src, Vol, prev/next) + dedicated CAV full-abstract specialist.\n",
                "- Dual-GPU worker orchestration with Seed-0 Gate before Seeds 1-2 & Test; FP32 enforced for `deberta-v3-large`.\n",
            ],
        },
        _common_env_cell(9.5),
        _prep_cell("exp021b", "kaggle_exp021b_venue_toc.py", ("exp021_texts.csv", "folds_15.csv")),
        {
            "cell_type": "code",
            "execution_count": None,
            "id": "cell-3-train",
            "metadata": {},
            "outputs": [],
            "source": [
                "import threading\n",
                "from huggingface_hub import snapshot_download\n",
                "from scripts.kaggle_exp021b_venue_toc import PRESETS\n",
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
                "PRESET_SCHEDULE = [\n",
                '    ("toc21_arctic_l_v2",      3000),\n',
                '    ("toc21_me5_large",        3000),\n',
                '    ("lics21_spec_arctic_l_v2",3000),\n',
                '    ("cav21_spec_arctic_l_v2", 4200),\n',
                '    ("toc21_bge_m3",           3000),\n',
                '    ("toc21_deberta_v3_large", 4200),\n',
                '    ("toc21_qwen3_06b_lora",   2400),\n',
                "]\n",
                "\n",
                "for preset, min_rem_sec in PRESET_SCHEDULE:\n",
                "    cfg = PRESETS[preset]\n",
                "    rem_sec = DEADLINE_EPOCH - time.time()\n",
                '    print(f"\\n[BUDGET] elapsed={(time.time()-START_TIME)/3600:.2f}h | rem_to_9.5h={rem_sec/3600:.2f}h | preset={preset}", flush=True)\n',
                "    if rem_sec < min_rem_sec:\n",
                '        print(f"[DEADLINE] Skipping {preset} (remaining {rem_sec/60:.1f}m < {min_rem_sec/60:.1f}m).", flush=True)\n',
                "        continue\n",
                "\n",
                '    print(f"--- {preset} ({cfg[\'model_name\']}) [Seed-0 Gate] ---", flush=True)\n',
                '    snapshot_download(cfg["model_name"])\n',
                "    base_cmd = [\n",
                '        sys.executable, "scripts/kaggle_exp021b_venue_toc.py",\n',
                '        "--mode", "worker", "--preset", preset,\n',
                '        "--data-dir", str(DATA_DIR), "--out-dir", str(OUT_DIR),\n',
                '        "--iclp-w", "0.25", "--kr24-w", "0.45",\n',
                '        "--deadline-epoch", str(int(DEADLINE_EPOCH)),\n',
                "    ]\n",
                "    cmd_s0 = base_cmd + ['--seeds', '0', '--test-seeds']\n",
                '    rcs0 = run_dual_workers([(g, f"GPU{g}|{preset}|s0", list(cmd_s0)) for g in range(max(1, min(2, n_gpus)))])\n',
                '    print(f"{preset} seed-0 workers exited: {rcs0}", flush=True)\n',
                "\n",
                "    gate_rc = subprocess.run([\n",
                '        sys.executable, "scripts/kaggle_exp021b_venue_toc.py",\n',
                '        "--mode", "gate_eval", "--preset", preset,\n',
                '        "--data-dir", str(DATA_DIR), "--out-dir", str(OUT_DIR),\n',
                "    ], check=False).returncode\n",
                "    if gate_rc != 0:\n",
                "        clear_hf_cache()\n",
                "        continue\n",
                "\n",
                "    cmd_rest = base_cmd + ['--seeds', '1', '2', '--test-seeds', '0', '1', '2']\n",
                '    rcs1 = run_dual_workers([(g, f"GPU{g}|{preset}|rest", list(cmd_rest)) for g in range(max(1, min(2, n_gpus)))])\n',
                '    print(f"{preset} rest workers exited: {rcs1}", flush=True)\n',
                "    subprocess.run([\n",
                '        sys.executable, "scripts/kaggle_exp021b_venue_toc.py",\n',
                '        "--mode", "assemble", "--preset", preset,\n',
                '        "--data-dir", str(DATA_DIR), "--out-dir", str(OUT_DIR),\n',
                "    ], check=False)\n",
                "    clear_hf_cache()\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "id": "cell-4-manifest",
            "metadata": {},
            "outputs": [],
            "source": [
                "import json\n",
                'print(f"\\n=== EXP-021b SUMMARY (elapsed {(time.time()-START_TIME)/3600:.2f}h) ===")\n',
                'for sp in sorted(OUT_DIR.glob("*_summary.json")):\n',
                '    sm = json.loads(sp.read_text(encoding="utf-8"))\n',
                '    a = sm["aucs"]\n',
                "    print(\n",
                '        f"  {sm[\'preset\']:22s} | AUC={a[\'all\']:.4f} abs1={a[\'has_abs_1\']:.4f} abs0={a[\'has_abs_0\']:.4f} "\n',
                '        f"lics={a[\'lics\']:.4f} cav={a[\'cav\']:.4f} | T55={sm[\'fixed_t55\']:.5f} "\n',
                '        f"| te_pb={sm[\'te_pb_abs1\']}/{sm[\'te_pb_abs0\']} (ts={sm[\'n_test_seeds\']})"\n',
                "    )\n",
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
    ap = argparse.ArgumentParser()
    ap.add_argument("--owner", default="khnhtrnvi")
    args = ap.parse_args()
    owner = args.owner.strip()

    if D.exists():
        shutil.rmtree(D)
    (D / "scripts").mkdir(parents=True)
    (D / "tools").mkdir()
    (D / "data" / "interim").mkdir(parents=True)

    for rel_src in (
        Path("scripts/kaggle_exp021a_llm_judge.py"),
        Path("scripts/kaggle_exp021b_venue_toc.py"),
        Path("tools/score.py"),
    ):
        src_p = R / rel_src
        txt = src_p.read_text(encoding="utf-8-sig").replace("\r\n", "\n")
        if rel_src.parts[0] == "scripts":
            src_p.write_text(txt, encoding="utf-8", newline="\n")
        (D / rel_src).write_text(txt, encoding="utf-8", newline="\n")

    (D / "scripts" / "__init__.py").write_text("", encoding="utf-8", newline="\n")

    for f in ("exp021_texts.csv", "exp021_knn_sim.npz", "folds_15.csv"):
        src_f = R / "data" / "interim" / f
        assert src_f.is_file(), f"Missing {src_f}"
        shutil.copy2(src_f, D / "data" / "interim" / f)

    ds_slug = f"{owner}/co3029-exp021-top1-data"
    (D / "dataset-metadata.json").write_text(
        json.dumps({"title": "co3029-exp021-top1-data", "id": ds_slug, "licenses": [{"name": "CC0-1.0"}]}, indent=2),
        encoding="utf-8",
        newline="\n",
    )

    specs = [
        (KA, f"{owner}/co3029-exp021a-llm-judge-t4x2", "co3029-exp021a-llm-judge-t4x2", _make_nb_021a(), R / "notebooks" / "kaggle_exp021a_llm_judge.ipynb"),
        (KB, f"{owner}/co3029-exp021b-venue-toc-t4x2", "co3029-exp021b-venue-toc-t4x2", _make_nb_021b(), R / "notebooks" / "kaggle_exp021b_venue_toc.ipynb"),
    ]
    for nb_dir, nb_slug, nb_title, nb_dict, nb_copy in specs:
        if nb_dir.exists():
            shutil.rmtree(nb_dir)
        nb_dir.mkdir(parents=True)
        nb_path = nb_dir / f"{nb_title}.ipynb"
        nb_path.write_text(json.dumps(nb_dict, indent=1, ensure_ascii=False), encoding="utf-8", newline="\n")
        (nb_dir / "kernel-metadata.json").write_text(
            json.dumps({
                "id": nb_slug,
                "title": nb_title,
                "code_file": f"{nb_title}.ipynb",
                "language": "python",
                "kernel_type": "notebook",
                "is_private": True,
                "enable_gpu": True,
                "enable_tpu": False,
                "enable_internet": True,
                "keywords": ["gpu"],
                "dataset_sources": [ds_slug],
                "kernel_sources": [],
                "competition_sources": [],
                "model_sources": [],
                "machine_shape": "NvidiaTeslaT4",
            }, indent=2),
            encoding="utf-8",
            newline="\n",
        )
        nb_copy.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(nb_path, nb_copy)

    print(f"Staged shared dataset ({ds_slug}): {D}")
    print(f"Staged EXP-021a kernel ({specs[0][1]}): {KA}")
    print(f"Staged EXP-021b kernel ({specs[1][1]}): {KB}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
