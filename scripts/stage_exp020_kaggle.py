"""Stage EXP-020 private Kaggle dataset + notebook (`Final Boss Run`: Stage 0 4B-8B embeddings
+ Stage 1 Pure-Semantic Full-Abs + Stage 2 has_abs=1 Specialists & Qwen3-0.6B LoRA).

    .venv-gpu\\Scripts\\python.exe -m scripts.stage_exp020_kaggle [--owner khnhtrnvi]
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

R = Path(__file__).resolve().parents[1]
S = R / "outputs" / "kaggle_staging"
D = S / "exp020_data"
K = S / "exp020_nb"


def _make_notebook() -> dict:
    cells = [
        {
            "cell_type": "markdown",
            "id": "md-exp020-header",
            "metadata": {},
            "source": [
                "# EXP-020: Final Boss Run (`GPU T4 x2`, Est. ~9.7h, Cutoff 10.5h)\n\n",
                "- **Untruncated clean texts (`exp020_texts.csv`, 0% S2-TLDR):** restores full OpenAlex abstracts (up to 506 words) across `sem_full_text` (0% `Prev/Next` shortcut) and `joint_full_text`.\n",
                "- **Stage 0 (~55m):** 7 giant `4B-8B` LLM embedding matrices (`Qwen3-Embedding-8B`, `e5-mistral-7b-instruct`, `bge-en-icl`, `Qwen3-Embedding-4B`) at `max_len=768`, pure FP16.\n",
                "- **Stage 1 (~5.1h):** Pure-Semantic Full-Abstract Specialists (`sem20_specter2`, `sem20_e5_large`, `sem20_arctic_l_v2`, `sem20_bge_m3`), gain-weighted RankNet (`rank_w=0.30`), `0% PL`, IW (`iclp=0.35, kr>=2024=0.50`), Snapshot `0.35*ep3+0.65*ep4`.\n",
                "- **Stage 2 (~3.6h, budget-gated):** Dedicated `has_abs=1`-only Specialists (`abs1_spec_specter2`, `abs1_spec_e5_large`, `abs1_spec_arctic_l_v2`) + `Qwen3-Embedding-0.6B` Pure-PyTorch LoRA (`j20_qwen3_06b_lora`).\n",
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
                'WORK_DIR = Path("/kaggle/working/exp020_code")\n',
                'DATA_DIR = WORK_DIR / "data" / "interim"\n',
                'OUT_DIR = Path("/kaggle/working/exp020_outputs")\n',
                'for d in (DATA_DIR, OUT_DIR, OUT_DIR / "folds", OUT_DIR / "locks"):\n',
                "    d.mkdir(parents=True, exist_ok=True)\n",
                "\n",
                "candidates = [\n",
                "    p.parent.parent\n",
                '    for p in INPUT_ROOT.rglob("kaggle_exp020_final_boss.py")\n',
                '    if p.parent.name == "scripts"\n',
                "]\n",
                "if not candidates:\n",
                '    raise FileNotFoundError("Missing scripts/kaggle_exp020_final_boss.py under /kaggle/input!")\n',
                "code_root = sorted(candidates, key=lambda p: len(p.parts))[0]\n",
                'print("Found code_root:", code_root, flush=True)\n',
                "\n",
                'for sub in ("scripts", "tools"):\n',
                "    shutil.copytree(code_root / sub, WORK_DIR / sub, dirs_exist_ok=True)\n",
                'for fname in ("exp020_texts.csv", "folds_15.csv"):\n',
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
                '    sys.executable, "scripts/kaggle_exp020_final_boss.py",\n',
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
            "id": "cell-3-stage0-emb",
            "metadata": {},
            "outputs": [],
            "source": [
                "from scripts.kaggle_exp020_final_boss import EMB_GROUPS\n",
                "\n",
                'print("=== STAGE 0: 4B-8B LLM RETRIEVAL EMBEDDINGS (max_len=768, FP16) ===", flush=True)\n',
                'EMB_ORDER = ("qwen3_8b", "e5_mistral_7b", "bge_en_icl_7b", "qwen3_4b")\n',
                "for emb_group in EMB_ORDER:\n",
                "    rem_sec = DEADLINE_EPOCH - time.time()\n",
                "    if rem_sec < 900:\n",
                '        print(f"[DEADLINE] Skipping emb_group={emb_group} ({rem_sec/60:.1f}m left).", flush=True)\n',
                "        break\n",
                "    gcfg = EMB_GROUPS[emb_group]\n",
                '    print(f"\\n--- Stage 0 [{emb_group}] ({gcfg[\'model_name\']}) ---", flush=True)\n',
                "    try:\n",
                "        rc = subprocess.run([\n",
                '            sys.executable, "scripts/kaggle_exp020_final_boss.py",\n',
                '            "--mode", "extract_emb",\n',
                '            "--emb-group", emb_group,\n',
                '            "--data-dir", str(DATA_DIR),\n',
                '            "--out-dir", str(OUT_DIR),\n',
                "        ], check=False).returncode\n",
                '        print(f"[STAGE 0 EXIT] {emb_group}: rc={rc}", flush=True)\n',
                "    except Exception as exc:\n",
                '        print(f"[STAGE 0 WARN] {emb_group} raised {exc}; continuing.", flush=True)\n',
                "    clear_hf_cache()\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "id": "cell-4-stage1-2-train",
            "metadata": {},
            "outputs": [],
            "source": [
                "import threading\n",
                "from huggingface_hub import snapshot_download\n",
                "from scripts.kaggle_exp020_final_boss import PRESETS\n",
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
                '    ("sem20_specter2",        1800),\n',
                '    ("sem20_e5_large",        5400),\n',
                '    ("sem20_arctic_l_v2",     6600),\n',
                '    ("abs1_spec_specter2",    1500),\n',
                '    ("j20_qwen3_06b_lora",    4500),\n',
                '    ("abs1_spec_e5_large",    4200),\n',
                '    ("sem20_bge_m3",          6600),\n',
                '    ("abs1_spec_arctic_l_v2", 5100),\n',
                "]\n",
                "\n",
                'print("\\n=== STAGE 1 & 2: FULL-ABS SEMANTIC + ABS1 SPECIALISTS + QWEN3-0.6B LORA ===", flush=True)\n',
                "for preset, min_rem_sec in PRESET_SCHEDULE:\n",
                "    cfg = PRESETS[preset]\n",
                '    if (OUT_DIR / f"{preset}_skip.txt").exists():\n',
                '        print(f"[SKIP] {preset}: {preset}_skip.txt present from self_test.", flush=True)\n',
                "        continue\n",
                "    now_ts = time.time()\n",
                "    rem_sec = DEADLINE_EPOCH - now_ts\n",
                "    elapsed_h = (now_ts - START_TIME) / 3600.0\n",
                "    print(\n",
                '        f"\\n[BUDGET] elapsed={elapsed_h:.2f}h | rem_to_10.5h={rem_sec / 3600.0:.2f}h | "\n',
                '        f"need_min={min_rem_sec / 3600.0:.2f}h | preset={preset}",\n',
                "        flush=True,\n",
                "    )\n",
                "    if rem_sec < min_rem_sec:\n",
                '        print(f"[DEADLINE] Skipping {preset} (remaining {rem_sec/60:.1f}m < {min_rem_sec/60:.1f}m).", flush=True)\n',
                "        continue\n",
                "\n",
                '    print(f"--- {preset} ({cfg[\'model_name\']}) ---", flush=True)\n',
                '    snapshot_download(cfg["model_name"])\n',
                "    cmd = [\n",
                '        sys.executable, "scripts/kaggle_exp020_final_boss.py",\n',
                '        "--mode", "worker", "--preset", preset,\n',
                '        "--data-dir", str(DATA_DIR), "--out-dir", str(OUT_DIR),\n',
                '        "--iclp-w", "0.35", "--kr24-w", "0.50",\n',
                '        "--seeds", "0", "1", "2", "--test-seeds", "0", "1", "2",\n',
                '        "--deadline-epoch", str(int(DEADLINE_EPOCH)),\n',
                "    ]\n",
                '    rcs = run_dual_workers([(g, f"GPU{g}|{preset}", list(cmd)) for g in range(max(1, min(2, n_gpus)))])\n',
                '    print(f"{preset} workers exited: {rcs}", flush=True)\n',
                "    subprocess.run([\n",
                '        sys.executable, "scripts/kaggle_exp020_final_boss.py",\n',
                '        "--mode", "assemble", "--preset", preset,\n',
                '        "--data-dir", str(DATA_DIR), "--out-dir", str(OUT_DIR),\n',
                "    ], check=False)\n",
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
                "import numpy as np\n",
                "\n",
                "el_min = (time.time() - START_TIME) / 60.0\n",
                'print(f"\\n=== EXP-020 FINAL SUMMARY (elapsed {el_min:.1f} min / {el_min/60.0:.2f} h) ===")\n',
                'print("\\nStage 0 Embeddings:")\n',
                'for ep in sorted(OUT_DIR.glob("emb20_*.npz")):\n',
                "    d = np.load(ep)\n",
                '    print(f"  {ep.name:34s} shape={d[\'emb\'].shape} size={ep.stat().st_size / (1024**2):6.2f} MB")\n',
                'print("\\nStage 1 & 2 Fine-Tuned Models:")\n',
                'for sp in sorted(OUT_DIR.glob("*_summary.json")):\n',
                '    sm = json.loads(sp.read_text(encoding="utf-8"))\n',
                '    a = sm["aucs"]\n',
                "    print(\n",
                '        f"  {sm[\'preset\']:21s} | AUC={a[\'all\']:.4f} abs1={a[\'has_abs_1\']:.4f} abs0={a[\'has_abs_0\']:.4f} "\n',
                '        f"lics={a[\'lics\']:.4f} cav={a[\'cav\']:.4f} | T55={sm[\'fixed_t55\']:.5f} "\n',
                '        f"| te_pb(a1/a0)={sm[\'te_pb_abs1\']}/{sm[\'te_pb_abs0\']} (ts={sm[\'n_test_seeds\']})"\n',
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

    for rel_src in (Path("scripts/kaggle_exp020_final_boss.py"), Path("tools/score.py")):
        src_p = R / rel_src
        txt = src_p.read_text(encoding="utf-8-sig").replace("\r\n", "\n")
        if rel_src.parts[0] == "scripts":
            src_p.write_text(txt, encoding="utf-8", newline="\n")
        (D / rel_src).write_text(txt, encoding="utf-8", newline="\n")

    (D / "scripts" / "__init__.py").write_text("", encoding="utf-8", newline="\n")

    for f in ("exp020_texts.csv", "folds_15.csv"):
        src_f = R / "data" / "interim" / f
        assert src_f.is_file(), f"Missing {src_f}"
        shutil.copy2(src_f, D / "data" / "interim" / f)

    ds_slug = f"{owner}/co3029-exp020-final-boss-data"
    nb_slug = f"{owner}/co3029-exp020-final-boss-t4x2"

    (D / "dataset-metadata.json").write_text(
        json.dumps({
            "title": "co3029-exp020-final-boss-data",
            "id": ds_slug,
            "licenses": [{"name": "CC0-1.0"}],
        }, indent=2),
        encoding="utf-8",
        newline="\n",
    )

    if K.exists():
        shutil.rmtree(K)
    K.mkdir(parents=True)
    nb = _make_notebook()
    nb_path = K / "co3029-exp020-final-boss-t4x2.ipynb"
    nb_path.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8", newline="\n")
    (K / "kernel-metadata.json").write_text(
        json.dumps({
            "id": nb_slug,
            "title": "co3029-exp020-final-boss-t4x2",
            "code_file": "co3029-exp020-final-boss-t4x2.ipynb",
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
    shutil.copy2(nb_path, R / "notebooks" / "kaggle_exp020_final_boss.ipynb")
    print(f"Staged EXP-020 dataset ({ds_slug}): {D}")
    print(f"Staged EXP-020 kernel  ({nb_slug}): {K}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
