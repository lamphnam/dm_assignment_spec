"""Stage EXP-014 Kaggle dataset + notebook (derived from the proven EXP-011 notebook)."""
import json
import shutil
from pathlib import Path

R = Path(__file__).resolve().parents[1]
S = R / "outputs" / "kaggle_staging"
D = S / "exp014_data"
if D.exists():
    shutil.rmtree(D)
(D / "scripts").mkdir(parents=True)
(D / "tools").mkdir()
(D / "data" / "interim").mkdir(parents=True)

# trainer without BOM
src = (R / "scripts" / "kaggle_exp014_joint_s2.py").read_text(encoding="utf-8-sig")
(R / "scripts" / "kaggle_exp014_joint_s2.py").write_text(src, encoding="utf-8", newline="\n")
shutil.copy2(R / "scripts" / "kaggle_exp014_joint_s2.py", D / "scripts")
(D / "scripts" / "__init__.py").write_text("", encoding="utf-8")
shutil.copy2(R / "tools" / "score.py", D / "tools" / "score.py")
for f in ("exp014_texts.csv", "folds_15.csv"):
    shutil.copy2(R / "data" / "interim" / f, D / "data" / "interim" / f)
(D / "dataset-metadata.json").write_text(json.dumps({
    "title": "co3029-exp014-s2fill-data",
    "id": "namphmhong1/co3029-exp014-s2fill-data",
    "licenses": [{"name": "CC0-1.0"}],
}, indent=2), encoding="utf-8")

nb = json.loads((R / "notebooks" / "kaggle_exp011_joint_pl.ipynb").read_text(encoding="utf-8"))


def sub(s: str) -> str:
    return (s.replace("kaggle_train_joint_pl", "kaggle_exp014_joint_s2")
             .replace("exp008_texts.csv", "exp014_texts.csv")
             .replace("exp011_code", "exp014_code").replace("exp011_outputs", "exp014_outputs")
             .replace("EXP-011 FINAL", "EXP-014 FINAL")
             .replace("DEADLINE_EPOCH = START_TIME + 10.5 * 3600.0", "DEADLINE_EPOCH = START_TIME + 9.0 * 3600.0")
             .replace('STAGE1_PRESETS = ["joint_specter2", "joint_scincl", "joint_bge_large", "joint_e5_large", "joint_modernbert_large"]',
                      'STAGE1_PRESETS = ["joint_specter2", "joint_bge_large", "joint_e5_large"]')
             .replace('STAGE2_PRESETS = ["joint_pl_specter2", "joint_pl_bge_large", "joint_pl_modernbert_large"]',
                      'STAGE2_PRESETS = ["joint_pl_specter2", "joint_pl_bge_large"]')
             .replace("5 Diverse joint_text Encoders", "3 joint_text Encoders (S2 fill-in)"))


for c in nb["cells"]:
    s = sub("".join(c["source"]))
    if c["cell_type"] == "markdown" and s.startswith("# EXP-011"):
        s = ("# EXP-014: EXP-011 recipe + Semantic Scholar fill-in (`GPU T4 x2`)\n\n"
             "- Identical trainer/hyper-parameters/seeds/folds as EXP-011; ONLY the text changes: for papers without an OpenAlex abstract "
             "`TLDR:`/`Abstract:` (Semantic Scholar) are appended at the END of `joint_text` (text coverage Train 71.6% -> 92.3%, Test 70.0% -> 94.0%).\n"
             "- Stage 1: `joint_specter2`, `joint_bge_large`, `joint_e5_large` (15 folds + 3 test seeds).\n"
             "- Pseudo-labels (fold-isolated, `AUC >= 0.795`) -> Stage 2: `joint_pl_specter2`, `joint_pl_bge_large` (`pl_weight=0.45`).\n"
             "- Soft deadline 9.0 h (`DEADLINE_EPOCH`); all outputs in `/kaggle/working/exp014_outputs`.")
    c["source"] = s.splitlines(keepends=True)
    if c["cell_type"] == "code":
        c["outputs"] = []
        c["execution_count"] = None

K = S / "exp014_nb"
if K.exists():
    shutil.rmtree(K)
K.mkdir(parents=True)
(K / "co3029-exp014-s2fill-t4x2.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
(K / "kernel-metadata.json").write_text(json.dumps({
    "id": "namphmhong1/co3029-exp014-s2fill-t4x2",
    "title": "co3029-exp014-s2fill-t4x2",
    "code_file": "co3029-exp014-s2fill-t4x2.ipynb",
    "language": "python", "kernel_type": "notebook",
    "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": True,
    "keywords": ["gpu"],
    "dataset_sources": ["namphmhong1/co3029-exp014-s2fill-data"],
    "kernel_sources": [], "competition_sources": [], "model_sources": [],
    "machine_shape": "NvidiaTeslaT4",
}, indent=2), encoding="utf-8")
shutil.copy2(K / "co3029-exp014-s2fill-t4x2.ipynb", R / "notebooks" / "kaggle_exp014_s2fill.ipynb")
print("staged:", D, K)
