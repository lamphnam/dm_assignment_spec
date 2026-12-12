"""Comprehensive 15-Fold Zero-Leakage Local Audit for EXP-020 (`Final Boss Run`):
Benchmarks ALL 12 new EXP-020 models (5x 4B-8B LLM embedding models + 7x fine-tuned
models including Qwen3-0.6B LoRA, Pure-Semantic Full-Abstract, and abs1-only Specialists)
strictly against `exp019_v1 (0.68095)`, `exp018_v3 (0.68086)`, and `exp017_v1 (0.68027)`.

    .venv-gpu\\Scripts\\python.exe -m research.exp020_audit_local

Anti-regression rules enforced: 0% S2-TLDR, 0% C&S, 0% 1-level OOF stacking, 0% negative weights, 0% leakage.
"""
from __future__ import annotations

import json
import time
import warnings

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from research.ens_compare import exp004
from research.exp005_ensemble import _prob
from research.exp008_llm_emb_cv import subsample_298_win_rate
from research.exp016_audit_local import CTX_IW_ALL, _eval_nokr24_t, _eval_qr_t, _eval_smootht_shift
from research.exp017_audit_local import EXP017_RICH
from research.exp018_step0_calib_audit import nested_align_by_abs
from research.exp019_audit_local import nested_offset_by_abs
from research.finetune_cv import OUT, logit
from scripts.blend_exp006_local import discover_ctx_models
from scripts.blend_exp007_local import (
    discover_kaggle_abs_models,
    load_local_exp007_models,
    strict_nested_q10_residual,
    to_priority_notie,
)
from scripts.build_exp011_submission import _align_test_dict
from scripts.build_exp016_submission import _eval_testw_nokr24_t
from src.data import ROOT, load_all
from src.models import CompactQ10Residual

warnings.filterwarnings("ignore", category=UserWarning)

EMB20_PKL = (
    "exp020_llm8b_sem_lr",
    "exp020_llm8b_joint_lr",
    "exp020_llm8b_mlp",
    "exp020_embed_q10_8b_iw",
    "exp020_llm8b_abs1_spec",
)
FT20_CSV = (
    "sem20_specter2",
    "sem20_e5_large",
    "sem20_arctic_l_v2",
    "sem20_bge_m3",
    "abs1_spec_specter2",
    "abs1_spec_e5_large",
    "j20_qwen3_06b_lora",
)
LLM8B_3 = ("exp020_llm8b_sem_lr", "exp020_llm8b_joint_lr", "exp020_llm8b_mlp")
SEM20_4 = ("sem20_specter2", "sem20_e5_large", "sem20_arctic_l_v2", "sem20_bge_m3")
SEM20_TOP2 = ("sem20_arctic_l_v2", "sem20_specter2")
ABS1_ALL3 = ("exp020_llm8b_abs1_spec", "abs1_spec_e5_large", "abs1_spec_specter2")


def main() -> int:
    t0 = time.time()
    tr, te = load_all(check=True)
    te_ids = te["id"].to_numpy(np.int64)
    all_meta = pd.concat(
        [tr[["id", "venue", "year", "title", "authors", "doi"]], te[["id", "venue", "year", "title", "authors", "doi"]]],
        ignore_index=True,
    )
    tr_yr_map = dict(zip(tr["id"].to_numpy(int), tr["year"].to_numpy(int)))
    tr_ven_map = dict(zip(tr["id"].to_numpy(int), tr["venue"].astype(str).to_numpy()))

    _, E4 = exp004()
    idx = E4.index
    idf = idx.to_frame(index=False)
    sa = idf["seed"].to_numpy(int)
    fa = idf["fold"].to_numpy(int)
    ia = idf["id"].to_numpy(int)
    ya = E4["label"].to_numpy(int)
    yb = (ya > 1).astype(int)
    va = E4["venue"].astype(str).to_numpy()
    nokr24 = np.array([not (tr_ven_map[int(i)] == "kr" and tr_yr_map[int(i)] >= 2024) for i in ia], dtype=bool)

    df20t = pd.read_csv(ROOT / "data" / "interim" / "exp020_texts.csv")
    ha_map = dict(zip(df20t["id"].astype(int), df20t["has_abs"].astype(int)))
    ha_mask = np.array([ha_map[int(i)] == 1 for i in ia], dtype=bool)
    te_ha_mask = np.array([ha_map[int(i)] == 1 for i in te_ids], dtype=bool)

    def lz(v):
        return logit(np.clip(np.asarray(v, dtype=np.float64), 1e-6, 1.0 - 1e-6))

    def ld_pkl(s):
        return (
            pd.read_pickle(OUT / f"{s}_oof.pkl").loc[idx],
            _align_test_dict(dict(np.load(OUT / f"test_pred_{s}.npz")), te_ids, s),
        )

    def ld_csv(s):
        return (
            pd.read_csv(OUT / f"{s}_oof.csv").set_index(["seed", "fold", "id"]).loc[idx],
            _align_test_dict(dict(np.load(OUT / f"test_pred_{s}.npz")), te_ids, s),
        )

    def avg_comp(packs_dict: dict[str, tuple], weights: dict[str, float] | None = None):
        keys = list(packs_dict.keys())
        ws = (
            {k: 1.0 / len(keys) for k in keys}
            if weights is None
            else {k: weights[k] / sum(weights[x] for x in keys) for k in keys}
        )
        z = sum(ws[k] * packs_dict[k][0] for k in keys)
        g = sum(ws[k] * packs_dict[k][1] for k in keys)
        zt = sum(ws[k] * packs_dict[k][2] for k in keys)
        gt = sum(ws[k] * packs_dict[k][3] for k in keys)
        return z, g, zt, gt

    # Baselines up to exp019_v1 (0.68095)
    e4_te = _align_test_dict(dict(np.load(ROOT / "outputs" / "exp004_ft_ens_v1" / "test_predictions.npz")), te_ids, "E4")
    ctx_old = {
        k: (d, _align_test_dict(t, te_ids, k))
        for k, (d, t) in discover_ctx_models(idx, E4, require_test=True, min_oof_auc=0.78).items()
    }
    sp_df, sp_te = discover_kaggle_abs_models(idx, require_test=True, min_auc=0.75)["exp007_abs_specter2"]
    sp_te = _align_test_dict(sp_te, te_ids, "sp2")
    kn_df, kn_te = load_local_exp007_models(idx, require_test=True)["exp007_oa_ref_knn"]
    kn_te = _align_test_dict(kn_te, te_ids, "knn")

    eq13_df, eq13_te = ld_pkl("exp013_embed_q10_s2_v2_iw")
    sl_df, sl_te = ld_pkl("exp012a_s2_text_lin")
    zq, gq = strict_nested_q10_residual(tr, all_meta, idf, ya)
    gqt, zqt = CompactQ10Residual(all_meta).fit(tr).predict(te)

    j11_sp, j11_spt = ld_csv("joint_pl_specter2")
    j11_bg, j11_bgt = ld_csv("joint_pl_bge_large")
    j11_e5, j11_e5t = ld_csv("joint_e5_large")

    ciw = {k: ld_csv(k) for k in CTX_IW_ALL}
    jm3_df, jm3_te = ld_csv("joint_iw_bge_m3")
    e17 = {k: ld_csv(k) for k in EXP017_RICH}
    j18_e5_df, j18_e5_te = ld_csv("j18_e5_large")
    j18_gte_df, j18_gte_te = ld_csv("j18_gte_large")
    j18_sp2_df, j18_sp2_te = ld_csv("j18_specter2")
    k19_sp2_df, k19_sp2_te = ld_csv("knn19_specter2")

    z_e4, g_e4, zt_e4, gt_e4 = lz(E4["pb"]), E4["eg"].to_numpy(float), lz(e4_te["pb"]), np.asarray(e4_te["eg"], float)
    z_ctx3 = np.mean([lz(d["pb"]) for d, _ in ctx_old.values()], 0)
    g_ctx3 = np.mean([d["eg"].to_numpy(float) for d, _ in ctx_old.values()], 0)
    zt_ctx3 = np.mean([lz(t["pb"]) for _, t in ctx_old.values()], 0)
    gt_ctx3 = np.mean([np.asarray(t["eg"], float) for _, t in ctx_old.values()], 0)
    z_j11 = 0.4 * lz(j11_sp["pb"]) + 0.4 * lz(j11_bg["pb"]) + 0.2 * lz(j11_e5["pb"])
    g_j11 = 0.4 * j11_sp["eg"].to_numpy(float) + 0.4 * j11_bg["eg"].to_numpy(float) + 0.2 * j11_e5["eg"].to_numpy(float)
    zt_j11 = 0.4 * lz(j11_spt["pb"]) + 0.4 * lz(j11_bgt["pb"]) + 0.2 * lz(j11_e5t["pb"])
    gt_j11 = 0.4 * np.asarray(j11_spt["eg"], float) + 0.4 * np.asarray(j11_bgt["eg"], float) + 0.2 * np.asarray(j11_e5t["eg"], float)

    def build_z13_g13(z_eq, g_eq, zt_eq, gt_eq):
        z_o = 0.97 * (0.25 * z_e4 + 0.32 * z_ctx3 + 0.05 * lz(sp_df["pb"]) + 0.18 * z_j11 + 0.15 * z_eq + 0.05 * lz(kn_df["pb"]) + 0.20 * zq) + 0.03 * lz(sl_df["pb"])
        g_o = 0.97 * (0.25 * g_e4 + 0.32 * g_ctx3 + 0.05 * sp_df["eg"].to_numpy(float) + 0.18 * g_j11 + 0.15 * g_eq + 0.05 * kn_df["eg"].to_numpy(float) + 0.23 * gq) + 0.03 * sl_df["eg"].to_numpy(float)
        zt_o = 0.97 * (0.25 * zt_e4 + 0.32 * zt_ctx3 + 0.05 * lz(sp_te["pb"]) + 0.18 * zt_j11 + 0.15 * zt_eq + 0.05 * lz(kn_te["pb"]) + 0.20 * zqt) + 0.03 * lz(sl_te["pb"])
        gt_o = 0.97 * (0.25 * gt_e4 + 0.32 * gt_ctx3 + 0.05 * np.asarray(sp_te["eg"], float) + 0.18 * gt_j11 + 0.15 * gt_eq + 0.05 * np.asarray(kn_te["eg"], float) + 0.23 * gqt) + 0.03 * np.asarray(sl_te["eg"], float)
        return z_o, g_o, zt_o, gt_o

    z13, g13, zt13, gt13 = build_z13_g13(
        lz(eq13_df["pb"]), eq13_df["eg"].to_numpy(float), lz(eq13_te["pb"]), np.asarray(eq13_te["eg"], float)
    )

    ws_c = {"ctx_iw_e5_large": 0.25, "ctx_iw_bge_m3": 0.25, "ctx_iw_specter2": 0.25, "ctx_iw_scibert": 0.125, "ctx_iw_bge_large": 0.125}
    g_ciw = sum(ws_c[k] * ciw[k][0]["eg"].to_numpy(float) for k in CTX_IW_ALL)
    gt_ciw = sum(ws_c[k] * np.asarray(ciw[k][1]["eg"], float) for k in CTX_IW_ALL)
    g_exp16 = 0.70 * g_ciw + 0.30 * jm3_df["eg"].to_numpy(float)
    gt_exp16 = 0.70 * gt_ciw + 0.30 * np.asarray(jm3_te["eg"], float)
    z_m3_dual = 0.65 * lz(ciw["ctx_iw_bge_m3"][0]["pb"]) + 0.35 * lz(jm3_df["pb"])
    zt_m3_dual = 0.65 * lz(ciw["ctx_iw_bge_m3"][1]["pb"]) + 0.35 * lz(jm3_te["pb"])
    g_e17_r5 = np.mean([e17[k][0]["eg"].to_numpy(float) for k in EXP017_RICH], 0)
    gt_e17_r5 = np.mean([np.asarray(e17[k][1]["eg"], float) for k in EXP017_RICH], 0)

    z17 = 0.85 * z13 + 0.15 * z_m3_dual
    zt17 = 0.85 * zt13 + 0.15 * zt_m3_dual
    g16 = 0.65 * g13 + 0.35 * g_exp16
    gt16 = 0.65 * gt13 + 0.35 * gt_exp16
    g17 = 0.65 * g16 + 0.35 * g_e17_r5
    gt17 = 0.65 * gt16 + 0.35 * gt_e17_r5

    off_e5 = float((lz(j18_e5_df["pb"]) - z17).mean())
    off_sp2 = float((lz(j18_sp2_df["pb"]) - z17).mean())
    zv3 = np.where(ha_mask, 0.85 * z17 + 0.10 * (lz(j18_e5_df["pb"]) - off_e5) + 0.05 * (lz(j18_sp2_df["pb"]) - off_sp2), z17)
    ztv3 = np.where(te_ha_mask, 0.85 * zt17 + 0.10 * (lz(j18_e5_te["pb"]) - off_e5) + 0.05 * (lz(j18_sp2_te["pb"]) - off_sp2), zt17)
    gv3 = 0.90 * g17 + 0.10 * j18_gte_df["eg"].to_numpy(float)
    gtv3 = 0.90 * gt17 + 0.10 * np.asarray(j18_gte_te["eg"], float)

    # Exact exp019_v1 (Public 0.68095)
    z19 = zv3
    zt19 = ztv3
    g19 = 0.90 * g17 + 0.10 * k19_sp2_df["eg"].to_numpy(float)
    gt19 = 0.90 * gt17 + 0.10 * np.asarray(k19_sp2_te["eg"], float)

    # Mandatory Sanity Gate: exp017_v1, exp018_v3, exp019_v1
    old17 = pd.read_csv(ROOT / "submissions" / "exp017_v1.csv")
    oldv3 = pd.read_csv(ROOT / "submissions" / "exp018_v3.csv")
    old19 = pd.read_csv(ROOT / "submissions" / "exp019_v1.csv")
    assert np.array_equal(old17["id"].to_numpy(int), te_ids)
    assert np.array_equal(oldv3["id"].to_numpy(int), te_ids)
    assert np.array_equal(old19["id"].to_numpy(int), te_ids)

    diff17 = float(np.abs(to_priority_notie(gt17, _prob(zt17) >= 0.54, check_notie=True) - old17["priority"].to_numpy()).max())
    diffv3 = float(np.abs(to_priority_notie(gtv3, _prob(ztv3) >= 0.54, check_notie=True) - oldv3["priority"].to_numpy()).max())
    diff19 = float(np.abs(to_priority_notie(gt19, _prob(zt19) >= 0.54, check_notie=True) - old19["priority"].to_numpy()).max())
    print(f"[SANITY] exp017_v1={diff17:.2e} | exp018_v3={diffv3:.2e} | exp019_v1={diff19:.2e}", flush=True)
    assert diff17 < 1e-5 and diffv3 < 1e-5 and diff19 < 1e-5, f"Sanity mismatch: {diff17}, {diffv3}, {diff19}"

    pb19, pbt19 = _prob(z19), _prob(zt19)
    prio19 = old19["priority"].to_numpy(float)
    sel19 = prio19 > 0
    _, _, _, arr19 = _eval_qr_t(pb19, g19, sa, fa, ia, ya, 0.54)
    arr19_s = arr19.reshape(3, 5).mean(axis=1)
    df19_sh = E4.copy()
    df19_sh["pb"] = np.clip(pb19 + 0.01, 1e-6, 1.0 - 1e-6)
    df19_sh["eg"] = g19

    # Load ALL 12 new EXP-020 models
    raw20 = {}
    for s in EMB20_PKL:
        df_o, td_o = ld_pkl(s)
        raw20[s] = (lz(df_o["pb"]), df_o["eg"].to_numpy(float), lz(td_o["pb"]), np.asarray(td_o["eg"], float))
    for s in FT20_CSV:
        df_o, td_o = ld_csv(s)
        raw20[s] = (lz(df_o["pb"]), df_o["eg"].to_numpy(float), lz(td_o["pb"]), np.asarray(td_o["eg"], float))

    sub20 = {
        "llm8b_3": avg_comp({k: raw20[k] for k in LLM8B_3}),
        "sem20_4": avg_comp({k: raw20[k] for k in SEM20_4}),
        "sem20_top2": avg_comp({k: raw20[k] for k in SEM20_TOP2}),
        "abs1_all3": avg_comp({k: raw20[k] for k in ABS1_ALL3}),
    }
    sub20["exp20_ortho"] = avg_comp(
        {"l8": sub20["llm8b_3"], "qw": raw20["j20_qwen3_06b_lora"], "s4": sub20["sem20_4"]},
        {"l8": 0.35, "qw": 0.30, "s4": 0.35},
    )
    all20 = {**raw20, **sub20}

    # Strictly zero-leakage nested alignments vs z17
    off20 = {}
    std20 = {}
    for nm, (zk, _, ztk, _) in all20.items():
        off20[nm] = nested_offset_by_abs(zk, ztk, z17, sa, fa, ha_mask, te_ha_mask)
        std20[nm] = nested_align_by_abs(zk, ztk, z17, sa, fa, ha_mask, te_ha_mask)

    # Zero-leakage offset for eq20 when swapping eq13 slot
    eq13_pack = (lz(eq13_df["pb"]), eq13_df["eg"].to_numpy(float), lz(eq13_te["pb"]), np.asarray(eq13_te["eg"], float))
    eq20_pack = raw20["exp020_embed_q10_8b_iw"]

    def build_base_with_eq_swap(rep: float):
        if abs(rep) < 1e-9:
            return zv3, g19, ztv3, gt19
        z_eq = (1.0 - rep) * eq13_pack[0] + rep * eq20_pack[0]
        g_eq = (1.0 - rep) * eq13_pack[1] + rep * eq20_pack[1]
        zt_eq = (1.0 - rep) * eq13_pack[2] + rep * eq20_pack[2]
        gt_eq = (1.0 - rep) * eq13_pack[3] + rep * eq20_pack[3]
        z13_u, g13_u, zt13_u, gt13_u = build_z13_g13(z_eq, g_eq, zt_eq, gt_eq)
        z17_u = 0.85 * z13_u + 0.15 * z_m3_dual
        zt17_u = 0.85 * zt13_u + 0.15 * zt_m3_dual
        g16_u = 0.65 * g13_u + 0.35 * g_exp16
        gt16_u = 0.65 * gt13_u + 0.35 * gt_exp16
        g17_u = 0.65 * g16_u + 0.35 * g_e17_r5
        gt17_u = 0.65 * gt16_u + 0.35 * gt_e17_r5

        # Strictly nested offsets for j18_e5 and j18_sp2 against updated z17_u
        e5_o, e5t_o = nested_offset_by_abs(lz(j18_e5_df["pb"]), lz(j18_e5_te["pb"]), z17_u, sa, fa, ha_mask, te_ha_mask)
        sp2_o, sp2t_o = nested_offset_by_abs(lz(j18_sp2_df["pb"]), lz(j18_sp2_te["pb"]), z17_u, sa, fa, ha_mask, te_ha_mask)
        zu = np.where(ha_mask, 0.85 * z17_u + 0.10 * e5_o + 0.05 * sp2_o, z17_u)
        ztu = np.where(te_ha_mask, 0.85 * zt17_u + 0.10 * e5t_o + 0.05 * sp2t_o, zt17_u)
        gu = 0.90 * g17_u + 0.10 * k19_sp2_df["eg"].to_numpy(float)
        gtu = 0.90 * gt17_u + 0.10 * np.asarray(k19_sp2_te["eg"], float)
        return zu, gu, ztu, gtu

    # =====================================================================
    # PART 1: Standalone + Sub-ensembles + Correlation Matrices
    # =====================================================================
    print("\n=== PART 1: ALL 12 EXP-020 MODELS + SUB-ENSEMBLES vs BASE_19v1 (0.68095) ===")
    p1_packs = (
        [(k, all20[k]) for k in EMB20_PKL]
        + [(k, all20[k]) for k in FT20_CSV]
        + [(k, sub20[k]) for k in ("llm8b_3", "sem20_4", "sem20_top2", "abs1_all3", "exp20_ortho")]
        + [
            ("REF_eq13_s2_v2", eq13_pack),
            ("BASE_exp018_v3", (zv3, gv3, ztv3, gtv3)),
            ("BASE_exp019_v1", (z19, g19, zt19, gt19)),
        ]
    )
    p1_rows = {}
    for sname, (z, g, zt, gt) in p1_packs:
        pb, pbt = _prob(z), _prob(zt)
        h55, _, _, _ = _eval_qr_t(pb, g, sa, fa, ia, ya, 0.55)
        h54, _, _, _ = _eval_qr_t(pb, g, sa, fa, ia, ya, 0.54)
        twn = _eval_testw_nokr24_t(ia, ya, sa, fa, va, nokr24, pb, g, 0.54)
        auc = float(roc_auc_score(yb, pb))
        n24a = float(roc_auc_score(yb[nokr24], pb[nokr24]))
        a1 = float(roc_auc_score(yb[ha_mask], pb[ha_mask]))
        a0 = float(roc_auc_score(yb[~ha_mask], pb[~ha_mask]))
        lics = float(roc_auc_score(yb[va == "lics"], pb[va == "lics"]))
        cav = float(roc_auc_score(yb[va == "cav"], pb[va == "cav"]))
        oa1, oa0 = float(pb[ha_mask].mean()), float(pb[~ha_mask].mean())
        ta1, ta0 = float(pbt[te_ha_mask].mean()), float(pbt[~te_ha_mask].mean())
        print(
            f"  {sname:24s} | AUC={auc:.4f} N24A={n24a:.4f} (a1={a1:.4f} a0={a0:.4f} lics={lics:.4f} cav={cav:.4f}) "
            f"| T55={h55:.5f} T54={h54:.5f} TWN54={twn:.5f} | pb(a1/a0) oof={oa1:.3f}/{oa0:.3f} te={ta1:.3f}/{ta0:.3f}"
        )
        p1_rows[sname] = {
            "auc": round(auc, 5), "n24_auc": round(n24a, 5), "abs1_auc": round(a1, 5), "abs0_auc": round(a0, 5),
            "lics": round(lics, 5), "cav": round(cav, 5), "t55": round(h55, 5), "t54": round(h54, 5), "twn54": round(twn, 5),
            "oof_pb_a1": round(oa1, 4), "oof_pb_a0": round(oa0, 4), "te_pb_a1": round(ta1, 4), "te_pb_a0": round(ta0, 4),
        }

    print("\n=== CORRELATION MATRIX 1: NoKR24 OOF `pb` LOGITS ===")
    corr_pb = {
        "z19": z19,
        "eq13": eq13_pack[0],
        "eq20_8b": raw20["exp020_embed_q10_8b_iw"][0],
        "8b_sem": raw20["exp020_llm8b_sem_lr"][0],
        "8b_jnt": raw20["exp020_llm8b_joint_lr"][0],
        "8b_mlp": raw20["exp020_llm8b_mlp"][0],
        "8b_a1": raw20["exp020_llm8b_abs1_spec"][0],
        "qw06_lo": raw20["j20_qwen3_06b_lora"][0],
        "s20_arc": raw20["sem20_arctic_l_v2"][0],
        "s20_sp2": raw20["sem20_specter2"][0],
        "s20_e5": raw20["sem20_e5_large"][0],
        "s20_m3": raw20["sem20_bge_m3"][0],
    }
    print(pd.DataFrame({k: v[nokr24] for k, v in corr_pb.items()}).corr().round(3).to_string())

    print("\n=== CORRELATION MATRIX 2: NoKR24 OOF `eg` RANKING ===")
    corr_eg = {
        "g19": g19,
        "eq13": eq13_pack[1],
        "eq20_8b": raw20["exp020_embed_q10_8b_iw"][1],
        "8b_sem": raw20["exp020_llm8b_sem_lr"][1],
        "8b_jnt": raw20["exp020_llm8b_joint_lr"][1],
        "8b_mlp": raw20["exp020_llm8b_mlp"][1],
        "qw06_lo": raw20["j20_qwen3_06b_lora"][1],
        "s20_arc": raw20["sem20_arctic_l_v2"][1],
        "s20_sp2": raw20["sem20_specter2"][1],
        "s20_m3": raw20["sem20_bge_m3"][1],
    }
    print(pd.DataFrame({k: v[nokr24] for k, v in corr_eg.items()}).corr().round(3).to_string())

    # Candidate evaluation helper
    def eval_cand(cname: str, family: str, pack, thr: float = 0.540, n_draws: int = 0, verbose: bool = False):
        z, g, zt, gt = pack
        pb, pbt = _prob(z), _prob(zt)
        h, q, r, arr = _eval_qr_t(pb, g, sa, fa, ia, ya, thr)
        sm = _eval_smootht_shift(pb, g, sa, fa, ia, ya, shift=thr - 0.55)
        n24 = _eval_nokr24_t(pb, g, sa, fa, ia, ya, nokr24, thr)
        twn = _eval_testw_nokr24_t(ia, ya, sa, fa, va, nokr24, pb, g, thr)
        auc = float(roc_auc_score(yb, pb))
        n24a = float(roc_auc_score(yb[nokr24], pb[nokr24]))
        a1 = float(roc_auc_score(yb[ha_mask], pb[ha_mask]))
        a0 = float(roc_auc_score(yb[~ha_mask], pb[~ha_mask]))
        lics = float(roc_auc_score(yb[va == "lics"], pb[va == "lics"]))
        cav = float(roc_auc_score(yb[va == "cav"], pb[va == "cav"]))

        sw19 = int((arr.reshape(3, 5).mean(axis=1) > arr19_s).sum())
        fw19 = int((arr > arr19).sum())
        d19 = float((arr - arr19).mean())

        wr19 = None
        if n_draws > 0:
            if np.allclose(pb, pb19) and np.allclose(g, g19) and abs(thr - 0.54) < 1e-9:
                wr19 = 0.500
            else:
                dfc = E4.copy()
                dfc["pb"] = np.clip(pb + (0.55 - thr), 1e-6, 1.0 - 1e-6)
                dfc["eg"] = g
                wr19, _ = subsample_298_win_rate(dfc, df19_sh, policy="FixedT55", n_draws=n_draws)

        prio = to_priority_notie(gt, pbt >= thr, check_notie=True)
        sel = prio > 0
        added = sorted([int(x) for x in te_ids[sel & ~sel19]])
        dropped = sorted([int(x) for x in te_ids[~sel & sel19]])
        sel_a1 = int((sel & te_ha_mask).sum())
        sel_a0 = int((sel & ~te_ha_mask).sum())
        sp_prio_19 = float(spearmanr(prio19, prio).statistic)
        has1032 = bool(sel[te_ids == 1032][0])
        has1581 = bool(sel[te_ids == 1581][0])

        row = {
            "name": cname,
            "family": family,
            "thr": thr,
            "fixed_t": round(h, 5),
            "q": round(q, 5),
            "r": round(r, 5),
            "smooth_t": round(sm, 5),
            "nokr24": round(n24, 5),
            "testw_nokr24": round(twn, 5),
            "auc": round(auc, 5),
            "nokr24_auc": round(n24a, 5),
            "abs1_auc": round(a1, 5),
            "abs0_auc": round(a0, 5),
            "lics": round(lics, 5),
            "cav": round(cav, 5),
            "d19": round(d19, 5),
            "seed_wins_19": sw19,
            "fold_wins_19": fw19,
            "w298_19v1": None if wr19 is None else round(wr19, 4),
            "te_sel": int(sel.sum()),
            "te_sel_a1": sel_a1,
            "te_sel_a0": sel_a0,
            "added_19": added,
            "dropped_19": dropped,
            "has1032": has1032,
            "has1581": has1581,
            "sp_prio_19": round(sp_prio_19, 5),
        }
        if verbose:
            w_str = f" w19={wr19*100:4.1f}%" if wr19 is not None else ""
            print(
                f"  {cname:42s} | T={h:.5f} ({d19:+.5f},{sw19}/3s,{fw19:2d}/15f) Q={q:.5f} R={r:.5f} "
                f"Sm={sm:.5f} N24={n24:.5f} TWN={twn:.5f} | AUC={auc:.4f} a1={a1:.4f} a0={a0:.4f} lics={lics:.4f}{w_str} "
                f"| Te={int(sel.sum())} ({sel_a1}+{sel_a0}, +{len(added)}/-{len(dropped)}, 1032={int(has1032)}, 1581={int(has1581)})",
                flush=True,
            )
        return row

    # =====================================================================
    # PART 2: Individual +0.10 Marginal Lift on Top of BASE_19v1 + eq13 Swap
    # =====================================================================
    print("\n=== PART 2: INDIVIDUAL +0.10 MARGINAL LIFT ON TOP OF BASE_19v1 (0.68095) ===")
    p2_rows = []
    for mode in ("eg_only", "pb_a1_off", "pb_a1_std", "pb_a0_std"):
        print(f"  -- Mode: {mode} --")
        p2_rows.append(eval_cand(f"BASE_19v1__{mode}", "P2", (z19, g19, zt19, gt19), 0.54, verbose=True))
        for k in list(EMB20_PKL) + list(FT20_CSV):
            _, gk, _, gtk = all20[k]
            zko, ztko = off20[k]
            zks, ztks = std20[k]
            if mode == "eg_only":
                pack = (z19, 0.90 * g19 + 0.10 * gk, zt19, 0.90 * gt19 + 0.10 * gtk)
            elif mode == "pb_a1_off":
                pack = (np.where(ha_mask, 0.90 * z19 + 0.10 * zko, z19), g19, np.where(te_ha_mask, 0.90 * zt19 + 0.10 * ztko, zt19), gt19)
            elif mode == "pb_a1_std":
                pack = (np.where(ha_mask, 0.90 * z19 + 0.10 * zks, z19), g19, np.where(te_ha_mask, 0.90 * zt19 + 0.10 * ztks, zt19), gt19)
            else:
                pack = (np.where(ha_mask, z19, 0.90 * z19 + 0.10 * zks), g19, np.where(te_ha_mask, zt19, 0.90 * zt19 + 0.10 * ztks), gt19)
            p2_rows.append(eval_cand(f"{k}__{mode}", "P2", pack, 0.54, verbose=True))

    print("  -- Mode: eq13_slot_swap (50% & 100% of eq13 -> exp020_embed_q10_8b_iw) --")
    for rep in (0.0, 0.50, 1.00):
        p2_rows.append(eval_cand(f"eq13_swap_{int(rep*100):03d}", "P2", build_base_with_eq_swap(rep), 0.54, verbose=True))

    # =====================================================================
    # PART 3: Structured Low-DOF Zero-Leakage Ensemble Grid vs BASE_19v1
    # =====================================================================
    print("\n=== PART 3: STRUCTURED ENSEMBLE GRID vs BASE_19v1 (0.68095) ===")
    cand_packs = {}
    p3_rows = []

    def reg(cname: str, family: str, pack, thr: float = 0.540, verbose: bool = True):
        cand_packs[cname] = (pack, thr, family)
        r = eval_cand(cname, family, pack, thr=thr, verbose=verbose)
        p3_rows.append(r)
        return r

    reg("BASE_exp019_v1@540", "BASE", (z19, g19, zt19, gt19), 0.540)

    # Family A: eg-only on g19 (exact 363/596)
    print("  -- Family A: eg-only upgrade on g19 (exact 363/596) --")
    fam_a_packs = ("llm8b_3", "exp020_embed_q10_8b_iw", "j20_qwen3_06b_lora", "sem20_4", "sem20_specter2", "exp20_ortho")
    for pname in fam_a_packs:
        _, gk, _, gtk = all20[pname]
        for w in (0.05, 0.10, 0.15, 0.20, 0.25):
            reg(
                f"A_{pname}_eg{int(round(w*100)):02d}",
                "A",
                (z19, (1.0 - w) * g19 + w * gk, zt19, (1.0 - w) * gt19 + w * gtk),
                0.540,
            )

    # Family B: eq13 -> exp020_embed_q10_8b_iw swap inside z13/g13
    print("  -- Family B: eq13 -> exp020_embed_q10_8b_iw swap --")
    swap_cache = {}
    for rep in (0.50, 0.75, 1.00):
        spack = build_base_with_eq_swap(rep)
        swap_cache[rep] = spack
        reg(f"B_eqswap_{int(round(rep*100)):03d}", "B", spack, 0.540)

    # Family C: has_abs=1 pb upgrade (has_abs=0 locked to z17) + clean eg
    print("  -- Family C: has_abs=1 pb multi-paradigm upgrade (off & std) + clean eg --")
    fam_c_packs = (
        "llm8b_3", "exp020_llm8b_sem_lr", "exp020_llm8b_joint_lr", "exp020_llm8b_mlp",
        "exp020_llm8b_abs1_spec", "j20_qwen3_06b_lora", "sem20_4", "sem20_top2", "exp20_ortho",
    )
    for pname in fam_c_packs:
        _, gk, _, gtk = all20[pname]
        for mtag, al_dict in (("off", off20), ("std", std20)):
            zk_a, ztk_a = al_dict[pname]
            for w_pb in (0.05, 0.10, 0.15, 0.20, 0.25):
                zu = np.where(ha_mask, (1.0 - w_pb) * z19 + w_pb * zk_a, z19)
                ztu = np.where(te_ha_mask, (1.0 - w_pb) * zt19 + w_pb * ztk_a, zt19)
                for w_eg in (0.00, 0.10, 0.15):
                    gu = (1.0 - w_eg) * g19 + w_eg * gk if w_eg > 0 else g19
                    gtu = (1.0 - w_eg) * gt19 + w_eg * gtk if w_eg > 0 else gt19
                    reg(
                        f"C_{pname}_{mtag}_pb{int(w_pb*100):02d}_eg{int(w_eg*100):02d}",
                        "C",
                        (zu, gu, ztu, gtu),
                        0.540,
                        verbose=(w_eg in (0.0, 0.10)),
                    )

    # Family D: Full-Stack Combo (best eqswap + best has_abs=1 + optional small has_abs=0 + clean eg)
    print("  -- Family D: Full-Stack Combo (eqswap + a1 4B-8B/Qwen/Sem + small a0 + eg) --")
    _, g_or, _, gt_or = all20["exp20_ortho"]
    _, g_l8, _, gt_l8 = all20["llm8b_3"]
    for rep in (0.50, 1.00):
        zb, gb, ztb, gtb = swap_cache[rep]
        for pname in ("llm8b_3", "exp020_llm8b_mlp", "j20_qwen3_06b_lora", "exp20_ortho"):
            zk_o, ztk_o = nested_offset_by_abs(all20[pname][0], all20[pname][2], zb, sa, fa, ha_mask, te_ha_mask)
            zk_s, ztk_s = nested_align_by_abs(all20[pname][0], all20[pname][2], zb, sa, fa, ha_mask, te_ha_mask)
            zl8_s, zl8t_s = nested_align_by_abs(all20["llm8b_3"][0], all20["llm8b_3"][2], zb, sa, fa, ha_mask, te_ha_mask)
            for w_a1 in (0.10, 0.15, 0.20):
                for w_a0 in (0.00, 0.05, 0.10):
                    for w_eg in (0.00, 0.10, 0.15):
                        za1 = (1.0 - w_a1) * zb + w_a1 * (zk_s if w_a0 > 0 else zk_o)
                        zta1 = (1.0 - w_a1) * ztb + w_a1 * (ztk_s if w_a0 > 0 else ztk_o)
                        if w_a0 > 0:
                            za0 = (1.0 - w_a0) * zb + w_a0 * zl8_s
                            zta0 = (1.0 - w_a0) * ztb + w_a0 * zl8t_s
                        else:
                            za0, zta0 = zb, ztb
                        zu = np.where(ha_mask, za1, za0)
                        ztu = np.where(te_ha_mask, zta1, zta0)
                        g_add = g_l8 if pname == "llm8b_3" else all20[pname][1]
                        gt_add = gt_l8 if pname == "llm8b_3" else all20[pname][3]
                        gu = (1.0 - w_eg) * gb + w_eg * g_add if w_eg > 0 else gb
                        gtu = (1.0 - w_eg) * gtb + w_eg * gt_add if w_eg > 0 else gtb
                        reg(
                            f"D_eq{int(rep*100)}_{pname}_a1_{int(w_a1*100)}_a0_{int(w_a0*100)}_eg{int(w_eg*100)}",
                            "D",
                            (zu, gu, ztu, gtu),
                            0.540,
                            verbose=(w_eg == 0.10 and w_a0 in (0.0, 0.05)),
                        )

    # Family E: Threshold sensitivity (0.535, 0.540, 0.545) on Top 5 safe bases across A-D
    print("  -- Family E: Threshold sensitivity on Top 5 bases across A-D --")
    safe_abcd = [
        r for r in p3_rows
        if r["family"] in ("A", "B", "C", "D") and not r["has1032"] and not r["has1581"] and 123 <= r["te_sel_a0"] <= 129
    ]
    if not safe_abcd:
        safe_abcd = [r for r in p3_rows if r["family"] in ("A", "B", "C", "D")]
    top5_e = []
    seen_e_fam = set()
    abcd_sorted = sorted(safe_abcd, key=lambda r: (r["smooth_t"] + r["fixed_t"] + r["testw_nokr24"]), reverse=True)
    for fam in ("A", "B", "C", "D"):
        fb = next((r for r in abcd_sorted if r["family"] == fam), None)
        if fb is not None:
            top5_e.append(fb)
            seen_e_fam.add(fam)
    for r in abcd_sorted:
        if len(top5_e) >= 5:
            break
        if r not in top5_e:
            top5_e.append(r)

    for br in top5_e:
        bpack, _, bfam = cand_packs[br["name"]]
        print(f"    Base: {br['name']} (Fam {bfam})")
        for thr in (0.535, 0.545):
            reg(f"E_{br['name']}@t{int(round(thr*1000))}", f"E({bfam})", bpack, thr=thr, verbose=True)

    # =====================================================================
    # PART 4: Top-20 w298_19v1 (500 draws) + Forensic Diff & eg Rank-Movers
    # =====================================================================
    all_cands = [r for r in p3_rows if r["family"] != "BASE"]
    for mkey in ("smooth_t", "fixed_t", "testw_nokr24"):
        ordered = sorted(all_cands, key=lambda r: r[mkey], reverse=True)
        for ri, rr in enumerate(ordered):
            rr["_rsum"] = rr.get("_rsum", 0) + ri

    safe_pool = [r for r in all_cands if not r["has1032"] and not r["has1581"] and 123 <= r["te_sel_a0"] <= 129]
    if len(safe_pool) < 20:
        safe_pool = all_cands
    top20_raw = sorted(safe_pool, key=lambda r: (r["_rsum"], -(r["smooth_t"] + r["fixed_t"] + r["testw_nokr24"])))[:20]

    eval_list = list(top20_raw)
    for fam in ("A", "B", "C", "D"):
        fb = min((r for r in safe_pool if r["family"] == fam), key=lambda r: r["_rsum"], default=None)
        if fb is not None and fb not in eval_list:
            eval_list.append(fb)

    print(f"\n=== PART 4: TOP-{len(eval_list)} SAFE CANDIDATES WITH 500-DRAW w298_19v1 vs exp019_v1 (0.68095) ===")
    top20_rows = [eval_cand("BASE_exp019_v1@540", "BASE", (z19, g19, zt19, gt19), thr=0.540, n_draws=500, verbose=True)]
    evaluated_map = {}
    for rr in eval_list:
        cpack, cthr, cfam = cand_packs[rr["name"]]
        fr = eval_cand(rr["name"], cfam, cpack, thr=cthr, n_draws=500, verbose=True)
        top20_rows.append(fr)
        evaluated_map[rr["name"]] = fr

    # Top 6 distinct finalists (best of A, B, C, D + top overall distinct)
    final6 = []
    seen_fn = set()
    for fam in ("A", "B", "C", "D"):
        fp = [evaluated_map[r["name"]] for r in eval_list if r["family"] == fam or r["family"] == f"E({fam})"]
        if fp:
            bf = max(fp, key=lambda r: (r["w298_19v1"], r["smooth_t"], r["testw_nokr24"], r["fixed_t"]))
            if bf["name"] not in seen_fn:
                final6.append(bf)
                seen_fn.add(bf["name"])
    for rr in sorted(
        evaluated_map.values(),
        key=lambda r: (r["w298_19v1"] * 0.005 + r["smooth_t"] + r["testw_nokr24"] + r["fixed_t"]),
        reverse=True,
    ):
        if len(final6) >= 6:
            break
        if rr["name"] not in seen_fn:
            final6.append(rr)
            seen_fn.add(rr["name"])

    te_idx = te.set_index("id")
    pb_8b_te = _prob(std20["llm8b_3"][1])
    pb_qw_te = _prob(std20["j20_qwen3_06b_lora"][1])
    g19_rank_map = pd.Series(gt19, index=te_ids).rank(ascending=False, method="min").to_dict()

    print("\n=== PART 4B: FORENSIC DIFF & `eg` RANK-MOVER AUDIT FOR TOP-6 FINALISTS vs exp019_v1 ===")
    forensic = []
    for r in final6:
        cpack, cthr, _ = cand_packs[r["name"]]
        _, _, zt_u, gt_u = cpack
        pbt_u = _prob(zt_u)
        sel_u = pbt_u >= cthr

        print(
            f"\n--- {r['name']} (Fam={r['family']}, thr={r['thr']:.3f}) | FixedT={r['fixed_t']:.5f} (Q={r['q']:.5f}, R={r['r']:.5f}) "
            f"| d19={r['d19']:+.5f} ({r['seed_wins_19']}/3s, {r['fold_wins_19']}/15f) | SmT={r['smooth_t']:.5f} "
            f"| N24={r['nokr24']:.5f} | TWN={r['testw_nokr24']:.5f} | AUC={r['auc']:.4f} N24A={r['nokr24_auc']:.4f} "
            f"a1={r['abs1_auc']:.4f} a0={r['abs0_auc']:.4f} lics={r['lics']:.4f} cav={r['cav']:.4f} "
            f"| w19={r['w298_19v1']*100:.1f}% | Te={r['te_sel']}/596 ({r['te_sel_a1']}+{r['te_sel_a0']}) | Sp19={r['sp_prio_19']:.5f} ---"
        )
        added_det, dropped_det = [], []
        print(f"  ADDED (+{len(r['added_19'])} vs exp019_v1):")
        for pid in r["added_19"]:
            rt = te_idx.loc[pid]
            p19v = float(pbt19[te_ids == pid][0])
            pnw = float(pbt_u[te_ids == pid][0])
            p8b = float(pb_8b_te[te_ids == pid][0])
            pqw = float(pb_qw_te[te_ids == pid][0])
            ttl = str(rt["title"])[:70]
            print(f"    + id={pid:4d} | {rt['venue']:5s} {int(rt['year'])} | abs={ha_map[pid]} | 19v1={p19v:.4f} new={pnw:.4f} 8b={p8b:.4f} qw={pqw:.4f} | {ttl}")
            added_det.append({"id": pid, "venue": str(rt["venue"]), "year": int(rt["year"]), "has_abs": ha_map[pid], "pb_19v1": round(p19v, 4), "pb_new": round(pnw, 4), "pb_8b": round(p8b, 4), "pb_qw": round(pqw, 4), "title": ttl})

        print(f"  DROPPED (-{len(r['dropped_19'])} vs exp019_v1):")
        for pid in r["dropped_19"]:
            rt = te_idx.loc[pid]
            p19v = float(pbt19[te_ids == pid][0])
            pnw = float(pbt_u[te_ids == pid][0])
            p8b = float(pb_8b_te[te_ids == pid][0])
            pqw = float(pb_qw_te[te_ids == pid][0])
            ttl = str(rt["title"])[:70]
            print(f"    - id={pid:4d} | {rt['venue']:5s} {int(rt['year'])} | abs={ha_map[pid]} | 19v1={p19v:.4f} new={pnw:.4f} 8b={p8b:.4f} qw={pqw:.4f} | {ttl}")
            dropped_det.append({"id": pid, "venue": str(rt["venue"]), "year": int(rt["year"]), "has_abs": ha_map[pid], "pb_19v1": round(p19v, 4), "pb_new": round(pnw, 4), "pb_8b": round(p8b, 4), "pb_qw": round(pqw, 4), "title": ttl})

        new_rmap = pd.Series(gt_u, index=te_ids).rank(ascending=False, method="min").to_dict()
        movers = []
        for pid in te_ids[sel_u]:
            r19 = int(g19_rank_map[int(pid)])
            rnw = int(new_rmap[int(pid)])
            rt = te_idx.loc[int(pid)]
            movers.append((r19 - rnw, int(pid), str(rt["venue"]), int(rt["year"]), r19, rnw, str(rt["title"])[:60]))
        demoted = sorted(movers, key=lambda x: x[0])[:10]
        promoted = sorted(movers, key=lambda x: x[0], reverse=True)[:10]
        print("  TOP 10 `eg` DEMOTED (vs g19v1):")
        for dlt, pid, ven, yr, r19, rnw, ttl in demoted:
            print(f"    v id={pid:4d} | {ven:5s} {yr} | r19={r19:3d} -> rNew={rnw:3d} ({dlt:+4d}) | {ttl}")
        print("  TOP 10 `eg` PROMOTED (vs g19v1):")
        for dlt, pid, ven, yr, r19, rnw, ttl in promoted:
            print(f"    ^ id={pid:4d} | {ven:5s} {yr} | r19={r19:3d} -> rNew={rnw:3d} ({dlt:+4d}) | {ttl}")

        forensic.append({
            "candidate": r,
            "added": added_det,
            "dropped": dropped_det,
            "top10_demoted": [{"id": x[1], "venue": x[2], "year": x[3], "rank_19": x[4], "rank_new": x[5], "delta": x[0], "title": x[6]} for x in demoted],
            "top10_promoted": [{"id": x[1], "venue": x[2], "year": x[3], "rank_19": x[4], "rank_new": x[5], "delta": x[0], "title": x[6]} for x in promoted],
        })

    for rr in p3_rows:
        rr.pop("_rsum", None)

    out_json = OUT / "exp020_local_audit.json"
    out_json.write_text(
        json.dumps(
            {
                "part1_standalone": p1_rows,
                "part2_marginal": p2_rows,
                "part3_grid": p3_rows,
                "part4_top20_w298": top20_rows,
                "part4_forensic_top6": forensic,
            },
            indent=2,
        ),
        encoding="utf-8",
        newline="\n",
    )
    print(f"\nSaved {out_json} in {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        raise SystemExit(main())
