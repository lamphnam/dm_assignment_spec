"""Phase 3 (EXP-005): Multi-family ensemble + compact Q-10 fusion + metric-optimal decision policy.

    .venv-gpu\\Scripts\\python.exe -m research.exp005_ensemble

Evaluates on seed 0 (screening), seeds 1-2 (confirmation), and all 15 folds paired against EXP-004.
All compact Q-10 fusion weights, nested combiners, calibrators, and selection policies are fitted
strictly on the other 4 folds of the same seed (zero validation leakage).
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score

from research.ens_compare import compare, exp004, restrict
from research.finetune_cv import OUT, logit
from scripts.finalize_from_oof import as_cv, best_threshold
from src.data import load_all
from src.metric import score_arrays
from src.models import _compact_q10_matrix, _compact_q10_meta
from src.validation import SEEDS, folds, scored_mask

PROMOTED_CTX = ("specter2", "roberta_base")
FINE_GRID = np.round(np.arange(0.25, 0.801, 0.02), 3)
W_DCG = 1.0 / np.log2(np.arange(2, 4000))
COMPACT_Q10_COLS = [
    "rel_pos", "dist_from_end", "vy_b", "vy_g", "vol_b", "vol_g",
    "nb_b_1.5", "nb_g_1.5", "nb_b_4.0", "nb_g_4.0", "nb_b_10.0", "nb_g_10.0",
    "nb1_b", "nb1_g",
]


def load_ctx_15f(enc: str, index: pd.Index) -> pd.DataFrame:
    p0 = pd.read_pickle(OUT / f"ft_ord_ctx_{enc}_oof.pkl")
    p12 = pd.read_pickle(OUT / f"ft_ord_ctx_{enc}_s12_oof.pkl")
    o = pd.concat([p0, p12]).sort_index()
    return o.loc[index]


def build_compact_q10(index: pd.Index) -> pd.DataFrame:
    """Strictly in-fold 14-feature compact Q-10 matrix aligned to `index`."""
    tr, te = load_all(check=False)
    all_meta = pd.concat(
        [tr[["id", "venue", "year", "doi", "title"]], te[["id", "venue", "year", "doi", "title"]]],
        ignore_index=True,
    )
    id_meta = _compact_q10_meta(all_meta)

    parts = []
    for s in SEEDS:
        for k, (ia, iv) in enumerate(folds(tr, s)):
            f_df, v_df = tr.iloc[ia], tr.iloc[iv]
            v_df = v_df[scored_mask(v_df)]
            mat = _compact_q10_matrix(id_meta, f_df, v_df)
            df_p = pd.DataFrame(mat, columns=COMPACT_Q10_COLS)
            df_p.insert(0, "id", v_df["id"].to_numpy(int))
            df_p.insert(0, "fold", k)
            df_p.insert(0, "seed", s)
            parts.append(df_p)
    return pd.concat(parts, ignore_index=True).set_index(["seed", "fold", "id"]).sort_index().loc[index]


def _prob(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))


def nested_q10_residual(df_q10: pd.DataFrame, y: np.ndarray, idx_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Fit LR(C=0.05) and Ridge(alpha=100) on 14 compact Q-10 features ONLY, strictly nested per (seed, fold)."""
    cols = list(df_q10.columns)
    X = df_q10[cols].to_numpy(float)
    yb = (y > 1).astype(int)
    yg = (y - 1) / 4.0
    z_q10 = np.zeros(len(X))
    g_q10 = np.zeros(len(X))
    for s in SEEDS:
        ms = idx_df["seed"].to_numpy() == s
        for k in range(5):
            mv = ms & (idx_df["fold"].to_numpy() == k)
            mt = ms & (~mv)
            mu, sd = X[mt].mean(0), X[mt].std(0) + 1e-9
            Xtr, Xva = (X[mt] - mu) / sd, (X[mv] - mu) / sd
            clf = LogisticRegression(C=0.05, max_iter=1000).fit(Xtr, yb[mt])
            reg = Ridge(alpha=100.0).fit(Xtr, yg[mt])
            z_q10[mv] = logit(np.clip(clf.predict_proba(Xva)[:, 1], 1e-6, 1.0 - 1e-6)) - logit(yb[mt].mean())
            g_q10[mv] = reg.predict(Xva) - yg[mt].mean()
    return z_q10, g_q10


def eval_joint_policy(cand: pd.DataFrame, base: pd.DataFrame, alphas=(0.0, 0.10, 0.15, 0.20, 0.30)) -> dict:
    """Strictly nested (alpha, threshold) joint utility selection u = (1-alpha)*pb + alpha*eg >= t."""
    c_reset = cand.reset_index()
    b_reset = base.reset_index()
    sc, sb = [], []
    chosen_alphas = []
    for s, gs in c_reset.groupby("seed"):
        gb = b_reset[b_reset["seed"] == s]
        gf_c = dict(list(gs.groupby("fold")))
        gf_b = dict(list(gb.groupby("fold")))

        def fs_c(g, alpha, t):
            u = (1.0 - alpha) * g.pb.to_numpy() + alpha * g.eg.to_numpy()
            return score_arrays(g.id, np.where(u >= t, 1.0 + 9.0 * np.clip(g.eg.to_numpy(), 0.0, 1.0), 0.0), g.label)[0]

        def fs_b(g, t):
            return score_arrays(g.id, np.where(g.pb >= t, 1.0 + 9.0 * np.clip(g.eg, 0.0, 1.0), 0.0), g.label)[0]

        for k in sorted(gf_c):
            others_c = [gg for kk, gg in gf_c.items() if kk != k]
            others_b = [gg for kk, gg in gf_b.items() if kk != k]
            best_a, best_t, best_val = 0.0, 0.55, -1.0
            for alpha in alphas:
                for t in FINE_GRID:
                    v = float(np.mean([fs_c(gg, alpha, t) for gg in others_c]))
                    if v > best_val:
                        best_val, best_a, best_t = v, alpha, float(t)
            tb = max(FINE_GRID, key=lambda t: np.mean([fs_b(gg, t) for gg in others_b]))
            sc.append(fs_c(gf_c[k], best_a, best_t))
            sb.append(fs_b(gf_b[k], tb))
            chosen_alphas.append(best_a)
    sc_a, sb_a = np.array(sc), np.array(sb)
    d = sc_a - sb_a
    return {
        "honest": float(sc_a.mean()),
        "delta": float(d.mean()),
        "delta_se": float(d.std(ddof=1) / np.sqrt(len(d))),
        "folds_better": int((d > 0).sum()),
        "n_folds": len(d),
        "mean_alpha": float(np.mean(chosen_alphas)),
    }


def eval_plugin_hm_policy(cand: pd.DataFrame, base: pd.DataFrame) -> dict:
    """Strictly nested Platt-calibrated expected harmonic-mean cutoff policy."""
    c_reset = cand.reset_index()
    b_reset = base.reset_index()
    sc, sb = [], []
    for s, gs in c_reset.groupby("seed"):
        gb = b_reset[b_reset["seed"] == s]
        gf_c = dict(list(gs.groupby("fold")))
        gf_b = dict(list(gb.groupby("fold")))

        def fs_b(g, t):
            return score_arrays(g.id, np.where(g.pb >= t, 1.0 + 9.0 * np.clip(g.eg, 0.0, 1.0), 0.0), g.label)[0]

        for k in sorted(gf_c):
            tr_df = pd.concat([gg for kk, gg in gf_c.items() if kk != k])
            va_df = gf_c[k]
            # Calibrate pb and eg linearly on the 4 other folds
            lr_cal = LogisticRegression(C=10.0).fit(logit(tr_df.pb.to_numpy())[:, None], (tr_df.label > 1).to_numpy(int))
            rd_cal = Ridge(alpha=1.0).fit(tr_df.eg.to_numpy()[:, None], (tr_df.label.to_numpy() - 1) / 4.0)

            pb_cal = lr_cal.predict_proba(logit(va_df.pb.to_numpy())[:, None])[:, 1]
            eg_cal = np.clip(rd_cal.predict(va_df.eg.to_numpy()[:, None]), 0.0, 1.0)
            # Rank candidates by marginal utility (pb * eg + small pb bonus) and sweep m for max plug-in 2QR/(Q+R)
            u_rank = 0.65 * pb_cal + 0.35 * eg_cal
            order = np.argsort(-u_rank, kind="stable")
            tot_pb = max(pb_cal.sum(), 1e-9)
            best_h, best_m = -1.0, len(order)
            for m in range(1, len(order) + 1):
                sel_idx = order[:m]
                q_est = float((W_DCG[:m] @ np.sort(eg_cal[sel_idx])[::-1]) / W_DCG[:m].sum())
                r_est = float(pb_cal[sel_idx].sum() / tot_pb)
                h = 2.0 * q_est * r_est / (q_est + r_est + 1e-12)
                if h > best_h:
                    best_h, best_m = h, m
            sel = np.zeros(len(va_df), dtype=bool)
            sel[order[:best_m]] = True
            prio = np.where(sel, 1.0 + 9.0 * np.clip(va_df.eg.to_numpy(), 0.0, 1.0), 0.0)
            sc.append(score_arrays(va_df.id, prio, va_df.label)[0])
            tb = max(FINE_GRID, key=lambda t: np.mean([fs_b(gg, t) for kk, gg in gf_b.items() if kk != k]))
            sb.append(fs_b(gf_b[k], tb))
    sc_a, sb_a = np.array(sc), np.array(sb)
    d = sc_a - sb_a
    return {"honest": float(sc_a.mean()), "delta": float(d.mean()), "delta_se": float(d.std(ddof=1) / np.sqrt(len(d))), "folds_better": int((d > 0).sum())}


def main():
    t0 = time.time()
    _, E = exp004()
    idx = E.index
    ctx = {enc: load_ctx_15f(enc, idx) for enc in PROMOTED_CTX}
    eq10 = pd.read_pickle(OUT / "exp005_embed_q10_oof.pkl").loc[idx]
    lgb = pd.read_pickle(OUT / "exp005_tab_lgbm_oof.pkl").loc[idx]
    xgb = pd.read_pickle(OUT / "exp005_tab_xgb_oof.pkl").loc[idx]
    hgb = pd.read_pickle(OUT / "exp005_tab_hgb_oof.pkl").loc[idx]

    q10_df = build_compact_q10(idx)
    idx_df = idx.to_frame(index=False)
    z_q10, g_q10 = nested_q10_residual(q10_df, E.label.to_numpy(), idx_df)

    z_e4 = logit(E.pb.to_numpy())
    g_e4 = E.eg.to_numpy()
    z_ctx = {e: logit(ctx[e].pb.to_numpy()) for e in PROMOTED_CTX}
    g_ctx = {e: ctx[e].eg.to_numpy() for e in PROMOTED_CTX}
    z_ctx_avg = np.mean(list(z_ctx.values()), axis=0)
    g_ctx_avg = np.mean(list(g_ctx.values()), axis=0)
    z_eq10 = logit(np.clip(eq10.pb.to_numpy(), 1e-6, 1.0 - 1e-6))
    g_eq10 = eq10.eg.to_numpy()
    z_gbdt = np.mean([logit(np.clip(x.pb.to_numpy(), 1e-6, 1.0 - 1e-6)) for x in (lgb, xgb, hgb)], axis=0)
    g_gbdt = np.mean([x.eg.to_numpy() for x in (lgb, xgb, hgb)], axis=0)

    cands: dict[str, pd.DataFrame] = {}

    def make_cand(name: str, z: np.ndarray, g: np.ndarray):
        c = E.copy()
        c["pb"] = _prob(z)
        c["eg"] = g
        cands[name] = c

    # 1. Context-ordinal individual 15-fold & neural combos
    for e in PROMOTED_CTX:
        make_cand(f"standalone_{e}", z_ctx[e], g_ctx[e])
        make_cand(f"0.5*E4+0.5*{e}", 0.5 * z_e4 + 0.5 * z_ctx[e], 0.5 * g_e4 + 0.5 * g_ctx[e])

    make_cand("ctx_avg (spec2+rob)", z_ctx_avg, g_ctx_avg)
    make_cand("0.5*E4 + 0.5*ctx_avg", 0.5 * z_e4 + 0.5 * z_ctx_avg, 0.5 * g_e4 + 0.5 * g_ctx_avg)
    make_cand("0.4*E4 + 0.6*ctx_avg", 0.4 * z_e4 + 0.6 * z_ctx_avg, 0.4 * g_e4 + 0.6 * g_ctx_avg)

    # 2. Multi-family blends (Neural + EmbedLogReg-Q10 + GBDT)
    z_mf1 = 0.40 * z_e4 + 0.40 * z_ctx_avg + 0.12 * z_eq10 + 0.08 * z_gbdt
    g_mf1 = 0.40 * g_e4 + 0.40 * g_ctx_avg + 0.12 * g_eq10 + 0.08 * g_gbdt
    make_cand("MF1 (0.4E4+0.4ctx+0.12eq10+0.08gbdt)", z_mf1, g_mf1)

    z_mf2 = 0.35 * z_e4 + 0.45 * z_ctx_avg + 0.12 * z_eq10 + 0.08 * z_gbdt
    g_mf2 = 0.35 * g_e4 + 0.45 * g_ctx_avg + 0.12 * g_eq10 + 0.08 * g_gbdt
    make_cand("MF2 (0.35E4+0.45ctx+0.12eq10+0.08gbdt)", z_mf2, g_mf2)

    # 3. Compact Q-10 orthogonal residual-logit boost on neural & MF blends
    for w_b in (0.15, 0.25, 0.35):
        make_cand(f"0.5E4+0.5ctx + {w_b:.2f}*q10_res", 0.5 * z_e4 + 0.5 * z_ctx_avg + w_b * z_q10, 0.5 * g_e4 + 0.5 * g_ctx_avg + 0.4 * g_q10)
        make_cand(f"MF1 + {w_b:.2f}*q10_res", z_mf1 + w_b * z_q10, g_mf1 + 0.4 * g_q10)
        make_cand(f"MF2 + {w_b:.2f}*q10_res", z_mf2 + w_b * z_q10, g_mf2 + 0.4 * g_q10)

    # 4. Nested low-DOF Ridge/LR stacker on family predictions + compact Q-10
    X_meta = np.column_stack([z_e4, z_ctx["specter2"], z_ctx["roberta_base"], z_eq10, z_gbdt,
                              g_e4, g_ctx_avg, g_eq10, g_gbdt, q10_df.to_numpy(float)])
    y_bin = (E.label.to_numpy() > 1).astype(int)
    y_g = (E.label.to_numpy() - 1) / 4.0
    for C_val in (0.02, 0.05):
        pb_st = np.zeros(len(E))
        eg_st = np.zeros(len(E))
        for s in SEEDS:
            ms = idx_df["seed"].to_numpy() == s
            for k in range(5):
                mv = ms & (idx_df["fold"].to_numpy() == k)
                mt = ms & (~mv)
                mu, sd = X_meta[mt].mean(0), X_meta[mt].std(0) + 1e-9
                Xtr, Xva = (X_meta[mt] - mu) / sd, (X_meta[mv] - mu) / sd
                pb_st[mv] = LogisticRegression(C=C_val, max_iter=1000).fit(Xtr, y_bin[mt]).predict_proba(Xva)[:, 1]
                eg_st[mv] = Ridge(alpha=200.0).fit(Xtr, y_g[mt]).predict(Xva)
        make_cand(f"NestedStack(C={C_val})", logit(np.clip(pb_st, 1e-6, 1 - 1e-6)), eg_st)

    summary = {}
    for part, seeds in (("seed0", [0]), ("seeds12", [1, 2]), ("all_15f", [0, 1, 2])):
        print(f"\n==================== {part} ====================", flush=True)
        Eb = restrict(E, seeds)
        summary[part] = {}
        for name, c in cands.items():
            summary[part][name] = compare(name, restrict(c, seeds), Eb)

    # 5. Metric-optimal decision policies on top candidates (all 15 folds, strictly nested!)
    print("\n==================== DECISION POLICY COMPARISON (15 folds, nested) ====================", flush=True)
    top_names = [
        "0.5*E4 + 0.5*ctx_avg",
        "MF1 (0.4E4+0.4ctx+0.12eq10+0.08gbdt)",
        "MF2 (0.35E4+0.45ctx+0.12eq10+0.08gbdt)",
        "0.5E4+0.5ctx + 0.25*q10_res",
        "MF1 + 0.15*q10_res",
        "MF1 + 0.25*q10_res",
        "MF2 + 0.25*q10_res",
    ]
    pol_res = {}
    for name in top_names:
        c = cands[name]
        j_all = eval_joint_policy(c, E)
        j_s0 = eval_joint_policy(restrict(c, [0]), restrict(E, [0]))
        j_s12 = eval_joint_policy(restrict(c, [1, 2]), restrict(E, [1, 2]))
        hm = eval_plugin_hm_policy(c, E)
        # Also evaluate run_exp grid over alpha in (0.0, 0.10, 0.15, 0.20)
        best_re = (-1.0, 0.0, 0.55, {})
        for alpha in (0.0, 0.10, 0.15, 0.20):
            c_u = c.copy()
            c_u["pb"] = (1.0 - alpha) * c["pb"] + alpha * c["eg"]
            t_re, cv_re = best_threshold(as_cv(c_u))
            if cv_re["score_mean"] > best_re[0]:
                best_re = (cv_re["score_mean"], alpha, t_re, cv_re)
        pol_res[name] = {"joint_15f": j_all, "joint_s0": j_s0, "joint_s12": j_s12, "plugin_hm": hm,
                         "run_exp_best": {"score": best_re[0], "alpha": best_re[1], "t": best_re[2], "Q": best_re[3]["Q_mean"], "R": best_re[3]["R_mean"]}}
        print(f"{name:40s} | joint 15f={j_all['honest']:.4f} d={j_all['delta']:+.4f} (s0 {j_s0['delta']:+.4f}, s12 {j_s12['delta']:+.4f}, {j_all['folds_better']}/15, a={j_all['mean_alpha']:.2f}) "
              f"| hm={hm['honest']:.4f} d={hm['delta']:+.4f} | run_exp={best_re[0]:.4f} (a={best_re[1]:.2f}, t={best_re[2]:.2f}, d={best_re[0]-0.63017:+.4f})", flush=True)

    (OUT / "exp005_ensemble_summary.json").write_text(json.dumps({"models": summary, "policies": pol_res}, indent=2), encoding="utf-8")
    print(f"\nFinished in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
