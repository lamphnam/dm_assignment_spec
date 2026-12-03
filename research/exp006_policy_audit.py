"""15-fold nested CV audit of metric-optimal decision policies (Huong A) on EXP-006.

    .venv-gpu\\Scripts\\python.exe -m research.exp006_policy_audit
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score

from research.ens_compare import exp004
from research.exp005_ensemble import _prob, build_compact_q10, nested_q10_residual
from research.finetune_cv import OUT, logit
from scripts.blend_exp006_local import discover_ctx_models
from src.data import ROOT
from src.metric import score_arrays, to_priority
from src.validation import SEEDS

P0_GRID = np.round(np.arange(0.30, 0.801, 0.025), 4)


def build_exp006_oofs():
    """Reconstruct exact 15-fold HybQ(C=0.05) and StackQ(C=0.05) OOFs (matching blend_exp006_local)."""
    _, E4 = exp004()
    idx = E4.index
    idx_df = idx.to_frame(index=False)
    y = E4.label.to_numpy(int)
    yb = (y > 1).astype(int)
    yg = (y - 1) / 4.0

    ctx_models = discover_ctx_models(idx, E4, require_test=False, min_oof_auc=0.78)
    eq10 = pd.read_pickle(OUT / "exp005_embed_q10_oof.pkl").loc[idx]
    lgb = pd.read_pickle(OUT / "exp005_tab_lgbm_oof.pkl").loc[idx]
    xgb = pd.read_pickle(OUT / "exp005_tab_xgb_oof.pkl").loc[idx]
    hgb = pd.read_pickle(OUT / "exp005_tab_hgb_oof.pkl").loc[idx]

    q10_df = build_compact_q10(idx)
    z_q10, g_q10 = nested_q10_residual(q10_df, y, idx_df)

    z_e4 = logit(E4.pb.to_numpy())
    g_e4 = E4.eg.to_numpy()
    z_eq10 = logit(np.clip(eq10.pb.to_numpy(), 1e-6, 1.0 - 1e-6))
    g_eq10 = eq10.eg.to_numpy()
    z_gbdt = np.mean([logit(np.clip(x.pb.to_numpy(), 1e-6, 1.0 - 1e-6)) for x in (lgb, xgb, hgb)], axis=0)
    g_gbdt = np.mean([x.eg.to_numpy() for x in (lgb, xgb, hgb)], axis=0)

    z_ctx_all = np.mean([logit(np.clip(df.pb.to_numpy(), 1e-6, 1.0 - 1e-6)) for df, _ in ctx_models.values()], axis=0)
    g_ctx_all = np.mean([df.eg.to_numpy() for df, _ in ctx_models.values()], axis=0)

    X_meta_q = np.column_stack(
        [z_e4]
        + [logit(np.clip(ctx_models[k][0][qc].to_numpy(), 1e-6, 1.0 - 1e-6)) for k in sorted(ctx_models) for qc in ("q2", "q3", "q4", "q5")]
        + [z_eq10, z_gbdt, g_e4, g_ctx_all, g_eq10, g_gbdt, q10_df.to_numpy(float)]
    )
    pb_stq, eg_stq = np.zeros(len(y)), np.zeros(len(y))
    for s in SEEDS:
        ms = idx_df["seed"].to_numpy() == s
        for k in range(5):
            mv = ms & (idx_df["fold"].to_numpy() == k)
            mt = ms & (~mv)
            mu, sd = X_meta_q[mt].mean(0), X_meta_q[mt].std(0) + 1e-9
            Xtr, Xva = (X_meta_q[mt] - mu) / sd, (X_meta_q[mv] - mu) / sd
            pb_stq[mv] = LogisticRegression(C=0.05, max_iter=1000).fit(Xtr, yb[mt]).predict_proba(Xva)[:, 1]
            eg_stq[mv] = Ridge(alpha=200.0).fit(Xtr, yg[mt]).predict(Xva)
    z_stq = logit(np.clip(pb_stq, 1e-6, 1.0 - 1e-6))

    z_mix = 0.5 * z_e4 + 0.5 * z_ctx_all + 0.35 * z_q10
    g_mix = 0.5 * g_e4 + 0.5 * g_ctx_all + 0.40 * g_q10

    hybq = E4.copy()
    hybq["pb"] = _prob(0.425 * z_mix + 0.425 * z_stq + 0.15 * z_eq10)
    hybq["eg"] = 0.425 * g_mix + 0.425 * eg_stq + 0.15 * g_eq10
    hybq["eg_stq"] = eg_stq

    stackq = E4.copy()
    stackq["pb"] = pb_stq
    stackq["eg"] = eg_stq
    stackq["eg_stq"] = eg_stq

    return hybq, stackq, sorted(ctx_models)


def _calibrate_fold(pb_tr, eg_tr, y_tr, pb_va, eg_va):
    yb_tr = (y_tr > 1).astype(int)
    yg_tr = (y_tr - 1) / 4.0
    l_tr = logit(np.clip(pb_tr, 1e-6, 1.0 - 1e-6)).reshape(-1, 1)
    l_va = logit(np.clip(pb_va, 1e-6, 1.0 - 1e-6)).reshape(-1, 1)
    p_clf = LogisticRegression(C=10.0, max_iter=500).fit(l_tr, yb_tr)
    p_cal_tr = p_clf.predict_proba(l_tr)[:, 1]
    p_cal_va = p_clf.predict_proba(l_va)[:, 1]

    X_tr = np.column_stack([eg_tr, pb_tr])
    X_va = np.column_stack([eg_va, pb_va])
    e_reg = Ridge(alpha=1.0).fit(X_tr, yg_tr)
    e_cal_tr = np.clip(e_reg.predict(X_tr), 0.0, 1.0)
    e_cal_va = np.clip(e_reg.predict(X_va), 0.0, 1.0)

    e1_reg = Ridge(alpha=1.0).fit(eg_tr.reshape(-1, 1), yg_tr)
    e1_cal_va = np.clip(e1_reg.predict(eg_va.reshape(-1, 1)), 0.0, 1.0)
    return p_cal_tr, p_cal_va, e_cal_tr, e_cal_va, e1_cal_va


def _plugin_h(e_sorted: np.ndarray, p_sorted: np.ndarray, mask: np.ndarray, w: np.ndarray, pos_tot: float) -> float:
    k = int(mask.sum())
    if k == 0:
        return 0.0
    wk = w[:k]
    q_hat = float(np.dot(wk, e_sorted[mask]) / wk.sum())
    r_hat = float(p_sorted[mask].sum() / pos_tot)
    if q_hat <= 0.0 or r_hat <= 0.0:
        return 0.0
    return 2.0 * q_hat * r_hat / (q_hat + r_hat)


def plugin_select(p_vec: np.ndarray, e_vec: np.ndarray, gamma: float = 1.0) -> np.ndarray:
    """Threshold-free Bayes plug-in maximizer of expected H(Q, R) ordered by e_vec."""
    n = len(p_vec)
    order = np.argsort(-e_vec, kind="mergesort")
    e_s = np.clip(e_vec[order], 0.0, 1.0)
    p_s = np.clip(gamma * p_vec[order], 0.0, 1.0)
    pos_tot = max(1e-6, float(p_s.sum()))
    w = 1.0 / np.log2(np.arange(2, n + 2, dtype=float))

    # Best contiguous prefix along e_s
    w_cum = np.cumsum(w)
    we_cum = np.cumsum(w * e_s)
    p_cum = np.cumsum(p_s)
    q_arr = we_cum / w_cum
    r_arr = p_cum / pos_tot
    denom = q_arr + r_arr
    h_arr = np.where(denom > 0.0, 2.0 * q_arr * r_arr / np.where(denom > 0.0, denom, 1.0), 0.0)
    best_k = int(np.argmax(h_arr)) + 1
    mask = np.zeros(n, dtype=bool)
    mask[:best_k] = True
    best_h = float(h_arr[best_k - 1])

    # Exact single-item add/drop coordinate ascent preserving descending e_s order
    for _ in range(3):
        changed = False
        for j in range(n):
            mask[j] = not mask[j]
            h_new = _plugin_h(e_s, p_s, mask, w, pos_tot)
            if h_new > best_h + 1e-9:
                best_h = h_new
                changed = True
            else:
                mask[j] = not mask[j]
        if not changed:
            break

    sel = np.zeros(n, dtype=bool)
    sel[order[mask]] = True
    return sel


def eval_fold_policies(df: pd.DataFrame) -> dict[str, list[dict]]:
    idx_df = df.index.to_frame(index=False)
    seeds_a = idx_df["seed"].to_numpy(int)
    folds_a = idx_df["fold"].to_numpy(int)
    ids_a = idx_df["id"].to_numpy(int)
    y_a = df["label"].to_numpy(int)
    pb_a = df["pb"].to_numpy(float)
    eg_a = df["eg"].to_numpy(float)
    eg_stq_a = df["eg_stq"].to_numpy(float)

    names = [
        "P0_baseline",
        "P1_ecal_sel",
        "P2_theory_0.3",
        "P2_theory_0.5",
        "P2_theory_0.7",
        "P2_theory_1.0",
        "P2_nested_2d",
        "P3_plugin_g1",
        "P3_plugin_scaled",
        "P4_ord_eg_stq",
        "P4_ord_ecal",
        "P4_ord_ecal1d",
        "P4_ord_0.7e_0.3p",
    ]
    out: dict[str, list[dict]] = {n: [] for n in names}

    for s in SEEDS:
        ms = seeds_a == s
        for k in range(5):
            mv = ms & (folds_a == k)
            mt = ms & (~mv)
            id_tr, y_tr, pb_tr, eg_tr = ids_a[mt], y_a[mt], pb_a[mt], eg_a[mt]
            id_va, y_va, pb_va, eg_va = ids_a[mv], y_a[mv], pb_a[mv], eg_a[mv]
            stq_va = eg_stq_a[mv]

            p_cal_tr, p_cal_va, e_cal_tr, e_cal_va, e1_cal_va = _calibrate_fold(pb_tr, eg_tr, y_tr, pb_va, eg_va)

            def rec(name: str, prio: np.ndarray):
                sc, qv, rv = score_arrays(id_va, prio, y_va)
                out[name].append(
                    {"seed": s, "fold": k, "score": sc, "Q": qv, "R": rv, "share": float((prio > 0).mean()), "ids": id_va, "y": y_va, "prio": prio}
                )

            # P0: exact baseline
            t0 = max(P0_GRID, key=lambda t: score_arrays(id_tr, to_priority(eg_tr, pb_tr, float(t)), y_tr)[0])
            rec("P0_baseline", to_priority(eg_va, pb_va, float(t0)))

            # P4: ordering-only variants on P0 selection
            sel0 = pb_va >= float(t0)
            rec("P4_ord_eg_stq", np.where(sel0, 1.0 + 9.0 * np.clip(stq_va, 0.0, 1.0), 0.0))
            rec("P4_ord_ecal", np.where(sel0, 1.0 + 9.0 * e_cal_va, 0.0))
            rec("P4_ord_ecal1d", np.where(sel0, 1.0 + 9.0 * e1_cal_va, 0.0))
            rec("P4_ord_0.7e_0.3p", np.where(sel0, 1.0 + 9.0 * (0.7 * e_cal_va + 0.3 * p_cal_va), 0.0))

            # P1: pure e_cal threshold
            e_grid = np.linspace(0.15, 0.65, 41)
            t1 = max(e_grid, key=lambda t: score_arrays(id_tr, to_priority(e_cal_tr, e_cal_tr, float(t)), y_tr)[0])
            rec("P1_ecal_sel", to_priority(e_cal_va, e_cal_va, float(t1)))

            # P2_theory(lam)
            best_2d = (-1.0, 0.5, 0.5)
            for lam in (0.0, 0.25, 0.3, 0.5, 0.7, 0.75, 1.0, 1.5, 2.0, 3.0):
                u_tr = e_cal_tr + lam * p_cal_tr
                u_va = e_cal_va + lam * p_cal_va
                u_grid = np.linspace(float(np.quantile(u_tr, 0.15)), float(np.quantile(u_tr, 0.85)), 35)
                best_t, best_s = float(u_grid[0]), -1.0
                for t in u_grid:
                    sc = score_arrays(id_tr, np.where(u_tr >= t, 1.0 + 9.0 * e_cal_tr, 0.0), y_tr)[0]
                    if sc > best_s:
                        best_s, best_t = sc, float(t)
                if lam in (0.3, 0.5, 0.7, 1.0):
                    rec(f"P2_theory_{lam}", np.where(u_va >= best_t, 1.0 + 9.0 * e_cal_va, 0.0))
                if lam in (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0) and best_s > best_2d[0]:
                    best_2d = (best_s, lam, best_t)

            _, lam_b, tb = best_2d
            u_va_b = e_cal_va + lam_b * p_cal_va
            rec("P2_nested_2d", np.where(u_va_b >= tb, 1.0 + 9.0 * e_cal_va, 0.0))

            # P3: zero-threshold plug-in Bayes H(Q, R)
            sel_g1 = plugin_select(p_cal_va, e_cal_va, gamma=1.0)
            rec("P3_plugin_g1", np.where(sel_g1, 1.0 + 9.0 * e_cal_va, 0.0))

            best_gam = max(
                (0.7, 0.85, 1.0, 1.15, 1.3),
                key=lambda g: score_arrays(id_tr, np.where(plugin_select(p_cal_tr, e_cal_tr, gamma=g), 1.0 + 9.0 * e_cal_tr, 0.0), y_tr)[0],
            )
            sel_gs = plugin_select(p_cal_va, e_cal_va, gamma=best_gam)
            rec("P3_plugin_scaled", np.where(sel_gs, 1.0 + 9.0 * e_cal_va, 0.0))

    return out


def summarize(rows: list[dict], base_rows: list[dict]) -> dict:
    sc = np.array([r["score"] for r in rows])
    bsc = np.array([r["score"] for r in base_rows])
    d = sc - bsc
    by_seed = {str(s): round(float(d[s * 5 : (s + 1) * 5].mean()), 5) for s in SEEDS}
    return {
        "honest": round(float(sc.mean()), 5),
        "delta": round(float(d.mean()), 5),
        "se": round(float(d.std(ddof=1) / math.sqrt(len(d))), 5),
        "wins": int((d > 0).sum()),
        "by_seed": by_seed,
        "Q": round(float(np.mean([r["Q"] for r in rows])), 4),
        "R": round(float(np.mean([r["R"] for r in rows])), 4),
        "share": round(float(np.mean([r["share"] for r in rows])), 3),
    }


def main() -> int:
    hybq, stackq, ctx_keys = build_exp006_oofs()
    auc_h = roc_auc_score(hybq["label"] > 1, hybq["pb"])
    auc_s = roc_auc_score(stackq["label"] > 1, stackq["pb"])
    print(f"Models={ctx_keys} | HybQ AUC={auc_h:.4f} | StackQ AUC={auc_s:.4f}", flush=True)

    res_h = eval_fold_policies(hybq)
    base_h = res_h["P0_baseline"]
    print("\n=== HUONG A AUDIT ON HybQ(C=0.05) [vs P0_baseline] ===")
    summ_h = {}
    for name, rows in res_h.items():
        sm = summarize(rows, base_h)
        summ_h[name] = {k: v for k, v in sm.items()}
        print(
            f"{name:20s} | honest={sm['honest']:.4f} d={sm['delta']:+.4f} (se {sm['se']:.4f}, {sm['wins']:2d}/15) "
            f"seed={sm['by_seed']} | Q={sm['Q']:.4f} R={sm['R']:.4f} sel={sm['share']:.3f}"
        )

    res_s = eval_fold_policies(stackq)
    print("\n=== HUONG A AUDIT ON StackQ(C=0.05) [vs HybQ P0_baseline] ===")
    summ_s = {}
    for name in ("P0_baseline", "P2_theory_0.5", "P2_nested_2d", "P3_plugin_g1", "P3_plugin_scaled"):
        sm = summarize(res_s[name], base_h)
        summ_s[name] = sm
        print(
            f"StackQ+{name:15s} | honest={sm['honest']:.4f} d={sm['delta']:+.4f} (se {sm['se']:.4f}, {sm['wins']:2d}/15) "
            f"seed={sm['by_seed']} | Q={sm['Q']:.4f} R={sm['R']:.4f} sel={sm['share']:.3f}"
        )

    # Stability check at exact Kaggle split size (n=298, 100 subsets per fold = 1500 splits)
    best_name = max((n for n in res_h if n != "P0_baseline"), key=lambda n: summ_h[n]["honest"])
    rng = np.random.default_rng(42)
    s298_base, s298_best = [], []
    for r0, rb in zip(res_h["P0_baseline"], res_h[best_name]):
        n_fold = len(r0["ids"])
        for _ in range(100):
            take = rng.choice(n_fold, size=min(298, n_fold), replace=False)
            s298_base.append(score_arrays(r0["ids"][take], r0["prio"][take], r0["y"][take])[0])
            s298_best.append(score_arrays(rb["ids"][take], rb["prio"][take], rb["y"][take])[0])
    d298 = np.array(s298_best) - np.array(s298_base)
    sub298 = {
        "best_policy": best_name,
        "base_mean": round(float(np.mean(s298_base)), 5),
        "best_mean": round(float(np.mean(s298_best)), 5),
        "delta_mean": round(float(d298.mean()), 5),
        "win_rate_splits": round(float((d298 > 0).mean()), 4),
    }
    print(f"\n=== 298-PAPER SUBSAMPLE CHECK (1500 splits): {best_name} vs P0_baseline ===")
    print(f"  P0={sub298['base_mean']:.4f} vs {best_name}={sub298['best_mean']:.4f} | d={sub298['delta_mean']:+.4f} | wins={sub298['win_rate_splits']*100:.1f}%")

    out_path = ROOT / "outputs" / "research" / "exp006_policy_audit.json"
    out_path.write_text(
        json.dumps({"hybq_auc": auc_h, "stackq_auc": auc_s, "hybq": summ_h, "stackq": summ_s, "subsample_298": sub298}, indent=2),
        encoding="utf-8",
    )
    print(f"Saved {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
