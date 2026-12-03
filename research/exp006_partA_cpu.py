"""Part A (EXP-006): Local CPU evaluation of NestedStack(C=0.05), embed_q10, and DBLP proceedings features.

    .venv-gpu\\Scripts\\python.exe -m research.exp006_partA_cpu

Evaluates paired against BOTH EXP-004 and EXP-005 across seed 0, seeds 1-2, and all 15 folds.
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score

from research.ens_compare import compare, exp004, restrict
from research.exp005_ensemble import (
    PROMOTED_CTX,
    _prob,
    build_compact_q10,
    load_ctx_15f,
    nested_q10_residual,
)
from research.finetune_cv import OUT, logit
from src.data import ROOT, load_all, title_key
from src.validation import SEEDS, folds, scored_mask


def build_dblp_features(index: pd.Index) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Strictly in-fold DBLP proceedings features aligned to `index`, plus test static lookup."""
    tr, te = load_all(check=False)
    p1 = pd.read_csv(ROOT / "leader_csv_file" / "proceedings.csv")
    p2 = pd.read_csv(ROOT / "leader_csv_file" / "proceedings_contents.csv")

    proc_ids = set(p1["id"].astype(int).tolist())
    vol_to_series = p1.dropna(subset=["volume_key", "event_series"]).drop_duplicates("volume_key").set_index("volume_key")["event_series"].to_dict()

    p2["tkey"] = p2["title"].fillna("").map(title_key)
    p2_dedup = p2.drop_duplicates("tkey").set_index("tkey")
    tkey_to_vol = p2_dedup["volume_key"].to_dict()
    tkey_to_topics = p2_dedup["topic_keys"].fillna("").to_dict()

    # Frequent topic tokens (>= 20 papers across train+test)
    all_df = pd.concat([tr[["id", "venue", "year", "title"]], te[["id", "venue", "year", "title"]]], ignore_index=True)
    topic_counts: dict[str, int] = {}
    for t in all_df["title"]:
        tk = title_key(t)
        for tok in set(str(tkey_to_topics.get(tk, "")).split("|")):
            if tok:
                topic_counts[tok] = topic_counts.get(tok, 0) + 1
    top_topics = sorted([k for k, c in topic_counts.items() if c >= 20])

    def _static_meta(df_in: pd.DataFrame) -> pd.DataFrame:
        tks = df_in["title"].map(title_key)
        vols = [tkey_to_vol.get(tk, "") for tk in tks]
        sers = [vol_to_series.get(v, "") for v in vols]
        res = pd.DataFrame({
            "id": df_in["id"].to_numpy(int),
            "is_proc_record": df_in["id"].isin(proc_ids).astype(float).to_numpy(),
            "in_proc_contents": tks.isin(p2_dedup.index).astype(float).to_numpy(),
            "dblp_vol": vols,
            "dblp_ser": sers,
        })
        for tp in top_topics:
            res[f"topic_{tp}"] = [float(tp in str(tkey_to_topics.get(tk, "")).split("|")) for tk in tks]
        return res

    tr_s = _static_meta(tr)
    te_s = _static_meta(te)
    tr_s_by_id = tr_s.set_index("id")

    rows = []
    for s in SEEDS:
        for k, (ia, iv) in enumerate(folds(tr, s)):
            f_df, v_df = tr.iloc[ia], tr.iloc[iv]
            v_df = v_df[scored_mask(v_df)]

            f_yb = (f_df["label"] > 1).to_numpy(float)
            f_g = (f_df["label"].to_numpy() - 1) / 4.0
            f_v = f_df["venue"].to_numpy()
            f_vy = (f_df["venue"] + "_" + f_df["year"].astype(str)).to_numpy()
            f_meta = tr_s_by_id.loc[f_df["id"].to_numpy(int)]
            f_vol = f_meta["dblp_vol"].to_numpy()
            f_ser = f_meta["dblp_ser"].to_numpy()

            gb, gg = float(f_yb.mean()), float(f_g.mean())
            vb = {v: float(f_yb[f_v == v].mean()) for v in set(f_v)}
            vg = {v: float(f_g[f_v == v].mean()) for v in set(f_v)}

            vy_sb, vy_sg, vy_n = {}, {}, {}
            for vy, yb, g in zip(f_vy, f_yb, f_g):
                vy_sb[vy] = vy_sb.get(vy, 0.0) + yb
                vy_sg[vy] = vy_sg.get(vy, 0.0) + g
                vy_n[vy] = vy_n.get(vy, 0) + 1

            vol_sb, vol_sg, vol_n = {}, {}, {}
            for vol, yb, g in zip(f_vol, f_yb, f_g):
                if not vol:
                    continue
                vol_sb[vol] = vol_sb.get(vol, 0.0) + yb
                vol_sg[vol] = vol_sg.get(vol, 0.0) + g
                vol_n[vol] = vol_n.get(vol, 0) + 1

            ser_sb, ser_sg, ser_n = {}, {}, {}
            for ser, yb, g in zip(f_ser, f_yb, f_g):
                if not ser:
                    continue
                ser_sb[ser] = ser_sb.get(ser, 0.0) + yb
                ser_sg[ser] = ser_sg.get(ser, 0.0) + g
                ser_n[ser] = ser_n.get(ser, 0) + 1

            v_meta = tr_s_by_id.loc[v_df["id"].to_numpy(int)]
            for r, (_, vm) in zip(v_df.itertuples(), v_meta.iterrows()):
                vy = f"{r.venue}_{r.year}"
                vb0, vg0 = vb.get(r.venue, gb), vg.get(r.venue, gg)
                yn = vy_n.get(vy, 0)
                vyb = (vy_sb.get(vy, 0.0) + 5.0 * vb0) / (yn + 5.0)
                vyg = (vy_sg.get(vy, 0.0) + 5.0 * vg0) / (yn + 5.0)

                vol = vm["dblp_vol"]
                vn = vol_n.get(vol, 0) if vol else 0
                dblp_vol_b = (vol_sb.get(vol, 0.0) + 4.0 * vyb) / (vn + 4.0) if vol else vyb
                dblp_vol_g = (vol_sg.get(vol, 0.0) + 4.0 * vyg) / (vn + 4.0) if vol else vyg

                ser = vm["dblp_ser"]
                sn = ser_n.get(ser, 0) if ser else 0
                dblp_ser_b = (ser_sb.get(ser, 0.0) + 4.0 * vyb) / (sn + 4.0) if ser else vyb
                dblp_ser_g = (ser_sg.get(ser, 0.0) + 4.0 * vyg) / (sn + 4.0) if ser else vyg

                rec = {
                    "seed": s,
                    "fold": k,
                    "id": int(r.id),
                    "is_proc_record": float(vm["is_proc_record"]),
                    "in_proc_contents": float(vm["in_proc_contents"]),
                    "dblp_vol_b": dblp_vol_b,
                    "dblp_vol_g": dblp_vol_g,
                    "dblp_ser_b": dblp_ser_b,
                    "dblp_ser_g": dblp_ser_g,
                }
                for tp in top_topics:
                    rec[f"topic_{tp}"] = float(vm[f"topic_{tp}"])
                rows.append(rec)

    dblp_oof = pd.DataFrame(rows).set_index(["seed", "fold", "id"]).sort_index().loc[index]
    return dblp_oof, te_s


def nested_residual(X_df: pd.DataFrame, y: np.ndarray, idx_df: pd.DataFrame, C: float = 0.05, alpha: float = 100.0):
    X = X_df.to_numpy(float)
    yb = (y > 1).astype(int)
    yg = (y - 1) / 4.0
    z_out = np.zeros(len(X))
    g_out = np.zeros(len(X))
    for s in SEEDS:
        ms = idx_df["seed"].to_numpy() == s
        for k in range(5):
            mv = ms & (idx_df["fold"].to_numpy() == k)
            mt = ms & (~mv)
            mu, sd = X[mt].mean(0), X[mt].std(0) + 1e-9
            Xtr, Xva = (X[mt] - mu) / sd, (X[mv] - mu) / sd
            clf = LogisticRegression(C=C, max_iter=1000).fit(Xtr, yb[mt])
            reg = Ridge(alpha=alpha).fit(Xtr, yg[mt])
            z_out[mv] = logit(np.clip(clf.predict_proba(Xva)[:, 1], 1e-6, 1.0 - 1e-6)) - logit(yb[mt].mean())
            g_out[mv] = reg.predict(Xva) - yg[mt].mean()
    return z_out, g_out


def nested_stack(X_meta: np.ndarray, y: np.ndarray, idx_df: pd.DataFrame, C: float = 0.05, alpha: float = 200.0):
    yb = (y > 1).astype(int)
    yg = (y - 1) / 4.0
    pb_out = np.zeros(len(X_meta))
    eg_out = np.zeros(len(X_meta))
    for s in SEEDS:
        ms = idx_df["seed"].to_numpy() == s
        for k in range(5):
            mv = ms & (idx_df["fold"].to_numpy() == k)
            mt = ms & (~mv)
            mu, sd = X_meta[mt].mean(0), X_meta[mt].std(0) + 1e-9
            Xtr, Xva = (X_meta[mt] - mu) / sd, (X_meta[mv] - mu) / sd
            pb_out[mv] = LogisticRegression(C=C, max_iter=1000).fit(Xtr, yb[mt]).predict_proba(Xva)[:, 1]
            eg_out[mv] = Ridge(alpha=alpha).fit(Xtr, yg[mt]).predict(Xva)
    return logit(np.clip(pb_out, 1e-6, 1.0 - 1e-6)), eg_out


def main():
    t0 = time.time()
    _, E4 = exp004()
    idx = E4.index
    idx_df = idx.to_frame(index=False)
    y = E4.label.to_numpy()

    ctx = {enc: load_ctx_15f(enc, idx) for enc in PROMOTED_CTX}
    eq10 = pd.read_pickle(OUT / "exp005_embed_q10_oof.pkl").loc[idx]
    lgb = pd.read_pickle(OUT / "exp005_tab_lgbm_oof.pkl").loc[idx]
    xgb = pd.read_pickle(OUT / "exp005_tab_xgb_oof.pkl").loc[idx]
    hgb = pd.read_pickle(OUT / "exp005_tab_hgb_oof.pkl").loc[idx]

    q10_df = build_compact_q10(idx)
    z_q10, g_q10 = nested_q10_residual(q10_df, y, idx_df)
    dblp_df, te_dblp = build_dblp_features(idx)

    z_e4 = logit(E4.pb.to_numpy())
    g_e4 = E4.eg.to_numpy()
    z_ctx = np.mean([logit(ctx[e].pb.to_numpy()) for e in PROMOTED_CTX], axis=0)
    g_ctx = np.mean([ctx[e].eg.to_numpy() for e in PROMOTED_CTX], axis=0)
    z_eq10 = logit(np.clip(eq10.pb.to_numpy(), 1e-6, 1.0 - 1e-6))
    g_eq10 = eq10.eg.to_numpy()
    z_gbdt = np.mean([logit(np.clip(x.pb.to_numpy(), 1e-6, 1.0 - 1e-6)) for x in (lgb, xgb, hgb)], axis=0)
    g_gbdt = np.mean([x.eg.to_numpy() for x in (lgb, xgb, hgb)], axis=0)

    # EXP-005 baseline OOF
    E5 = E4.copy()
    E5["pb"] = _prob(0.5 * z_e4 + 0.5 * z_ctx + 0.35 * z_q10)
    E5["eg"] = 0.5 * g_e4 + 0.5 * g_ctx + 0.40 * g_q10

    # 1. Spot-check proceedings.csv on EXP-005 Test predictions and OOF
    sub5 = pd.read_csv(ROOT / "submissions" / "exp005_v1.csv").set_index("id")["priority"]
    proc_test = te_dblp[te_dblp["is_proc_record"] > 0].copy()
    proc_test["p5"] = proc_test["id"].map(sub5)
    print(f"=== 1. PROCEEDINGS.CSV SPOT-CHECK ===")
    print(f"Test proceedings.csv (12 rows): selected in exp005_v1 = {(proc_test['p5'] > 0).sum()}/12, values: {proc_test['p5'].round(3).tolist()}")
    e5_proc_oof = E5[dblp_df["is_proc_record"] > 0]
    print(f"Train OOF proceedings.csv (non-iclp): n={len(e5_proc_oof)}, pb>=0.55 count={(e5_proc_oof['pb'] >= 0.55).sum()}/{len(e5_proc_oof)}")

    print("\n=== 2. STANDALONE AUC & SPEARMAN OF DBLP FEATURES ===")
    for col in ["is_proc_record", "in_proc_contents", "dblp_vol_b", "dblp_vol_g", "dblp_ser_b", "dblp_ser_g"]:
        print(f"  {col:18s}: AUC={roc_auc_score(y > 1, dblp_df[col]):.4f}, rho={spearmanr(y, dblp_df[col])[0]:+.4f}")

    # Build NestedStack (original vs +DBLP) and Q10+DBLP residual
    X_meta_base = np.column_stack([
        z_e4, logit(ctx["specter2"].pb.to_numpy()), logit(ctx["roberta_base"].pb.to_numpy()),
        z_eq10, z_gbdt, g_e4, g_ctx, g_eq10, g_gbdt, q10_df.to_numpy(float),
    ])
    z_st, g_st = nested_stack(X_meta_base, y, idx_df, C=0.05, alpha=200.0)

    dblp_core_cols = ["is_proc_record", "in_proc_contents", "dblp_vol_b", "dblp_vol_g", "dblp_ser_b", "dblp_ser_g"]
    X_meta_dblp = np.hstack([X_meta_base, dblp_df[dblp_core_cols].to_numpy(float)])
    z_st_dblp, g_st_dblp = nested_stack(X_meta_dblp, y, idx_df, C=0.05, alpha=200.0)

    q10_dblp_df = pd.concat([q10_df, dblp_df[dblp_core_cols]], axis=1)
    z_q10_dblp, g_q10_dblp = nested_residual(q10_dblp_df, y, idx_df, C=0.05, alpha=100.0)

    z_e5 = logit(E5.pb.to_numpy())
    g_e5 = E5.eg.to_numpy()

    cands: dict[str, pd.DataFrame] = {}

    def add_c(name: str, z: np.ndarray, g: np.ndarray):
        c = E4.copy()
        c["pb"] = _prob(z)
        c["eg"] = g
        cands[name] = c

    add_c("EXP-005 (ref)", z_e5, g_e5)

    # Rule: is_proc_record -> pb=0
    c_rule = E5.copy()
    c_rule.loc[dblp_df["is_proc_record"] > 0, "pb"] = 0.0
    cands["EXP-005 + is_proc_record=0"] = c_rule

    # Blend EXP-005 with NestedStack(C=0.05)
    for ws in (0.25, 0.50, 0.75, 1.0):
        add_c(f"E5 + {ws:.2f}*Stack", (1.0 - ws) * z_e5 + ws * z_st, (1.0 - ws) * g_e5 + ws * g_st)

    # Blend EXP-005 + NestedStack + embed_q10
    for weq in (0.10, 0.15):
        add_c(f"E5 + {weq:.2f}*eq10", (1.0 - weq) * z_e5 + weq * z_eq10, (1.0 - weq) * g_e5 + weq * g_eq10)
        add_c(
            f"0.45*E5 + 0.45*Stack + {weq:.2f}*eq10" if weq == 0.10 else f"0.425*E5 + 0.425*Stack + {weq:.2f}*eq10",
            (0.5 - 0.5 * weq) * z_e5 + (0.5 - 0.5 * weq) * z_st + weq * z_eq10,
            (0.5 - 0.5 * weq) * g_e5 + (0.5 - 0.5 * weq) * g_st + weq * g_eq10,
        )

    # DBLP ablations
    add_c("0.5E4+0.5ctx + 0.35*(q10+DBLP)", 0.5 * z_e4 + 0.5 * z_ctx + 0.35 * z_q10_dblp, 0.5 * g_e4 + 0.5 * g_ctx + 0.40 * g_q10_dblp)
    add_c("Stack+DBLP (standalone)", z_st_dblp, g_st_dblp)
    add_c("0.5*E5 + 0.5*(Stack+DBLP)", 0.5 * z_e5 + 0.5 * z_st_dblp, 0.5 * g_e5 + 0.5 * g_st_dblp)
    add_c("0.45*E5 + 0.45*(Stack+DBLP) + 0.10*eq10", 0.45 * z_e5 + 0.45 * z_st_dblp + 0.10 * z_eq10, 0.45 * g_e5 + 0.45 * g_st_dblp + 0.10 * g_eq10)

    summary = {}
    for ref_name, ref_df in (("VS EXP-004", E4), ("VS EXP-005", E5)):
        summary[ref_name] = {}
        for part, seeds in (("seed0", [0]), ("seeds12", [1, 2]), ("all_15f", [0, 1, 2])):
            print(f"\n=== {ref_name} | {part} ===", flush=True)
            rb = restrict(ref_df, seeds)
            summary[ref_name][part] = {name: compare(name, restrict(c, seeds), rb) for name, c in cands.items()}

    (OUT / "exp006_partA_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nPart A finished in {time.time() - t0:.1f}s -> outputs/research/exp006_partA_summary.json")


if __name__ == "__main__":
    main()
