"""
=====================================================================
SCRIPT 13 — Attribution cross-checks and physical consistency
=====================================================================
(a) Coordinate reliance by two lenses independent of SHAP:
      - grouped permutation importance on the random-split test set (the
        coordinate block is permuted jointly, as are the other features);
      - drop-column ablation under group-aware CV: the base vs +coordinate
        contrast of the main tables, extended to sub-blocks (Lat only /
        Lon only on Dataset I; source vs sensor coordinates on Dataset II).
(b) Bench height H on Dataset II: accumulated local effects (ALE,
      robust to correlated inputs, unlike PDP) and conditional permutation
      importance (H permuted within strata of log Q_delay x log D), versus
      the marginal permutation importance. Group 5-fold CV by blast.
(c) Physical consistency: for models fitted on the base features, the
      fraction of records whose prediction INCREASES with distance or
      DECREASES with charge per delay (finite differences of +/-10%), both
      in range and when distance is extrapolated beyond the sampled maximum.

Outputs (outputs/Extended/):
  perm_importance.csv, ablation_subblocks.csv,
  H_conditional_importance.csv, H_ale.csv, fig_H_ale.png,
  monotonicity.csv
=====================================================================
"""
import os
from types import SimpleNamespace as NS

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import GroupKFold

import extended_core as rc
from models import COLORS, MARKERS, RANDOM_STATE

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs", "Extended")
os.makedirs(OUT, exist_ok=True)
N_REP = 30
ML6 = [m for m in rc.BASE7 if m != "Empirical"]


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


# ---------------------------------------------------------------------
# (a) permutation importance (RS test set) and sub-block ablation
# ---------------------------------------------------------------------
def perm_importance(ds, fname, blocks):
    feat = ds["feats"][fname]
    df = ds["df"]
    (tr, te), = rc.rs_folds(ds)
    f = rc.fit_all(ds, feat, tr)
    rng = np.random.default_rng(RANDOM_STATE)
    rows = []
    for m, pred in f.items():
        A, E = df[feat.cols_ml].values[te], df[feat.cols_emp].values[te]
        ref = rmse(ds["y"][te], pred(A, E))
        tot = {}
        for bname, cols in blocks.items():
            inc = []
            for _ in range(N_REP):
                perm = rng.permutation(len(te))
                dp = df.iloc[te].copy()
                dp[cols] = dp[cols].values[perm]
                inc.append(rmse(ds["y"][te], pred(dp[feat.cols_ml].values,
                                                  dp[feat.cols_emp].values)) - ref)
            tot[bname] = float(np.mean(inc))
        s = sum(max(v, 0.0) for v in tot.values())
        for bname, v in tot.items():
            rows.append(dict(dataset=ds["name"], model=m, block=bname, dRMSE=v,
                             share=(max(v, 0.0) / s if s > 0 else np.nan)))
    return pd.DataFrame(rows)


def ablation_subblocks(ds, variants):
    """Group-aware CV R2 for the base set plus each coordinate sub-block."""
    rows = []
    folds = rc.group_folds(ds["groups"])
    base = ds["feats"]["base"]
    for vname, cols in variants.items():
        feat = NS(name=vname, cols_ml=base.cols_ml + cols, cols_emp=base.cols_emp + cols)
        print(f"[{ds['name']}] ablation {vname}", flush=True)
        te, p = rc.evaluate(ds, feat, folds, rc.BASE7)
        t = rc.score_table(ds, te, p, f"{ds['group_label']} | {vname}")
        t.insert(0, "dataset", ds["name"]); rows.append(t)
    return pd.concat(rows, ignore_index=True)


# ---------------------------------------------------------------------
# (b) bench height H: ALE and conditional permutation importance
# ---------------------------------------------------------------------
def ale_1d(pred, df, feat, col, edges):
    """First-order ALE of `col` (Apley & Zhu 2020), centred to zero mean."""
    x = df[col].values
    k = np.clip(np.digitize(x, edges[1:-1]), 0, len(edges) - 2)
    eff = np.zeros(len(edges) - 1)
    for j in range(len(edges) - 1):
        idx = np.where(k == j)[0]
        if len(idx) == 0:
            continue
        lo, hi = df.iloc[idx].copy(), df.iloc[idx].copy()
        lo[col], hi[col] = edges[j], edges[j + 1]
        eff[j] = np.mean(pred(hi[feat.cols_ml].values, hi[feat.cols_emp].values)
                         - pred(lo[feat.cols_ml].values, lo[feat.cols_emp].values))
    ale = np.concatenate([[0.0], np.cumsum(eff)])
    w = np.bincount(k, minlength=len(eff))
    centre = np.sum(((ale[:-1] + ale[1:]) / 2) * w) / w.sum()
    return ale - centre


def H_fold(ds, feat, tr, te, strata, seed):
    df = ds["df"]
    f = rc.fit_all(ds, feat, tr)
    rng = np.random.default_rng(seed)
    out = []
    for m, pred in f.items():
        dte = df.iloc[te]
        ref = rmse(ds["y"][te], pred(dte[feat.cols_ml].values, dte[feat.cols_emp].values))
        marg, cond = [], []
        for _ in range(N_REP):
            dm = dte.copy(); dm["H"] = dm["H"].values[rng.permutation(len(te))]
            marg.append(rmse(ds["y"][te], pred(dm[feat.cols_ml].values, dm[feat.cols_emp].values)) - ref)
            dc = dte.copy(); h = dc["H"].values.copy(); s = strata[te]
            for g in np.unique(s):
                ii = np.where(s == g)[0]; h[ii] = h[ii][rng.permutation(len(ii))]
            dc["H"] = h
            cond.append(rmse(ds["y"][te], pred(dc[feat.cols_ml].values, dc[feat.cols_emp].values)) - ref)
        out.append(dict(model=m, marginal=np.mean(marg), conditional=np.mean(cond)))
    return out, f


def bench_height(ds):
    feat, df = ds["feats"]["base"], ds["df"]
    qb = pd.qcut(df["logQret"], 3, labels=False, duplicates="drop").values
    db = pd.qcut(df["logDist"], 3, labels=False).values
    strata = qb * 3 + db
    folds = list(GroupKFold(5).split(df, groups=ds["groups"]))
    res = Parallel(n_jobs=5)(delayed(H_fold)(ds, feat, tr, te, strata, RANDOM_STATE + i)
                             for i, (tr, te) in enumerate(folds))
    imp = pd.DataFrame([r for fold, _ in res for r in fold]).groupby("model").mean()
    imp.to_csv(f"{OUT}/H_conditional_importance.csv")
    print(imp.round(4).to_string(), flush=True)

    # ALE on models fitted on all data
    f = rc.fit_all(ds, feat, np.arange(len(df)))
    edges = np.unique(np.quantile(df["H"], np.linspace(0, 1, 8)))
    rows = []
    for m, pred in f.items():
        a = ale_1d(pred, df, feat, "H", edges)
        rows += [dict(model=m, H=e, ALE=v) for e, v in zip(edges, a)]
    ale = pd.DataFrame(rows); ale.to_csv(f"{OUT}/H_ale.csv", index=False)
    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    for m in rc.BASE7:
        s = ale[ale.model == m]
        ax.plot(s["H"], s["ALE"], marker=MARKERS[m], color=COLORS[m], ms=5, lw=1.4, label=m)
    ax.axhline(0, color="0.4", lw=0.8)
    ax.set_xlabel("Bench height $H$ (m)"); ax.set_ylabel(r"ALE of $H$ on $\log_{10}$PVS")
    ax.legend(fontsize=7.5, ncol=2); ax.grid(ls="--", lw=0.5, alpha=0.6)
    plt.tight_layout(); plt.savefig(f"{OUT}/fig_H_ale.png", dpi=300); plt.close()


# ---------------------------------------------------------------------
# (c) physical consistency (monotonicity in D and Q)
# ---------------------------------------------------------------------
def monotonicity(ds, step=0.10):
    feat, df = ds["feats"]["base"], ds["df"]
    cD, cQ = rc.dq_cols(ds)
    f = rc.fit_all(ds, feat, np.arange(len(df)))
    dmax = df[cD].max()
    rows = []

    def P(pred, d):
        d = rc.rebuild_features(ds, d)
        return pred(d[feat.cols_ml].values, d[feat.cols_emp].values)

    for m, pred in f.items():
        for regime in ("in-range", "extrapolated"):
            d0 = df.copy()
            if regime == "extrapolated":        # map distances onto [1.05, 1.55] x sampled maximum
                dmin = df[cD].min()
                d0[cD] = dmax * (1.05 + 0.5 * (d0[cD] - dmin) / (dmax - dmin))
            p0 = P(pred, d0)
            dD = d0.copy(); dD[cD] *= (1 + step)
            dQ = d0.copy(); dQ[cQ] *= (1 + step)
            if ds["name"] == "DII":             # total charge scales with charge per delay
                dQ["Qtot"] *= (1 + step)
            vD = float(np.mean(P(pred, dD) > p0 + 1e-9))
            vQ = float(np.mean(P(pred, dQ) < p0 - 1e-9))
            rows.append(dict(dataset=ds["name"], model=m, regime=regime,
                             viol_D=vD, viol_Q=vQ))
    return pd.DataFrame(rows)


def main():
    DI, DII = rc.load_dataset("DI"), rc.load_dataset("DII")
    SC, SD = rc.load_synthetic_C(), rc.load_synthetic_D()

    pi = pd.concat([
        perm_importance(DI, "base+LL", {"distance/charge": ["logD", "logQ", "logSD"],
                                        "coordinates": ["Lat", "Lon"]}),
        perm_importance(DII, "base+coords", {
            "distance/charge": ["logQtot", "logQret", "logDist", "logSD", "Dist"],
            "blast design": ["H", "Phi", "N_furos"],
            "coordinates": ["Xd", "Yd", "Zd", "Xm", "Ym", "Zm"]}),
        perm_importance(SC, "base+coords", {"distance/charge": ["logD", "logQ", "logSD"],
                                            "coordinates": ["x_coord", "y_coord"]}),
        perm_importance(SD, "base+coords", {"distance/charge": ["logD", "logQ", "logSD"],
                                            "coordinates": ["xs", "ys"]}),
    ], ignore_index=True)
    pi.to_csv(f"{OUT}/perm_importance.csv", index=False)
    print(pi[pi.block == "coordinates"].pivot(index="model", columns="dataset",
          values="share").round(3).to_string(), flush=True)

    ab = pd.concat([
        ablation_subblocks(DI, {"+Lat": ["Lat"], "+Lon": ["Lon"]}),
        ablation_subblocks(DII, {"+source": ["Xd", "Yd", "Zd"], "+sensor": ["Xm", "Ym", "Zm"]}),
    ], ignore_index=True)
    ab.to_csv(f"{OUT}/ablation_subblocks.csv", index=False)

    bench_height(DII)

    mono = pd.concat([monotonicity(DI), monotonicity(DII)], ignore_index=True)
    mono.to_csv(f"{OUT}/monotonicity.csv", index=False)
    print(mono.round(3).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
