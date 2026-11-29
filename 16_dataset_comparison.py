"""
=====================================================================
SCRIPT 16 — Comparison of the two field datasets
=====================================================================
(a) Side-by-side summary of the common variables (D, Q per delay, SD, PVS)
    and of the data structure (groups, records per group, dynamic range).
(b) Heterogeneity of the empirical residual: share of the residual variance
    that lies BETWEEN groups (intraclass correlation, one-way random-effects
    ANOVA estimator), the between-group SD of the offsets, and the
    within-group residual SD; i.e. how much of the misfit is site/blast-level.
(c) Distribution overlap: two-sample KS statistics between the datasets.
(d) Figure: distributions of log D, log Q, log SD and log PVS for both.

Outputs (outputs/Extended/): dataset_comparison.csv, heterogeneity.csv,
                             fig_dataset_comparison.png
=====================================================================
"""
import os

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LinearRegression

import extended_core as rc
from models import empirical_ols

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs", "Extended")
os.makedirs(OUT, exist_ok=True)


def icc(resid, groups):
    """One-way random-effects ICC(1) for unbalanced groups."""
    df = pd.DataFrame({"r": resid, "g": groups})
    k = df.groupby("g").size(); G, N = len(k), len(df)
    gm = df.groupby("g")["r"].mean(); mu = df["r"].mean()
    msb = (k * (gm - mu) ** 2).sum() / (G - 1)
    msw = ((df["r"] - df["g"].map(gm)) ** 2).sum() / (N - G)
    n0 = (N - (k ** 2).sum() / N) / (G - 1)
    s2b = max((msb - msw) / n0, 0.0)
    return s2b / (s2b + msw), np.sqrt(s2b), np.sqrt(msw)


def main():
    dss = [rc.load_dataset("DI"), rc.load_dataset("DII")]
    lab = {"DI": "Dataset I", "DII": "Dataset II"}
    rows, het, logs = [], [], {}
    for ds in dss:
        D, Q, P = ds["D"], ds["Q"], 10 ** ds["y"]
        SD = D / np.sqrt(Q)
        logs[ds["name"]] = dict(logD=np.log10(D), logQ=np.log10(Q),
                                logSD=np.log10(SD), logPVS=ds["y"])
        for v, x in (("D (m)", D), ("Q per delay (kg)", Q), ("SD (m/kg^0.5)", SD), ("PVS (mm/s)", P)):
            rows.append(dict(dataset=lab[ds["name"]], variable=v, min=x.min(), median=np.median(x),
                             max=x.max(), range_ratio=x.max() / x.min(), CV=np.std(x) / np.mean(x),
                             skew_log=stats.skew(np.log10(x))))
        g = pd.Series(ds["groups"]).value_counts()
        rows.append(dict(dataset=lab[ds["name"]], variable="structure",
                         min=g.min(), median=g.median(), max=g.max(),
                         range_ratio=len(g), CV=np.nan, skew_log=np.nan))
        # residual of the base empirical model fitted on all data
        f = ds["feats"]["base"]
        X = ds["df"][f.cols_emp].values
        r = ds["y"] - empirical_ols(f.cols_emp).fit(X, ds["y"]).predict(X)
        ic, sb, sw = icc(r, ds["groups"])
        het.append(dict(dataset=lab[ds["name"]], grouping={"DI": "quarry", "DII": "blast"}[ds["name"]],
                        n_groups=len(g), resid_sd=np.std(r, ddof=4), ICC=ic,
                        between_sd=sb, within_sd=sw,
                        near_field_share=float(np.mean(SD < 10))))
    comp = pd.DataFrame(rows)
    comp.to_csv(f"{OUT}/dataset_comparison.csv", index=False)
    het = pd.DataFrame(het)
    for v in ("logD", "logQ", "logSD", "logPVS"):
        ks = stats.ks_2samp(logs["DI"][v], logs["DII"][v])
        het[f"KS_{v}"] = ks.statistic
    het.to_csv(f"{OUT}/heterogeneity.csv", index=False)
    print(comp.round(3).to_string(index=False)); print(het.round(3).T.to_string(), flush=True)

    fig, axes = plt.subplots(1, 4, figsize=(11, 2.8))
    names = {"logD": r"$\log_{10} D$ (m)", "logQ": r"$\log_{10} Q$ (kg)",
             "logSD": r"$\log_{10} SD$", "logPVS": r"$\log_{10}$ PVS (mm/s)"}
    for ax, (v, xl) in zip(axes, names.items()):
        bins = np.linspace(min(logs["DI"][v].min(), logs["DII"][v].min()),
                           max(logs["DI"][v].max(), logs["DII"][v].max()), 25)
        for n, c in (("DI", "#ff7f0e"), ("DII", "#1f77b4")):
            ax.hist(logs[n][v], bins=bins, alpha=0.55, color=c, density=True, label=lab[n])
        if v == "logSD":
            ax.axvline(np.log10(10), color="k", ls="--", lw=1)
        ax.set_xlabel(xl); ax.grid(ls="--", lw=0.4, alpha=0.6)
    axes[0].set_ylabel("density"); axes[0].legend(fontsize=8)
    plt.tight_layout(); plt.savefig(f"{OUT}/fig_dataset_comparison.png", dpi=300); plt.close()


if __name__ == "__main__":
    main()
