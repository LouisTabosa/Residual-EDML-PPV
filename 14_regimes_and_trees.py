"""
=====================================================================
SCRIPT 14 — Near/far threshold sensitivity and the
            LOSO behaviour of the tree ensemble
=====================================================================
Requires the prediction caches written by 10_extended_benchmark.py.

(a) Threshold sensitivity on Dataset II, for SD_cut in {7, 8, 9.4, 10, 12, 15}:
      - near / far / global attenuation coefficient gamma (unrestricted OLS,
        as in the Simpson diagnostic), with SE and p;
      - near / far LOBO R2 of every model (from the cached predictions);
      - LOBO R2 of the two-regime piecewise power law at each cut.
    plus a bootstrap (B = 1000, resampling blasts) of the breakpoint SD_crit.
(b) Tree ensemble under LOSO with coordinates (Dataset I): decomposition of
    the pooled MSE into a between-site (offset) part and a within-site part,
    the within-site spread of the predictions relative to the observations,
    the within-site correlation with the observations, and whether the
    held-out quarry lies outside the training coordinate range.

Outputs (outputs/Extended/):
  sdcut_gamma.csv, sdcut_nearfar_r2.csv, sdcut_piecewise.csv,
  breakpoint_bootstrap.csv, loso_decomposition_DI.csv, fig_sdcut.png
=====================================================================
"""
import os
import pickle

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import r2_score

import extended_core as rc
from models import RANDOM_STATE, COLORS, MARKERS

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs", "Extended")
os.makedirs(OUT, exist_ok=True)
CUTS = (7.0, 8.0, 9.4, 10.0, 12.0, 15.0)


def gamma_fit(lnPVS, lnQ, lnD, D):
    X = np.column_stack([np.ones(len(D)), lnQ, lnD, D])
    XtXi = np.linalg.inv(X.T @ X); b = XtXi @ X.T @ lnPVS
    r = lnPVS - X @ b; dof = len(D) - 4
    se = np.sqrt(np.diag(r @ r / dof * XtXi))
    return -b[3], se[3], 2 * stats.t.sf(abs(b[3] / se[3]), dof)


def breakpoint(logSD, logPVS):
    cand = np.linspace(np.percentile(logSD, 15), np.percentile(logSD, 85), 200)
    best, bsd = -np.inf, np.nan
    for c in cand:
        L, Rr = logSD <= c, logSD > c
        if L.sum() < 15 or Rr.sum() < 15:
            continue
        p = np.empty_like(logPVS)
        for m in (L, Rr):
            s = stats.linregress(logSD[m], logPVS[m]); p[m] = s.intercept + s.slope * logSD[m]
        r2 = r2_score(logPVS, p)
        if r2 > best:
            best, bsd = r2, 10 ** c
    return bsd


def threshold_sensitivity(ds, cache):
    df = ds["df"]
    SD = df["SD"].values
    g_rows, nf_rows, pw_rows = [], [], []
    te, preds = cache["LOBO | base"]
    y = ds["y"][te]; sd_te = SD[te]
    for cut in CUTS:
        near = SD < cut
        for reg, m in (("global", np.ones(len(df), bool)), ("near", near), ("far", ~near)):
            g, se, p = gamma_fit(df["lnPVS"].values[m], df["lnQ"].values[m],
                                 df["lnD"].values[m], df["Dist"].values[m])
            g_rows.append(dict(sd_cut=cut, regime=reg, n=int(m.sum()), gamma=g, se=se, p=p))
        for reg, m in (("near", sd_te < cut), ("far", sd_te >= cut)):
            for mod, pr in preds.items():
                nf_rows.append(dict(sd_cut=cut, regime=reg, n=int(m.sum()), model=mod,
                                    R2=r2_score(y[m], pr["y_pred"][m])))
        tpw, ppw = rc.evaluate(ds, ds["feats"]["base"], rc.group_folds(ds["groups"]),
                               ["Piecewise"], sd_cut=cut)
        pw_rows.append(dict(sd_cut=cut, R2=r2_score(ds["y"][tpw], ppw["Piecewise"]["y_pred"])))
    g, nf, pw = pd.DataFrame(g_rows), pd.DataFrame(nf_rows), pd.DataFrame(pw_rows)
    g.to_csv(f"{OUT}/sdcut_gamma.csv", index=False)
    nf.to_csv(f"{OUT}/sdcut_nearfar_r2.csv", index=False)
    pw.to_csv(f"{OUT}/sdcut_piecewise.csv", index=False)
    print(g.pivot(index="sd_cut", columns="regime", values="gamma").round(4).to_string())
    print(pw.round(3).to_string(index=False), flush=True)

    # bootstrap of the breakpoint, resampling whole blasts
    rng = np.random.default_rng(RANDOM_STATE)
    logSD, logPVS = np.log10(SD), ds["y"]
    blasts = np.unique(ds["groups"]); idx_by = {b: np.where(ds["groups"] == b)[0] for b in blasts}
    bs = []
    for _ in range(1000):
        ii = np.concatenate([idx_by[b] for b in rng.choice(blasts, len(blasts))])
        bs.append(breakpoint(logSD[ii], logPVS[ii]))
    bs = np.array(bs)
    pd.DataFrame({"SD_crit": bs}).to_csv(f"{OUT}/breakpoint_bootstrap.csv", index=False)
    print(f"breakpoint: point={breakpoint(logSD, logPVS):.2f}  boot median={np.nanmedian(bs):.2f} "
          f"95% CI=[{np.nanpercentile(bs, 2.5):.2f}, {np.nanpercentile(bs, 97.5):.2f}]", flush=True)

    # figure: gamma by regime and near/far R2 of selected models vs cut
    fig, ax = plt.subplots(1, 2, figsize=(8.6, 3.6))
    for reg, c in (("global", "k"), ("near", "#d62728"), ("far", "#1f77b4")):
        s = g[g.regime == reg]
        ax[0].errorbar(s.sd_cut, s.gamma, yerr=1.96 * s.se, marker="o", color=c, capsize=3, label=reg)
    ax[0].axhline(0, color="0.5", lw=0.8); ax[0].set_xlabel(r"$SD_{\mathrm{cut}}$ (m/kg$^{0.5}$)")
    ax[0].set_ylabel(r"$\gamma$ (m$^{-1}$, 95% CI)"); ax[0].set_yscale("symlog", linthresh=1e-3)
    ax[0].legend(fontsize=8); ax[0].grid(ls="--", lw=0.5, alpha=0.6)
    for mod in ("Empirical", "SVR+EDML", "XGBoost"):
        for reg, ls in (("near", "-"), ("far", "--")):
            s = nf[(nf.model == mod) & (nf.regime == reg)]
            ax[1].plot(s.sd_cut, s.R2, ls=ls, marker=MARKERS[mod], color=COLORS[mod],
                       label=f"{mod} ({reg})")
    ax[1].set_xlabel(r"$SD_{\mathrm{cut}}$ (m/kg$^{0.5}$)"); ax[1].set_ylabel("LOBO $R^2$")
    ax[1].legend(fontsize=7); ax[1].grid(ls="--", lw=0.5, alpha=0.6)
    plt.tight_layout(); plt.savefig(f"{OUT}/fig_sdcut.png", dpi=300); plt.close()


def loso_decomposition(ds, cache):
    df = ds["df"]
    rows = []
    for cond in ("LOSO | base", "LOSO | base+LL"):
        te, preds = cache[cond]
        y, site = ds["y"][te], ds["groups"][te]
        for mod, pr in preds.items():
            if mod not in rc.BASE7:
                continue
            p = pr["y_pred"]; e = y - p
            between = within = 0.0; spread, corr = [], []
            for s in np.unique(site):
                m = site == s
                between += m.sum() * e[m].mean() ** 2
                within += ((e[m] - e[m].mean()) ** 2).sum()
                spread.append(np.std(p[m]) / np.std(y[m]))
                corr.append(np.corrcoef(p[m], y[m])[0, 1])
            n = len(y)
            rows.append(dict(condition=cond, model=mod, MSE=np.mean(e ** 2),
                             MSE_between=between / n, MSE_within=within / n,
                             pred_spread_ratio=np.median(spread),
                             within_site_corr=np.median(corr),
                             R2=r2_score(y, p)))
    out = pd.DataFrame(rows)
    # is each held-out quarry outside the training range of Lat or Lon?
    q = df.groupby("Quarry")[["Lat", "Lon"]].first()
    ext = {s: bool((q.loc[s] < q.drop(s).min()).any() or (q.loc[s] > q.drop(s).max()).any())
           for s in q.index}
    out.attrs["outside_hull"] = ext
    out.to_csv(f"{OUT}/loso_decomposition_DI.csv", index=False)
    pd.Series(ext, name="outside_training_range").to_csv(f"{OUT}/loso_outside_range_DI.csv")
    print(out.round(4).to_string(index=False))
    print("held-out quarry outside training Lat/Lon range:", sum(ext.values()), "of", len(ext), flush=True)


def main():
    with open(f"{OUT}/preds_DII.pkl", "rb") as fh:
        c2 = pickle.load(fh)
    with open(f"{OUT}/preds_DI.pkl", "rb") as fh:
        c1 = pickle.load(fh)
    threshold_sensitivity(rc.load_dataset("DII"), c2)
    loso_decomposition(rc.load_dataset("DI"), c1)


if __name__ == "__main__":
    main()
