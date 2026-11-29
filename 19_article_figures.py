"""
=====================================================================
SCRIPT 19 — Manuscript figures
=====================================================================
Builds vector PDFs of manuscript figures from the cached CSV
outputs of scripts 02 and 10-17 (no model is refitted here), in the
compact single-column style of the article (0.55 textwidth):

  fig07.pdf  Dataset II RMSE / R2 summary          (02 summary_table.csv)
  fig08.pdf  Dataset II near/far R2 breakdown      (02 nearfar_table.csv)
  fig01.pdf  Comparison of the two field datasets  (16)
  fig10.pdf  Near/far threshold sensitivity        (14)
  fig18.pdf  Few-shot recalibration at new sites   (12)
  fig19.pdf  Bias-variance decomposition, Scen. B  (17)
  fig17.pdf  Bench height: ALE and importance      (13)

Output: outputs/Article_figures/
=====================================================================
"""
import os

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import extended_core as rc
from models import COLORS, MARKERS, MODEL_NAMES, dot_rows

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs", "Article_figures")
EXT = os.path.join(HERE, "outputs", "Extended")
D2 = os.path.join(HERE, "outputs", "Dataset_II")
W = 3.3                                      # single panel stack, 0.55 textwidth (as Fig. 3)
W2 = 3.9                                     # two-panel figures, 0.62 textwidth
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Nimbus Roman", "Times New Roman", "Times"],
    "mathtext.fontset": "stix", "font.size": 7.5, "axes.labelsize": 7.5,
    "axes.titlesize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 6.8, "pdf.fonttype": 42, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6})
DOTS = dict(label_fs=7, val_fs=6, title_fs=7.5, ms=3.75, title_box=False)   # = Fig. 3
GRID = dict(ls="--", lw=0.4, alpha=0.6)
NEAR, FAR = "#d62728", "#1f77b4"            # as in the Simpson figure
DS_COL = {"DI": "#ff7f0e", "DII": "#1f77b4"}


def save(fig, name):
    fig.savefig(f"{OUT}/{name}.pdf", bbox_inches="tight"); plt.close(fig)


def _title(e):
    return e.replace("RS |", "Random split —").replace("LOBO |", "LOBO —")


def _dots_finish(ax):
    ax.tick_params(axis="x", labelsize=7)


def fig07():
    t = pd.read_csv(f"{D2}/summary_table.csv")
    fig, axes = plt.subplots(1, 2, figsize=(W, 4.2))
    for k, (ax, met, xl) in enumerate(zip(axes, ["RMSE", "R2"],
                                          [r"RMSE $\log_{10}$(PVS)", r"$R^2$"])):
        groups = [(_title(e).replace("base+coords", "+coords"), g.set_index("model")[met].to_dict())
                  for e, g in t.groupby("experiment", sort=False)]
        dot_rows(ax, groups, show_ylabels=(k == 0), **DOTS)
        ax.set_xlabel(xl); _dots_finish(ax)
    plt.tight_layout(w_pad=0.4); save(fig, "fig07")


def fig08():
    t = pd.read_csv(f"{D2}/nearfar_table.csv")
    t = t[t.experiment.str.endswith("| base")]
    fig, axes = plt.subplots(1, 2, figsize=(W, 3.5))
    lab = {"Near SD<10": r"Near ($SD<10$)", "Far SD≥10": r"Far ($SD\geq10$)", "Full": "Full range"}
    for k, (ax, (e, g)) in enumerate(zip(axes, t.groupby("experiment", sort=False))):
        groups = [(lab.get(r, r), gg.set_index("model")["R2"].to_dict())
                  for r, gg in g.groupby("regime", sort=False)]
        dot_rows(ax, groups, show_ylabels=(k == 0), **DOTS)
        ax.set_title(_title(e), fontsize=7.5); ax.set_xlabel(r"$R^2$"); _dots_finish(ax)
    plt.tight_layout(w_pad=0.4); save(fig, "fig08")


def fig01():
    dss = {"DI": rc.load_dataset("DI"), "DII": rc.load_dataset("DII")}
    names = {"logD": r"$\log_{10} D$ (m)", "logQ": r"$\log_{10} Q_{\mathrm{delay}}$ (kg)",
             "logSD": r"$\log_{10} SD$ (m/kg$^{0.5}$)", "logPVS": r"$\log_{10}$ PVS (mm/s)"}
    logs = {k: dict(logD=np.log10(d["D"]), logQ=np.log10(d["Q"]),
                    logSD=np.log10(d["D"] / np.sqrt(d["Q"])), logPVS=d["y"]) for k, d in dss.items()}
    fig, axes = plt.subplots(2, 2, figsize=(W, 3.3))
    ttls = {"logD": "(a) Distance", "logQ": "(b) Charge per delay",
            "logSD": "(c) Scaled distance", "logPVS": "(d) Peak vector sum"}
    for ax, (v, xl) in zip(axes.ravel(), names.items()):
        ax.set_title(ttls[v])
        lo = min(logs["DI"][v].min(), logs["DII"][v].min())
        hi = max(logs["DI"][v].max(), logs["DII"][v].max())
        bins = np.linspace(lo, hi, 25)
        for n, lb in (("DI", "Dataset I"), ("DII", "Dataset II")):
            ax.hist(logs[n][v], bins=bins, alpha=0.6, color=DS_COL[n], density=True,
                    edgecolor="white", lw=0.3, label=lb)
        if v == "logSD":
            ax.axvline(np.log10(9.4), color="k", ls="--", lw=0.8, label=r"$SD_{\mathrm{crit}} = 9.4$")
        ax.set_xlabel(xl); ax.set_yticks([]); ax.grid(**GRID)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
    h, l = [], []
    for a in axes.ravel():
        for hh, ll in zip(*a.get_legend_handles_labels()):
            if ll not in l: h.append(hh); l.append(ll)
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.05))
    plt.tight_layout(h_pad=0.8, w_pad=0.8); save(fig, "fig01")


def fig10():
    g = pd.read_csv(f"{EXT}/sdcut_gamma.csv")
    pw = pd.read_csv(f"{EXT}/sdcut_piecewise.csv")
    bt = pd.read_csv(f"{EXT}/breakpoint_bootstrap.csv")
    fig, axes = plt.subplots(1, 2, figsize=(W2, 2.2))
    ax = axes[0]
    for reg, c, mk, dx in (("near", NEAR, "o", -0.12), ("far", FAR, "s", 0.12)):
        s = g[g.regime == reg]
        ax.errorbar(s.sd_cut + dx, s.gamma, yerr=1.96 * s.se, color=c, marker=mk, ms=3.5,
                    mec="k", mew=0.3, lw=0.9, capsize=2, label=f"{reg}-field $\\gamma$")
    glob = g[g.regime == "global"].gamma.iloc[0]
    ax.axhline(glob, color="k", lw=0.9, label=r"pooled $\gamma$")
    ax.axhline(0, color="0.5", lw=0.5, ls=":")
    ax.set_xlabel(r"$SD_{\mathrm{cut}}$ (m/kg$^{0.5}$)"); ax.set_ylabel(r"$\gamma$ (m$^{-1}$)")
    ax.set_ylim(-0.08, 0.16); ax.set_title(r"(a) Regime-resolved $\gamma$")
    ax = axes[1]
    col = "R2" if "R2" in pw.columns else pw.columns[-1]
    q = bt.iloc[:, -1] if bt.shape[1] > 1 else bt.iloc[:, 0]
    lo, hi = np.percentile(q, [2.5, 97.5])
    ax.axvspan(lo, hi, color="0.88", lw=0, label="breakpoint 95% CI")
    ax.plot(pw.sd_cut, pw[col], "o-", color="#1f77b4", ms=3.5, mec="k", mew=0.3, lw=1.0,
            label="piecewise empirical (LOBO)")
    ax.axvline(np.median(q), color="#d62728", ls="--", lw=1.0, label=r"$SD_{\mathrm{crit}}$")
    ax.set_xlabel(r"$SD_{\mathrm{cut}}$ (m/kg$^{0.5}$)"); ax.set_ylabel(r"LOBO $R^2$")
    ax.set_title("(b) Two-regime model")
    for a in axes:
        a.grid(**GRID); a.set_xticks([7, 8, 10, 12, 15])
    h, l = [], []
    for a in axes:
        hh, ll = a.get_legend_handles_labels(); h += hh; l += ll
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.17))
    plt.tight_layout(w_pad=1.0); save(fig, "fig10")


def fig18():
    fs = pd.read_csv(f"{EXT}/few_shot.csv")
    fs = fs[fs.dataset == "DI"]
    models = ["Empirical", "SVR", "XGBoost", "SVR+EDML", "XGBoost+EDML"]
    fig, axes = plt.subplots(1, 2, figsize=(W2, 2.3), sharey=True)
    for ax, feat, ttl in zip(axes, ("base", "base+LL"), ("(a) Dataset I — base", "(b) Dataset I — base+Lat/Lon")):
        d = fs[fs.features == feat]
        for m in models:
            s = d[(d.strategy == "offset") & (d.model == m)].sort_values("k")
            ax.plot(s.k, s.R2, marker=MARKERS[m], color=COLORS[m], ms=4, mec="k", mew=0.3,
                    lw=1.0, label=m)
            r = d[(d.strategy == "retrain") & (d.model == m)].sort_values("k")
            if len(r):
                r = pd.concat([s[s.k == 0], r])
                ax.plot(r.k, r.R2, ls=":", color=COLORS[m], lw=1.0)
        ax.set_title(ttl); ax.set_xlabel("local records $k$")
        ax.set_xticks([0, 1, 2, 3, 5]); ax.grid(**GRID)
        ax.set_ylim(-0.2, 1.0)
    axes[0].set_ylabel(r"$R^2$ on remaining records")
    h, l = axes[0].get_legend_handles_labels()
    h.append(plt.Line2D([], [], color="0.3", ls=":", lw=1.0)); l.append("retrain (plain learner)")
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.17))
    plt.tight_layout(w_pad=0.6); save(fig, "fig18")


def fig19():
    from matplotlib.patches import Patch
    t = pd.read_csv(f"{EXT}/bias_variance.csv")
    fig, axes = plt.subplots(1, 2, figsize=(W2, 2.5), sharey=True)
    for ax, reg, ttl in zip(axes, ("in-range", "extrapolation"),
                            ("(a) In range", "(b) Extrapolation")):
        s = t[t.regime == reg].set_index("model").loc[MODEL_NAMES]
        x = np.arange(len(s)); w = 0.4
        cols = [COLORS[m] for m in s.index]
        ax.bar(x - w / 2, s.bias2, w, color=cols, edgecolor="k", lw=0.4)
        ax.bar(x + w / 2, s.variance, w, color=cols, edgecolor="k", lw=0.4, alpha=0.45, hatch="////")
        ax.set_xticks(x); ax.set_xticklabels(s.index, rotation=50, ha="right", fontsize=6.8)
        ax.set_yscale("log"); ax.set_title(ttl)
        ax.grid(axis="y", **GRID)
    axes[0].set_ylabel(r"error component ($\log_{10}$ units$^2$)")
    h = [Patch(facecolor="0.55", edgecolor="k", lw=0.4, label="bias$^2$"),
         Patch(facecolor="0.55", edgecolor="k", lw=0.4, alpha=0.45, hatch="////", label="variance")]
    fig.legend(handles=h, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.06))
    plt.tight_layout(w_pad=0.6); save(fig, "fig19")


def fig17():
    from matplotlib.patches import Patch
    ale = pd.read_csv(f"{EXT}/H_ale.csv")
    ci = pd.read_csv(f"{EXT}/H_conditional_importance.csv")
    fig, axes = plt.subplots(1, 2, figsize=(W2, 2.9))
    ax = axes[0]
    keep = [m for m in MODEL_NAMES if m != "Empirical"]   # the anchor does not use H
    for m in keep:
        s = ale[ale.model == m]
        ax.plot(s.H, s.ALE, color=COLORS[m], marker=MARKERS[m], ms=3.5, mec="k", mew=0.3,
                lw=0.9, label=m)
    ax.axhline(0, color="0.5", lw=0.5)
    ax.set_xlabel("bench height $H$ (m)"); ax.set_ylabel(r"ALE of $H$ ($\log_{10}$ PVS)")
    ax.set_title("(a) Accumulated local effect"); ax.grid(**GRID)
    ax = axes[1]
    s = ci.set_index("model").loc[keep]
    x = np.arange(len(s)); w = 0.38
    ax.bar(x - w / 2, s.marginal, w, color="0.75", edgecolor="k", lw=0.4)
    ax.bar(x + w / 2, s.conditional, w, color=[COLORS[m] for m in s.index], edgecolor="k", lw=0.4)
    ax.set_xticks(x); ax.set_xticklabels(s.index, rotation=50, ha="right", fontsize=6.8)
    ax.set_ylabel(r"$\Delta$RMSE when $H$ is permuted"); ax.set_title("(b) Permutation importance")
    ax.set_ylim(0, s.marginal.max() * 1.12); ax.grid(axis="y", **GRID)
    hb = [Patch(facecolor="0.75", edgecolor="k", lw=0.4, label="marginal"),
          Patch(facecolor="w", edgecolor="k", lw=0.4, label="conditional (model colour)")]
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h + hb, l + [b.get_label() for b in hb], loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, -0.01), columnspacing=1.0, handlelength=1.6)
    plt.tight_layout(w_pad=0.8, rect=(0, 0.17, 1, 1)); save(fig, "fig17"); return
    plt.tight_layout(w_pad=0.8); save(fig, "fig17")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for f in (fig07, fig08, fig01, fig10, fig18, fig19, fig17):
        f(); print("ok", f.__name__, flush=True)
