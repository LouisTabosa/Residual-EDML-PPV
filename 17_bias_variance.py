"""
=====================================================================
SCRIPT 17 — Empirical bias-variance decomposition
=====================================================================
Supports the theoretical argument of Section 2.4 under known ground truth.
For Scenario B (anelastic term present, empirical baseline mis-specified),
B = 30 independent training samples are drawn from the generator; every
model is tuned and fitted on each, and predicts a FIXED test grid, either
in range (D < median of the support) or out of range (D >= median, the
near->far extrapolation of the manuscript). At each test point, with the
noise-free truth f(x):

   E[(y - yhat)^2] = sigma^2 + (E[yhat] - f)^2 + Var(yhat)
                     noise     bias^2             variance

Averages over the test points are reported per model and regime.
Outputs (outputs/Extended/): bias_variance.csv, fig_bias_variance.png
=====================================================================
"""
import os

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import extended_core as rc
from models import COLORS, RANDOM_STATE

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs", "Extended")
os.makedirs(OUT, exist_ok=True)
SY = rc.SY
B = 30
N_TRAIN = 700


def truth(D, Q):
    return (np.log10(SY.C_TRUE) + SY.A_TRUE * np.log10(Q) - SY.B_TRUE * np.log10(D)
            - SY.GAMMA_TRUE / np.log(10.0) * D)


def design(D, Q):
    Xe = np.column_stack([np.log10(Q), np.log10(D)])
    Xm = np.column_stack([np.log10(D), np.log10(Q), D, D / np.sqrt(Q)])
    return Xe, Xm


def one_replicate(b, regime, Dte, Qte):
    rng = np.random.default_rng(RANDOM_STATE + 1000 + b)
    D = 10.0 ** rng.uniform(np.log10(50), np.log10(2000), N_TRAIN * 2)
    Q = 10.0 ** rng.uniform(np.log10(180), np.log10(1100), N_TRAIN * 2)
    med = np.sqrt(50 * 2000)                       # median of the log-uniform support
    keep = (D < med) if regime == "extrapolation" else np.ones(len(D), bool)
    D, Q = D[keep][:N_TRAIN], Q[keep][:N_TRAIN]
    y = truth(D, Q) + rng.normal(0, SY.SIGMA_LOG10, len(D))
    Xe, Xm = design(D, Q); Xe_t, Xm_t = design(Dte, Qte)
    out = SY.run_seven(Xe, Xe_t, Xm, Xm_t, y, truth(Dte, Qte))
    return {m: out[m]["y_pred"] for m in rc.BASE7}


def main():
    rng = np.random.default_rng(RANDOM_STATE)
    med = np.sqrt(50 * 2000)
    rows = []
    for regime, lo, hi in (("in-range", 50, 2000), ("extrapolation", med, 2000)):
        Dte = 10.0 ** rng.uniform(np.log10(lo), np.log10(hi), 300)
        Qte = 10.0 ** rng.uniform(np.log10(180), np.log10(1100), 300)
        f = truth(Dte, Qte)
        reps = Parallel(n_jobs=-1)(delayed(one_replicate)(b, regime, Dte, Qte) for b in range(B))
        for m in rc.BASE7:
            P = np.vstack([r[m] for r in reps])            # B x n_test
            bias2 = float(np.mean((P.mean(0) - f) ** 2))
            var = float(np.mean(P.var(0, ddof=1)))
            rows.append(dict(regime=regime, model=m, bias2=bias2, variance=var,
                             noise=SY.SIGMA_LOG10 ** 2,
                             expected_mse=bias2 + var + SY.SIGMA_LOG10 ** 2))
        print(f"done {regime}", flush=True)
    t = pd.DataFrame(rows); t.to_csv(f"{OUT}/bias_variance.csv", index=False)
    print(t.round(5).to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=False)
    for ax, reg in zip(axes, ("in-range", "extrapolation")):
        s = t[t.regime == reg].set_index("model").loc[rc.BASE7]
        x = np.arange(len(s))
        ax.bar(x, s.bias2, color=[COLORS[m] for m in s.index], label="bias$^2$")
        ax.bar(x, s.variance, bottom=s.bias2, color=[COLORS[m] for m in s.index],
               alpha=0.45, hatch="//", label="variance")
        ax.set_xticks(x); ax.set_xticklabels(s.index, rotation=40, ha="right", fontsize=8)
        ax.set_yscale("log"); ax.set_title(f"Scenario B — {reg}", fontsize=10)
        ax.set_ylabel(r"error component ($\log_{10}$ units$^2$)"); ax.grid(axis="y", ls="--", lw=0.5)
    axes[0].legend(fontsize=8)
    plt.tight_layout(); plt.savefig(f"{OUT}/fig_bias_variance.png", dpi=300); plt.close()


if __name__ == "__main__":
    main()
