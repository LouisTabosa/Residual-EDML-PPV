"""
=====================================================================
SCRIPT 15 — Hyperparameter sensitivity of SVR and SVR+EDML
=====================================================================
(a) Every configuration of the 45-point SVR grid (C x epsilon x gamma_RBF)
    is evaluated, WITHOUT inner tuning, under the group-aware protocol of
    each dataset (LOSO for Dataset I, LOBO for Dataset II; base features),
    for the plain SVR and for SVR+EDML. This maps how much the group-aware
    R2 depends on the hyperparameters.
(b) The configuration selected by the nested inner 3-fold CV in each
    group-aware fold is recorded, to show how stable the selection is.

Outputs (outputs/Extended/): hparam_grid.csv, hparam_selected.csv,
                             fig_hparam_sensitivity.png
=====================================================================
"""
import os

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

import extended_core as rc
from models import make_svr, empirical_ols

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs", "Extended")
os.makedirs(OUT, exist_ok=True)
GRID = rc.D1.SVR_GRID   # identical 45-point grid in both dataset scripts


def grid_point(ds, cfg):
    feat = ds["feats"]["base"]; df, y = ds["df"], ds["y"]
    Xml, Xe = df[feat.cols_ml].values, df[feat.cols_emp].values
    obs, p_svr, p_edml = [], [], []
    for tr, te in rc.group_folds(ds["groups"]):
        emp = empirical_ols(feat.cols_emp).fit(Xe[tr], y[tr])
        p_svr.append(make_svr(cfg).fit(Xml[tr], y[tr]).predict(Xml[te]))
        r = y[tr] - emp.predict(Xe[tr])
        p_edml.append(emp.predict(Xe[te]) + make_svr(cfg).fit(Xml[tr], r).predict(Xml[te]))
        obs.append(y[te])
    o = np.concatenate(obs)
    return dict(dataset=ds["name"], **{k: str(v) for k, v in cfg.items()},
                R2_SVR=r2_score(o, np.concatenate(p_svr)),
                R2_SVR_EDML=r2_score(o, np.concatenate(p_edml)))


def selected(ds):
    feat = ds["feats"]["base"]; df, y = ds["df"], ds["y"]
    Xml, Xe = df[feat.cols_ml].values, df[feat.cols_emp].values
    def one(tr, g):
        emp = empirical_ols(feat.cols_emp).fit(Xe[tr], y[tr])
        rows = []
        for name, target in (("SVR", y[tr]), ("SVR+EDML", y[tr] - emp.predict(Xe[tr]))):
            p = ds["tune_svr"](Xml[tr], target).get_params()
            rows.append(dict(dataset=ds["name"], fold=str(g), model=name, C=p["svr__C"],
                             epsilon=p["svr__epsilon"], gamma=str(p["svr__gamma"])))
        return rows
    gs = np.unique(ds["groups"])
    res = Parallel(n_jobs=-1)(delayed(one)(np.where(ds["groups"] != g)[0], g) for g in gs)
    return [r for f in res for r in f]


def main():
    dss = [rc.load_dataset("DI"), rc.load_dataset("DII")]
    grid = pd.DataFrame(Parallel(n_jobs=-1)(delayed(grid_point)(ds, c) for ds in dss for c in GRID))
    grid.to_csv(f"{OUT}/hparam_grid.csv", index=False)
    sel = pd.DataFrame([r for ds in dss for r in selected(ds)])
    sel.to_csv(f"{OUT}/hparam_selected.csv", index=False)

    for ds in dss:
        g = grid[grid.dataset == ds["name"]]
        print(f"[{ds['name']}] R2 over 45 configs: SVR median={g.R2_SVR.median():.3f} "
              f"IQR=[{g.R2_SVR.quantile(.25):.3f},{g.R2_SVR.quantile(.75):.3f}] | "
              f"SVR+EDML median={g.R2_SVR_EDML.median():.3f} "
              f"IQR=[{g.R2_SVR_EDML.quantile(.25):.3f},{g.R2_SVR_EDML.quantile(.75):.3f}]")
    print(sel.groupby(["dataset", "model", "C", "epsilon", "gamma"]).size().to_string(), flush=True)

    # heatmaps of C x gamma_RBF (best epsilon per cell) for both models and datasets
    fig, axes = plt.subplots(2, 2, figsize=(8.4, 6.4))
    for i, ds in enumerate(dss):
        g = grid[grid.dataset == ds["name"]]
        for j, col in enumerate(("R2_SVR", "R2_SVR_EDML")):
            t = g.groupby(["gamma", "C"])[col].max().unstack()
            t = t[sorted(t.columns, key=float)]
            ax = axes[i, j]
            im = ax.imshow(t.values, cmap="viridis", vmin=0, vmax=max(0.8, g[col].max()), aspect="auto")
            ax.set_xticks(range(t.shape[1])); ax.set_xticklabels(t.columns)
            ax.set_yticks(range(t.shape[0])); ax.set_yticklabels(t.index)
            for a in range(t.shape[0]):
                for b in range(t.shape[1]):
                    ax.text(b, a, f"{t.values[a, b]:.2f}", ha="center", va="center",
                            color="w" if t.values[a, b] < 0.5 else "k", fontsize=8)
            ax.set_title(f"{'Dataset I (LOSO)' if i == 0 else 'Dataset II (LOBO)'} — "
                         f"{'SVR' if j == 0 else 'SVR+EDML'}", fontsize=9.5)
            ax.set_xlabel("$C$"); ax.set_ylabel(r"$\gamma_{\mathrm{RBF}}$")
    fig.colorbar(im, ax=axes, shrink=0.8, label="group-aware $R^2$ (best $\\varepsilon$)")
    plt.savefig(f"{OUT}/fig_hparam_sensitivity.png", dpi=300, bbox_inches="tight"); plt.close()


if __name__ == "__main__":
    main()
