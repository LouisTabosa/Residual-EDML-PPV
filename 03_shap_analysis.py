"""
=====================================================================
SCRIPT 03 — SHAP feature attribution (PPV / EDML study)
=====================================================================
Companion to the three modelling scripts. Computes SHAP (SHapley
Additive exPlanations) feature attributions for ALL SEVEN models on
the three datasets, to confirm — at the feature level — the central
thesis of the paper:

  * geographic coordinates act as a SITE-IDENTITY ENCODER (spatial
    leakage) in multi-site data (Dataset I, synthetic Scenario C), and
  * as a benign GEOLOGICAL PROXY in single-region data (Dataset II,
    the focus), where the genuine drivers are the blast-design features.

Explainers (chosen for exactness / cost):
  * XGBoost, XGBoost+EDML  -> TreeExplainer   (exact, fast)
  * ANN, SVR (+EDML)       -> KernelExplainer (model-agnostic, sampled)
  * Empirical              -> LinearExplainer  (exact)

For the EDML variants the *residual learner* is explained, so SHAP
shows the learned correction to the physics baseline.

All models are fit on the FULL dataset with the +coords/+LL feature
configuration (the configuration in which leakage manifests); SHAP
describes the fitted model's feature reliance (generalisation is
covered by the R^2 tables of scripts 01/02). Target is log10(PVS).

Outputs (-> outputs/SHAP/):
  * shap_importance.csv          tidy per-(dataset,model,feature) table
  * fig_shap_<dataset>_<model>_{beeswarm,bar}.png   per-model figures
  * fig_DII_shap_beeswarm.png  Dataset II  (focus)   [SVR]
  * fig_DI_shap_beeswarm.png   Dataset I   (leakage) [SVR]
  * fig_synthetic_C_shap_beeswarm.png  Scenario C    [SVR]
  * fig_shap_coord_share.png   cross-dataset coordinate-share synthesis
=====================================================================
"""
import os
import warnings

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error
from xgboost import XGBRegressor

from models import (RANDOM_STATE, MODEL_NAMES, COLORS, tune_xgb, empirical_ols)

warnings.filterwarnings("ignore")
np.random.seed(RANDOM_STATE)

# Fixed XGBoost configuration, used only in FAST mode (SHAP_FAST=1) to skip the
# 27-point grid search; the full run uses models.tune_xgb instead.
def fix_xgb(X, y):
    m = XGBRegressor(objective="reg:squarederror", tree_method="hist", n_jobs=4,
                     verbosity=0, random_state=RANDOM_STATE, n_estimators=300,
                     max_depth=3, learning_rate=0.05, subsample=0.8,
                     colsample_bytree=0.8, reg_lambda=1.0)
    m.fit(X, y); return m

# =====================================================================
# CONFIGURATION
# =====================================================================
HERE     = os.path.dirname(os.path.abspath(__file__))
DATA1    = os.path.join(HERE, "data", "Dataset_01.xlsx")
DATA2    = os.path.join(HERE, "data", "Dataset_02.xlsx")
OUT_DIR  = os.path.join(HERE, "outputs", "SHAP")
os.makedirs(OUT_DIR, exist_ok=True)

# FAST=True: fixed hyper-params + light KernelSHAP for quick iteration.
# FAST=False: full 3-fold tuning + denser KernelSHAP for the final run.
FAST       = bool(int(os.environ.get("SHAP_FAST", "0")))
BG_K       = 15 if FAST else 25     # k-means background size for KernelSHAP
KNSAMPLES  = 200 if FAST else 500   # coalition samples per explained row

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 12,
    "axes.labelsize": 13, "axes.titlesize": 13,
    "legend.fontsize": 9, "xtick.labelsize": 10, "ytick.labelsize": 10,
    "figure.dpi": 150,
})

# =====================================================================
# TUNING (mirrors scripts 01/02; ANN/SVR grids kept local as there)
# =====================================================================
def _mk_ann(cfg, mi=2000):
    return Pipeline([("sc", StandardScaler()),
        ("mlp", MLPRegressor(solver="adam", max_iter=mi, early_stopping=True,
            validation_fraction=0.2, n_iter_no_change=25,
            random_state=RANDOM_STATE, **cfg))])

def _mk_svr(cfg):
    return Pipeline([("sc", StandardScaler()), ("svr", SVR(kernel="rbf", **cfg))])

ANN_GRID = [dict(hidden_layer_sizes=h, alpha=a, learning_rate_init=1e-3, activation=act, batch_size=32)
            for h in ((16,), (32,), (64,), (32, 16), (64, 32))
            for a in (1e-4, 1e-3, 1e-2)
            for act in ("relu", "tanh")]
SVR_GRID = [dict(C=C, epsilon=eps, gamma=g)
            for C in (0.1, 1.0, 10.0, 100.0, 1000.0)
            for eps in (0.01, 0.05, 0.10)
            for g in ("scale", 0.1, 1.0)]
ANN_FIX = dict(hidden_layer_sizes=(32, 16), alpha=1e-3, learning_rate_init=1e-3,
               activation="relu", batch_size=32)
SVR_FIX = dict(C=10.0, epsilon=0.05, gamma="scale")

def _tune(mk, grid, X, y, n_splits=3):
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    best_s, best_c = np.inf, None
    for cfg in grid:
        rs = []
        for tr, va in kf.split(X):
            m = mk(cfg); m.fit(X[tr], y[tr])
            rs.append(np.sqrt(mean_squared_error(y[va], m.predict(X[va]))))
        s = float(np.mean(rs))
        if s < best_s: best_s, best_c = s, cfg
    m = mk(best_c); m.fit(X, y); return m

def fit_ann(X, y): return (_mk_ann(ANN_FIX, 2500).fit(X, y) if FAST else _tune(_mk_ann, ANN_GRID, X, y))
def fit_svr(X, y): return (_mk_svr(SVR_FIX).fit(X, y)        if FAST else _tune(_mk_svr, SVR_GRID, X, y))
def fit_xgb(X, y): return (fix_xgb(X, y)                     if FAST else tune_xgb(X, y))

# =====================================================================
# DATA LOADERS (replicate scripts 01/02 incl. Mahalanobis outlier drop)
# =====================================================================
def _mahalanobis_keep(df, cols):
    X = np.log10(df[cols].values)
    mu = X.mean(0); inv_c = np.linalg.inv(np.cov(X.T))
    d = X - mu; md2 = np.sum((d @ inv_c) * d, axis=1)
    return md2 <= stats.chi2.ppf(0.99, df=len(cols))

def load_dataset_I():
    df = pd.read_excel(DATA1)
    df["logD"] = np.log10(df["D"]); df["logQ"] = np.log10(df["Q"]); df["logSD"] = np.log10(df["SD"])
    df = df.loc[_mahalanobis_keep(df, ["D", "Q", "PVS"])].reset_index(drop=True)
    return df

def load_dataset_II():
    df = pd.read_excel(DATA2)
    df = df.rename(columns={"Diametro (pol)": "Phi", "Nº de furos": "N_furos",
                            "Qtotal": "Qtot", "Q/retardo": "Qret", "Distance": "Dist"})
    df = df.dropna(subset=["vt", "vv", "vl", "PVS"]).reset_index(drop=True)
    df["SD"] = df["Dist"] / np.sqrt(df["Qret"])
    df["logDist"] = np.log10(df["Dist"]); df["logQret"] = np.log10(df["Qret"])
    df["logQtot"] = np.log10(df["Qtot"]); df["logSD"] = np.log10(df["SD"])
    df = df.loc[_mahalanobis_keep(df, ["Dist", "Qret", "PVS"])].reset_index(drop=True)
    return df

def gen_C(K=10, n_per=20, seed=RANDOM_STATE):
    """Multi-site synthetic data — identical generator to synthetic_study.py."""
    C_TRUE, A_TRUE, B_TRUE, SIGMA = 1200.0, 0.8, 1.6, 0.20
    rng = np.random.default_rng(seed)
    site_offset = rng.normal(0, 0.20, size=K)
    site_xy = rng.uniform(0, 1, size=(K, 2))
    rows = []
    for k in range(K):
        D = 10.0 ** rng.uniform(np.log10(300), np.log10(1250), size=n_per)
        Q = 10.0 ** rng.uniform(np.log10(650), np.log10(2950), size=n_per)
        base = np.log10(C_TRUE) + A_TRUE * np.log10(Q) - B_TRUE * np.log10(D)
        y = base + site_offset[k] + rng.normal(0, SIGMA, size=n_per)
        for i in range(n_per):
            rows.append({"site": k, "D": D[i], "Q": Q[i], "y": y[i],
                         "x_coord": site_xy[k, 0], "y_coord": site_xy[k, 1]})
    return pd.DataFrame(rows)

# =====================================================================
# DATASET SPECS  (+coords/+LL configuration — where leakage manifests)
# -------------------------------------------------------------------
# SHAP distributes credit among correlated inputs, so the attribution
# feature set deliberately EXCLUDES columns that are exact or near-exact
# combinations of others (these stay in the modelling scripts 01/02):
#   * logSD = logD - 0.5*logQ  (exact)            -> dropped on all datasets
#   * N (blasthole count), since Qtot ~ N*Qdelay  -> dropped on Dataset II
# The empirical baseline (cols_emp) never used these columns and is unchanged.
# With them removed, coordinates make up exactly half of every feature set
# (DI/synthetic 2/4, DII 6/12), so a single 50% uniform baseline applies.
# =====================================================================
class DSpec:
    def __init__(self, key, title, df, y, cols_ml, cols_emp, coords, labels):
        self.key, self.title, self.df, self.y = key, title, df, y
        self.cols_ml, self.cols_emp, self.coords, self.labels = cols_ml, cols_emp, coords, labels
        self.X_ml = df[cols_ml].values.astype(float)
        self.X_emp = df[cols_emp].values.astype(float)
        self.lab_ml = [labels[c] for c in cols_ml]
        self.lab_emp = [labels[c] for c in cols_emp]

def spec_I():
    df = load_dataset_I()
    labels = {"logD": r"$\log D$", "logQ": r"$\log Q$", "logSD": r"$\log SD$",
              "Lat": "Lat", "Lon": "Lon"}
    return DSpec("DI", "Dataset I (multi-site)", df, np.log10(df["PVS"].values),
                 ["logD", "logQ", "Lat", "Lon"], ["logD", "logQ", "Lat", "Lon"],
                 {"Lat", "Lon"}, labels)

def spec_II():
    df = load_dataset_II()
    labels = {"H": r"$H$", "Phi": r"$\Phi$", "N_furos": r"$N$",
              "logQtot": r"$\log Q_{\mathrm{tot}}$", "logQret": r"$\log Q_{\mathrm{del}}$",
              "logDist": r"$\log D$", "logSD": r"$\log SD$", "Dist": r"$D$",
              "Xd": r"$X_d$", "Yd": r"$Y_d$", "Zd": r"$Z_d$",
              "Xm": r"$X_m$", "Ym": r"$Y_m$", "Zm": r"$Z_m$"}
    cols_ml = ["H", "Phi", "logQtot", "logQret", "logDist", "Dist",
               "Xd", "Yd", "Zd", "Xm", "Ym", "Zm"]   # logSD and N dropped (see header)
    cols_emp = ["logDist", "logQret", "Dist", "Xd", "Yd", "Zd", "Xm", "Ym", "Zm"]
    return DSpec("DII", "Dataset II (single-region)", df, np.log10(df["PVS"].values),
                 cols_ml, cols_emp, {"Xd", "Yd", "Zd", "Xm", "Ym", "Zm"}, labels)

def spec_C():
    df = gen_C()
    df["logD"] = np.log10(df["D"]); df["logQ"] = np.log10(df["Q"])
    df["logSD"] = np.log10(df["D"] / np.sqrt(df["Q"]))
    labels = {"logD": r"$\log D$", "logQ": r"$\log Q$", "logSD": r"$\log SD$",
              "x_coord": r"$x$", "y_coord": r"$y$"}
    return DSpec("synthC", "Synthetic C (multi-site)", df, df["y"].values,
                 ["logD", "logQ", "x_coord", "y_coord"],
                 ["logD", "logQ", "x_coord", "y_coord"],
                 {"x_coord", "y_coord"}, labels)

# =====================================================================
# SHAP EXPLAINERS
# =====================================================================
def shap_tree(model, X):
    e = shap.TreeExplainer(model)
    sv = e(X)
    return np.asarray(sv.values), np.asarray(sv.base_values)

def shap_kernel(predict_fn, X):
    np.random.seed(RANDOM_STATE)
    bg = shap.kmeans(X, BG_K)
    e = shap.KernelExplainer(predict_fn, bg)
    vals = e.shap_values(X, nsamples=KNSAMPLES, silent=True)
    base = np.full(len(X), float(np.ravel(e.expected_value)[0]))
    return np.asarray(vals), base

def shap_linear(model, X):
    try:
        e = shap.LinearExplainer(model, X)
        sv = e(X)
        return np.asarray(sv.values), np.asarray(sv.base_values)
    except Exception:                                   # exact closed form fallback
        coef = np.asarray(model.coef_).ravel()
        vals = (X - X.mean(0)) * coef
        base = np.full(len(X), float(model.intercept_) + float(X.mean(0) @ coef))
        return vals, base

# =====================================================================
# PER-DATASET DRIVER
# =====================================================================
def analyse(spec):
    print(f"\n{'='*74}\nSHAP — {spec.title}  [{spec.key}]  (n={len(spec.df)})\n{'='*74}")
    X_ml, X_emp, y = spec.X_ml, spec.X_emp, spec.y

    # Fit the 7 models on the full dataset (+coords config). EDML variants
    # learn the residual of the empirical baseline (which itself includes the
    # coordinate columns linearly, as in scripts 01/02).
    emp = empirical_ols(spec.cols_emp).fit(X_emp, y)  # gamma >= 0 when D is present
    res = y - emp.predict(X_emp)
    print("  fitting models ...", "(FAST)" if FAST else "(tuned)")
    ann, svr, xgb = fit_ann(X_ml, y), fit_svr(X_ml, y), fit_xgb(X_ml, y)
    ae,  se,  xe  = fit_ann(X_ml, res), fit_svr(X_ml, res), fit_xgb(X_ml, res)

    # (name, kind, values, base, X, labels, cols) per model
    jobs = [
        ("Empirical",    "linear", emp,  X_emp, spec.lab_emp, spec.cols_emp),
        ("ANN",          "kernel", ann,  X_ml,  spec.lab_ml,  spec.cols_ml),
        ("SVR",          "kernel", svr,  X_ml,  spec.lab_ml,  spec.cols_ml),
        ("XGBoost",      "tree",   xgb,  X_ml,  spec.lab_ml,  spec.cols_ml),
        ("ANN+EDML",     "kernel", ae,   X_ml,  spec.lab_ml,  spec.cols_ml),
        ("SVR+EDML",     "kernel", se,   X_ml,  spec.lab_ml,  spec.cols_ml),
        ("XGBoost+EDML", "tree",   xe,   X_ml,  spec.lab_ml,  spec.cols_ml),
    ]

    rows = []
    explanations = {}
    for name, kind, model, X, labs, cols in jobs:
        if kind == "tree":
            vals, base = shap_tree(model, X)
        elif kind == "linear":
            vals, base = shap_linear(model, X)
        else:
            vals, base = shap_kernel(model.predict, X)
        mabs = np.abs(vals).mean(0)
        tot = mabs.sum() if mabs.sum() > 0 else 1.0
        coord_idx = [i for i, c in enumerate(cols) if c in spec.coords]
        coord_share = 100.0 * mabs[coord_idx].sum() / tot
        for i, c in enumerate(cols):
            rows.append({"dataset": spec.key, "dataset_title": spec.title,
                         "model": name, "feature": c, "label": labs[i],
                         "mean_abs_shap": float(mabs[i]),
                         "share_pct": float(100.0 * mabs[i] / tot),
                         "is_coord": c in spec.coords,
                         "coord_share_pct": float(coord_share)})
        explanations[name] = shap.Explanation(values=vals, base_values=base,
                                              data=X, feature_names=labs)
        print(f"  {name:13s} | coord share = {coord_share:5.1f}%  "
              f"| top: {labs[int(np.argmax(mabs))]} ({100*mabs.max()/tot:.0f}%)")
        _save_pair(spec, name, explanations[name])

    return rows, explanations

def _save_pair(spec, name, expl):
    safe = name.replace("+", "p")
    md = min(len(expl.feature_names), 14)
    plt.figure()
    shap.plots.beeswarm(expl, show=False, max_display=md)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, f"fig_shap_{spec.key}_{safe}_beeswarm.png"),
                dpi=200, bbox_inches="tight"); plt.close()
    plt.figure()
    shap.plots.bar(expl, show=False, max_display=md)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, f"fig_shap_{spec.key}_{safe}_bar.png"),
                dpi=200, bbox_inches="tight"); plt.close()

# =====================================================================
# MANUSCRIPT FIGURES
# =====================================================================
def fig_beeswarm(expl, title, fn, max_display=14):
    plt.figure(figsize=(7.2, 5.0))
    shap.plots.beeswarm(expl, show=False, max_display=min(max_display, len(expl.feature_names)))
    plt.title(title, fontsize=11)
    plt.xlabel(r"SHAP value (impact on model output, $\log_{10}$PVS)", fontsize=10)
    plt.tight_layout(); plt.savefig(fn, dpi=300, bbox_inches="tight"); plt.close()

SYNTH_MODELS = ["ANN", "SVR", "XGBoost", "ANN+EDML", "SVR+EDML", "XGBoost+EDML"]

def fig_coord_share(imp, fn):
    """Grouped bars: coordinate share of total |SHAP| per data-driven model, per
    dataset. The dashed segment in each group is the uniform baseline
    (#coordinate columns / #features): bars ABOVE it mean coordinates are
    over-weighted (identity-encoding / leakage), bars BELOW mean they are
    de-emphasized. The Empirical model is omitted (its linear in-sample
    attribution is not a leakage diagnostic); all 7 models are in the CSV."""
    ds_order = [("DI", "Dataset I\n(multi-site)"), ("DII", "Dataset II\n(single-region)"),
                ("synthC", "Synthetic C\n(multi-site)")]
    sub = imp.drop_duplicates(["dataset", "model"])[["dataset", "model", "coord_share_pct"]]
    nulls = {}                                          # uniform baseline per dataset
    for k, _ in ds_order:
        d = imp[(imp.dataset == k) & (imp.model == "XGBoost")]   # uses the full cols_ml
        nulls[k] = 100.0 * d["is_coord"].sum() / len(d)
    fig, ax = plt.subplots(figsize=(8.6, 5.0))
    n = len(SYNTH_MODELS); w = 0.82 / n
    x = np.arange(len(ds_order))
    for j, m in enumerate(SYNTH_MODELS):
        vals = [float(sub[(sub.dataset == k) & (sub.model == m)]["coord_share_pct"].iloc[0])
                if not sub[(sub.dataset == k) & (sub.model == m)].empty else np.nan
                for k, _ in ds_order]
        off = (j - (n - 1) / 2.0) * w
        ax.bar(x + off, vals, w, color=COLORS[m], edgecolor="k", linewidth=0.3,
               label=m, alpha=0.9)
    for i, (k, _) in enumerate(ds_order):              # uniform-baseline references
        ax.plot([i - 0.45, i + 0.45], [nulls[k], nulls[k]], ls="--", color="0.25",
                lw=1.3, zorder=6, label="uniform baseline" if i == 0 else None)
    ax.set_xticks(x); ax.set_xticklabels([t for _, t in ds_order], fontsize=10)
    ax.set_ylabel("Coordinate share of total |SHAP| (%)", fontsize=11)
    ax.set_title("Coordinate share of total |SHAP| by model and dataset "
                 "(dashed: 50% uniform baseline)", fontsize=10.5)
    ax.legend(fontsize=8, ncol=4, loc="upper center", framealpha=0.92)
    ax.grid(True, axis="y", ls="--", lw=0.5, alpha=0.6)
    ax.set_ylim(0, max(70, sub[sub.model.isin(SYNTH_MODELS)]["coord_share_pct"].max() * 1.22))
    plt.tight_layout(); plt.savefig(fn, dpi=300, bbox_inches="tight"); plt.close()

# =====================================================================
# DATASET II ROBUSTNESS: D is derived from the coordinates
# =====================================================================
def dii_distance_robustness():
    """In Dataset II the distance D is the Euclidean separation of the source
    (Xd,Yd,Zd) and sensor (Xm,Ym,Zm) coordinates, so the coordinates also encode
    distance. Quantify how much that inflates the coordinate share by comparing
    the raw six coordinates against the distance-orthogonal source-sensor
    midpoint (both alongside D and logD). The midpoint share is the coordinate
    reliance attributable to absolute position alone."""
    df = load_dataset_II()
    df["mx"] = (df["Xd"] + df["Xm"]) / 2
    df["my"] = (df["Yd"] + df["Ym"]) / 2
    df["mz"] = (df["Zd"] + df["Zm"]) / 2
    y = np.log10(df["PVS"].values)
    base = ["H", "Phi", "logQtot", "logQret", "logDist", "Dist"]

    def cshare(cols, coord_cols):
        X = df[cols].values.astype(float)
        mabs = np.abs(shap_tree(fit_xgb(X, y), X)[0]).mean(0)
        return 100.0 * sum(mabs[cols.index(c)] for c in coord_cols) / mabs.sum()

    raw, mid = ["Xd", "Yd", "Zd", "Xm", "Ym", "Zm"], ["mx", "my", "mz"]
    s_raw = cshare(base + raw, raw)
    s_mid = cshare(base + mid, mid)
    print(f"\n{'='*74}\nDATASET II — D-from-coordinates robustness (XGBoost)\n{'='*74}")
    print(f"  coordinate share, raw 6 coords + D       : {s_raw:.1f}%  (reported)")
    print(f"  coordinate share, midpoint position + D  : {s_mid:.1f}%  (distance-orthogonal)")
    pd.DataFrame([{"encoding": "raw_6_coords", "coord_share_pct": round(s_raw, 1)},
                  {"encoding": "midpoint_position", "coord_share_pct": round(s_mid, 1)}]
                 ).to_csv(os.path.join(OUT_DIR, "shap_dii_distance_robustness.csv"), index=False)
    return s_raw, s_mid

def dii_benchheight_proxy():
    """Bench height H ranks high in the Dataset II attribution, but it is strongly
    collinear with charge, hole diameter and bench elevation, and adds no
    predictive information about PVS once charge and distance are accounted for.
    This quantifies that (Pearson r, and the partial correlation controlling for
    per-delay charge and distance), supporting the proxy reading in the Discussion."""
    df = load_dataset_II()
    df["logPVS"] = np.log10(df["PVS"])
    pairs = ["logQtot", "logQret", "N_furos", "Phi", "Zd"]
    rows = [{"vs": c, "r": round(float(stats.pearsonr(df["H"], df[c])[0]), 3)} for c in pairs]
    Z = np.column_stack([np.ones(len(df)), df["logQret"], df["logDist"], df["Dist"]])
    res = lambda y: y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
    rp, pp = stats.pearsonr(res(df["H"].values), res(df["logPVS"].values))
    print(f"\n{'='*74}\nDATASET II — bench height H: proxy diagnostics\n{'='*74}")
    for r in rows:
        print(f"  r(H, {r['vs']:8s}) = {r['r']:+.2f}")
    print(f"  partial r(H, logPVS | logQ_delay, logD, D) = {rp:+.2f} (p={pp:.2g})")
    rows.append({"vs": "logPVS_partial(logQdel,logD,D)", "r": round(float(rp), 3)})
    pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, "shap_dii_benchheight_proxy.csv"), index=False)
    return rows, rp

# =====================================================================
# MAIN
# =====================================================================
def main():
    print("=" * 74 + "\nSHAP FEATURE ATTRIBUTION — Datasets I, II, Synthetic C\n" + "=" * 74)
    print(f"mode = {'FAST' if FAST else 'tuned'} | background k={BG_K} | nsamples={KNSAMPLES}")

    all_rows = {}
    expl = {}
    for spec_fn in (spec_II, spec_I, spec_C):      # II first (the focus)
        spec = spec_fn()
        rows, e = analyse(spec)
        all_rows[spec.key] = rows
        expl[spec.key] = e

    imp = pd.DataFrame([r for rs in all_rows.values() for r in rs])
    imp.to_csv(os.path.join(OUT_DIR, "shap_importance.csv"), index=False)

    # Manuscript beeswarms use SVR (the strongest data-driven learner on the
    # field datasets; KernelSHAP) on all three datasets, for consistency. The
    # cross-model synthesis (fig_shap_coord_share) still covers all seven models.
    fig_beeswarm(expl["DII"]["SVR"],
                 "Dataset II — SVR SHAP (base+coords)",
                 os.path.join(OUT_DIR, "fig_DII_shap_beeswarm.png"))
    fig_beeswarm(expl["DI"]["SVR"],
                 "Dataset I — SVR SHAP (base+Lat/Lon)",
                 os.path.join(OUT_DIR, "fig_DI_shap_beeswarm.png"))
    fig_beeswarm(expl["synthC"]["SVR"],
                 "Synthetic C — SVR SHAP (base+coords)",
                 os.path.join(OUT_DIR, "fig_synthetic_C_shap_beeswarm.png"))
    fig_coord_share(imp, os.path.join(OUT_DIR, "fig_shap_coord_share.png"))

    # Dataset II: D is computed from the coordinates -> robustness check
    dii_distance_robustness()
    # Dataset II: bench height H -> proxy diagnostics (collinearity with charge/geometry)
    dii_benchheight_proxy()

    # Headline summary (coordinate share for the exact tree models)
    print(f"\n{'='*74}\nCOORDINATE SHARE OF TOTAL |SHAP| (headline)\n{'='*74}")
    hl = imp.drop_duplicates(["dataset", "model"])
    for k, t in [("DI", "Dataset I "), ("DII", "Dataset II"), ("synthC", "Synthetic C")]:
        xgb = hl[(hl.dataset == k) & (hl.model == "XGBoost")]["coord_share_pct"].iloc[0]
        print(f"  {t}: XGBoost coord share = {xgb:5.1f}%")
    print(f"\nAll SHAP outputs saved to: {OUT_DIR}")

if __name__ == "__main__":
    main()
