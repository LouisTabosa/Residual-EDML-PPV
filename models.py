"""
=====================================================================
SHARED MODEL UTILITIES — PPV / EDML study
=====================================================================
Shared core imported by the four analysis scripts
(01_dataset01_analysis.py, 02_dataset02_analysis.py, synthetic_study.py,
03_shap_analysis.py):

  - model factory: make_ann, make_svr, and the XGBoost builders;
  - the grid-search tuner `tune` (used for every learner) and tune_xgb;
  - metrics, the USBM-coupling F-test, and the Mahalanobis outlier mask;
  - presentation constants (MODEL_NAMES, COLORS, MARKERS) and the shared
    comparison plots (plot_obs_vs_pred, plot_residuals, plot_summary).

NOTE on scope: the ANN/SVR/XGBoost hyperparameter *grids* deliberately
stay inside each dataset script (they differ per dataset, e.g. the
(64,32) architecture and the inner/refit max_iter values), together with
each study's data loading and its dataset-specific experiments and plots.
Only the genuinely shared machinery lives here.
=====================================================================
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from xgboost import XGBRegressor

RANDOM_STATE = 42

# --- canonical model roster (empirical + 3 base learners + 3 EDML variants) ---
MODEL_NAMES = ["Empirical", "ANN", "SVR", "XGBoost",
               "ANN+EDML", "SVR+EDML", "XGBoost+EDML"]

COLORS = {"Empirical": "#ff7f0e", "ANN": "#1f77b4", "SVR": "#9467bd",
          "ANN+EDML": "#2ca02c", "SVR+EDML": "#d62728",
          "XGBoost": "#8c564b", "XGBoost+EDML": "#17becf"}
MARKERS = {"Empirical": "o", "ANN": "s", "SVR": "v", "ANN+EDML": "^",
           "SVR+EDML": "D", "XGBoost": "P", "XGBoost+EDML": "X"}


# =====================================================================
# Empirical anchor: OLS with the physical sign constraint gamma >= 0
# =====================================================================
class AttenuationOLS:
    """OLS for log PPV = b0 + a log Q - b log D - (gamma/ln10) D with gamma >= 0,
    i.e. the coefficient of the raw-distance column (index `d_idx`) is <= 0.
    With a single inequality constraint the KKT solution is exact: if the
    unconstrained coefficient is admissible it is kept; otherwise the constraint
    is active and the model is refitted with that coefficient fixed at zero.
    Exposes coef_ / intercept_ like sklearn's LinearRegression (SHAP-compatible)."""
    def __init__(self, d_idx):
        self.d_idx = d_idx
    def fit(self, X, y):
        from sklearn.linear_model import LinearRegression
        X = np.asarray(X, float)
        m = LinearRegression().fit(X, y)
        coef, b0 = m.coef_.copy(), m.intercept_
        self.constraint_active_ = bool(coef[self.d_idx] > 0)
        if self.constraint_active_:
            keep = [j for j in range(X.shape[1]) if j != self.d_idx]
            m = LinearRegression().fit(X[:, keep], y)
            coef = np.zeros(X.shape[1]); coef[keep] = m.coef_; b0 = m.intercept_
        self.coef_, self.intercept_ = coef, float(b0)
        return self
    def predict(self, X):
        return np.asarray(X, float) @ self.coef_ + self.intercept_


D_LIN_NAMES = ("Dist", "D")


def empirical_ols(cols_emp):
    """Empirical-anchor estimator for a column list: sign-constrained OLS when a
    raw-distance (anelastic) column is present, plain OLS otherwise."""
    from sklearn.linear_model import LinearRegression
    for name in D_LIN_NAMES:
        if name in cols_emp:
            return AttenuationOLS(list(cols_emp).index(name))
    return LinearRegression()


def metrics(yt, yp):
    return {"RMSE": float(np.sqrt(mean_squared_error(yt, yp))),
            "MAE": float(mean_absolute_error(yt, yp)),
            "R2": float(r2_score(yt, yp))}


# --- shared ANN/SVR factory and tuner --------------------------------
# The dataset scripts keep their own hyperparameter grids (they differ per
# dataset) and thin tune_ann/tune_svr wrappers, but the model construction and
# the grid-search loop itself live here, identically for all three studies.
def make_ann(cfg, max_iter):
    """Standardised feedforward MLP pipeline; cfg holds the MLPRegressor kwargs."""
    return Pipeline([("sc", StandardScaler()),
                     ("mlp", MLPRegressor(solver="adam", max_iter=max_iter,
                         early_stopping=True, validation_fraction=0.2,
                         n_iter_no_change=25, random_state=RANDOM_STATE, **cfg))])


def make_svr(cfg):
    """Standardised RBF support-vector-regression pipeline; cfg holds SVR kwargs."""
    return Pipeline([("sc", StandardScaler()), ("svr", SVR(kernel="rbf", **cfg))])


def tune(grid, X, y, build_cv, build_refit, n_splits=3):
    """Select hyperparameters by k-fold CV RMSE and refit the winner on all data.

    grid        : list of hyperparameter dicts to evaluate.
    build_cv    : cfg -> estimator used inside the inner CV (may use a cheaper
                  setting than the final fit, e.g. fewer ANN iterations).
    build_refit : cfg -> estimator refit on the full (X, y) once the winner is set.
    The KFold split is seeded (RANDOM_STATE), so the selection is reproducible.
    """
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    best_s, best_c = np.inf, None
    for cfg in grid:
        rs = []
        for tr, va in kf.split(X):
            m = build_cv(cfg); m.fit(X[tr], y[tr])
            rs.append(np.sqrt(mean_squared_error(y[va], m.predict(X[va]))))
        s = float(np.mean(rs))
        if s < best_s:
            best_s, best_c = s, cfg
    best = build_refit(best_c); best.fit(X, y)
    return best


def mahalanobis_mask(log_cols, p=0.01):
    """Boolean mask of multivariate outliers by Mahalanobis distance.

    log_cols is a 2-D array of the variables on their analysis scale (e.g. log10).
    Points beyond the chi-square (1 - p) cutoff, with df = number of columns, are
    flagged True. Deterministic.
    """
    X = np.asarray(log_cols, float)
    mu = X.mean(0); inv_c = np.linalg.inv(np.cov(X.T))
    d = X - mu
    md2 = np.sum((d @ inv_c) * d, axis=1)
    return md2 > stats.chi2.ppf(1.0 - p, df=X.shape[1])


def coupling_ftest(y, log_q, log_d, d_lin=None):
    """Test the USBM scaled-distance coupling a = -b/2 (Eq. usbm) against the
    free-exponent power law (Eq. general), via a nested-model F-test.

    Unconstrained:  y = b0 + a*log_q + b*log_d [+ b3*d_lin]
    Constrained:    y = b0 + b*(log_d - 0.5*log_q) [+ b3*d_lin]   (imposes a = -b/2)

    The optional ``d_lin`` term (raw distance) is the anelastic term appended for
    Dataset II. Returns the free-exponent estimates (a, b, ratio = a/(-b)) and the
    F statistic / p-value for the single coupling restriction. All inputs are 1-D
    arrays in the same (log10) units used by the empirical model.
    """
    y = np.asarray(y, float)
    log_q = np.asarray(log_q, float)
    log_d = np.asarray(log_d, float)
    n = len(y)
    cols_u = [np.ones(n), log_q, log_d]
    cols_c = [np.ones(n), log_d - 0.5 * log_q]
    if d_lin is not None:
        d_lin = np.asarray(d_lin, float)
        cols_u.append(d_lin)
        cols_c.append(d_lin)
    Xu, Xc = np.column_stack(cols_u), np.column_stack(cols_c)
    bu = np.linalg.lstsq(Xu, y, rcond=None)[0]
    bc = np.linalg.lstsq(Xc, y, rcond=None)[0]
    rss_u = float(((y - Xu @ bu) ** 2).sum())
    rss_c = float(((y - Xc @ bc) ** 2).sum())
    df2 = n - Xu.shape[1]
    F = ((rss_c - rss_u) / 1.0) / (rss_u / df2)
    return {"n": n, "a": float(bu[1]), "b": float(bu[2]),
            "ratio": float(bu[1] / (-bu[2])), "F": float(F),
            "p": float(stats.f.sf(F, 1, df2)), "df1": 1, "df2": int(df2)}


def bar_offsets(n, w):
    """Centered horizontal offsets for n grouped bars of width w."""
    return [(i - (n - 1) / 2.0) * w for i in range(n)]


def dot_rows(ax, groups, fmt="{:.2f}", show_ylabels=True,
             label_fs=9.5, val_fs=8.5, title_fs=10.0, ms=6.0, title_box=True):
    """Cleveland dot plot: one horizontal row per model within titled groups.

    groups: list of (title, {model_name: value}) in display order. Models keep
    their canonical COLORS/MARKERS; row labels replace any legend.
    """
    yticks, ylabels = [], []
    y = 0.0
    for title, vals in groups:
        if title:
            ax.text(0.01, y, title, transform=ax.get_yaxis_transform(),
                    ha="left", va="center", fontsize=title_fs,
                    fontweight="bold", color="0.15", zorder=6,
                    bbox=dict(facecolor="white", edgecolor="none", pad=1.2) if title_box else None)
            y -= 1.0
        for m in MODEL_NAMES:
            v = vals[m]
            ax.axhline(y, color="0.88", lw=0.7, zorder=1)
            if np.isfinite(v):
                ax.plot([v], [y], marker=MARKERS[m], ms=ms, color=COLORS[m],
                        mec="black", mew=0.4, ls="none", zorder=3)
                ax.annotate(fmt.format(v), (v, y), xytext=(6, 0),
                            textcoords="offset points", va="center", ha="left",
                            fontsize=val_fs, color="0.25", zorder=4)
            yticks.append(y)
            ylabels.append(m)
            y -= 1.0
        y -= 0.7
    ax.set_yticks(yticks)
    ax.set_yticklabels(ylabels if show_ylabels else [], fontsize=label_fs)
    ax.set_ylim(y + 0.7, 1.0)
    ax.margins(x=0.16)
    lo, hi = ax.get_xlim()
    if lo < 0 < hi:
        ax.axvline(0, color="0.35", lw=0.8, zorder=2)
    ax.grid(True, axis="x", ls="--", lw=0.5, alpha=0.5)
    ax.tick_params(axis="x", labelsize=10)
    ax.tick_params(axis="y", length=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)


# =====================================================================
# XGBoost (ensemble) — gradient-boosted trees
# =====================================================================
def _mk_xgb(cfg):
    return XGBRegressor(objective="reg:squarederror", tree_method="hist",
                        random_state=RANDOM_STATE, n_jobs=4, verbosity=0,
                        **cfg)

# Wider factorial grid: n_estimators x max_depth x learning_rate = 3 x 3 x 3 = 27
# (subsample/colsample/reg_lambda held fixed; trees stay shallow for ~200-row data)
XGB_GRID = [dict(n_estimators=n, max_depth=d, learning_rate=lr,
                 subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0)
            for n in (200, 400, 600)
            for d in (2, 3, 4)
            for lr in (0.03, 0.05, 0.10)]


def _tune_xgb(grid, X, y, n_splits=3):
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    best_s, best_c = np.inf, None
    for cfg in grid:
        rs = []
        for tr, va in kf.split(X):
            m = _mk_xgb(cfg); m.fit(X[tr], y[tr])
            rs.append(np.sqrt(mean_squared_error(y[va], m.predict(X[va]))))
        s = float(np.mean(rs))
        if s < best_s:
            best_s, best_c = s, cfg
    best = _mk_xgb(best_c); best.fit(X, y)
    return best


def tune_xgb(X, y):
    """Grid-search XGBoost by 3-fold CV RMSE, refit on full training set."""
    return _tune_xgb(XGB_GRID, X, y)


# --- shared seven-model comparison plots (both dataset scripts) -------
def plot_obs_vs_pred(title, out, fn):
    """Observed-vs-predicted scatter for all models in one panel.
    `out` maps model name -> {y_obs, y_pred, R2, ...}; keys starting with '_'
    (auxiliary arrays) are ignored."""
    fig, ax = plt.subplots(figsize=(7.0, 6.0))
    yo = next(v for k, v in out.items() if not k.startswith("_"))["y_obs"]
    ps = [v["y_pred"] for k, v in out.items() if not k.startswith("_")]
    mn = min(yo.min(), min(p.min() for p in ps))
    mx = max(yo.max(), max(p.max() for p in ps)); mar = (mx - mn) * 0.05
    for n in MODEL_NAMES:
        r = out[n]
        ax.scatter(r["y_obs"], r["y_pred"], s=40, alpha=0.6, color=COLORS[n],
                   marker=MARKERS[n], edgecolors="k", linewidths=0.3,
                   label=f"{n} (R²={r['R2']:.3f})")
    ax.plot([mn - mar, mx + mar], [mn - mar, mx + mar], "k--", lw=1.8, zorder=0)
    ax.set_xlabel(r"Observed $\log_{10}$(PVS)", fontsize=11)
    ax.set_ylabel(r"Predicted $\log_{10}$(PVS)", fontsize=11)
    ax.set_title(title, fontsize=11); ax.tick_params(labelsize=10)
    ax.legend(loc="upper left", fontsize=10)
    ax.grid(True, ls="--", lw=0.6, alpha=0.7)
    plt.tight_layout(); plt.savefig(fn, dpi=300, bbox_inches="tight"); plt.close()


def plot_residuals(title, out, fn):
    """Box plot of residuals (observed - predicted) per model."""
    fig, ax = plt.subplots(figsize=(10, 5.5))
    data, labels, cols = [], [], []
    for n in MODEL_NAMES:
        r = out[n]; data.append(r["y_obs"] - r["y_pred"]); labels.append(n); cols.append(COLORS[n])
    bp = ax.boxplot(data, tick_labels=labels, patch_artist=True, widths=0.5,
                    flierprops=dict(marker="o", markersize=3, alpha=0.4))
    for p, c in zip(bp["boxes"], cols):
        p.set_facecolor(c); p.set_alpha(0.55)
    ax.axhline(0, color="k", ls="--", lw=1)
    ax.set_ylabel(r"Residual $\log_{10}$(PVS)"); ax.set_title(title)
    ax.grid(True, axis="y", ls="--", lw=0.6, alpha=0.7)
    plt.tight_layout(); plt.savefig(fn, dpi=300, bbox_inches="tight"); plt.close()


def plot_summary(all_results, fn):
    """Two-panel RMSE/R^2 dot summary across all experimental conditions."""
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 7.2))
    for k, (ax, metric, xl) in enumerate(zip(axes, ["RMSE", "R2"],
                                  [r"RMSE $\log_{10}$(PVS)", r"$R^2$"])):
        groups = [(e.replace("RS |", "Random split —").replace("LOSO |", "LOSO —")
                    .replace("LOBO |", "LOBO —"),
                   {m: out[m][metric] for m in MODEL_NAMES}) for e, out in all_results]
        dot_rows(ax, groups, show_ylabels=(k == 0))
        ax.set_xlabel(xl, fontsize=10)
    plt.tight_layout(); plt.savefig(fn, dpi=300, bbox_inches="tight"); plt.close()
