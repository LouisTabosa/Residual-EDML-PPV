"""
=====================================================================
EXTENDED CORE — shared machinery for the extended analyses (scripts 10–19)
=====================================================================
Imported by scripts 10–19. It reuses, unchanged, the data
loading, feature specifications, hyperparameter grids and tuners of the
original pipeline (01_/02_ scripts and models.py), and adds:

  - extended metrics in physical PPV units (MAPE, under-prediction rate,
    under-prediction rate of an upper prediction bound)
  - classical empirical baselines: USBM, Ambraseys-Hendron, CMRI, and a
    two-regime (near/far) piecewise power law
  - the original input-feature EDML of Asteris & Armaghani (2025), in an
    original (4 empirical predictions only) and an augmented (base
    features + 4 empirical predictions) variant, with the empirical
    equations fitted inside each training fold
  - a generic fold evaluator returning pooled out-of-fold predictions for
    any roster of models under any list of (train, test) folds.

All fits are deterministic (RANDOM_STATE = 42).
=====================================================================
"""
import importlib
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

from models import RANDOM_STATE, metrics, mahalanobis_mask, tune_xgb, empirical_ols, AttenuationOLS

warnings.filterwarnings("ignore")

D1 = importlib.import_module("01_dataset01_analysis")
D2 = importlib.import_module("02_dataset02_analysis")

Z95 = stats.norm.ppf(0.95)   # one-sided 95% upper bound

# =====================================================================
# Datasets
# =====================================================================
def load_dataset(name):
    """Return a dict describing Dataset I ('DI') or II ('DII') exactly as
    modelled in the manuscript (Mahalanobis outliers removed)."""
    if name == "DI":
        df = D1.load_data()
        out = mahalanobis_mask(np.log10(df[["D", "Q", "PVS"]].values), p=0.01)
        df = df.loc[~out].reset_index(drop=True)
        return dict(name="DI", df=df, y=np.log10(df["PVS"].values),
                    D=df["D"].values, Q=df["Q"].values,
                    groups=df["Quarry"].values, group_label="LOSO",
                    feats={"base": D1.FEAT_BASE, "base+LL": D1.FEAT_LL},
                    emp_d_lin=False,
                    tune_ann=lambda X, y: D1.tune_ann(X, y)[0],
                    tune_svr=lambda X, y: D1.tune_svr(X, y)[0],
                    rs_stratify=df["Quarry"].astype("category").cat.codes.values)
    if name == "DII":
        df = D2.load_data()
        out = mahalanobis_mask(np.log10(df[["Dist", "Qret", "PVS"]].values), p=0.01)
        df = df.loc[~out].reset_index(drop=True)
        return dict(name="DII", df=df, y=np.log10(df["PVS"].values),
                    D=df["Dist"].values, Q=df["Qret"].values,
                    groups=df["BlastID"].values, group_label="LOBO",
                    feats={"base": D2.FEAT_BASE, "base+coords": D2.FEAT_COORDS},
                    emp_d_lin=True,
                    tune_ann=D2.tune_ann, tune_svr=D2.tune_svr,
                    rs_stratify=None)
    raise ValueError(name)


def rs_folds(ds):
    """The manuscript's single 70/30 random split, as a one-element fold list."""
    idx = np.arange(len(ds["y"]))
    tr, te = train_test_split(idx, test_size=0.30, stratify=ds["rs_stratify"],
                              random_state=RANDOM_STATE)
    return [(tr, te)]


def group_folds(groups):
    """Leave-one-group-out folds (LOSO/LOBO), groups in sorted order."""
    groups = np.asarray(groups)
    return [(np.where(groups != g)[0], np.where(groups == g)[0])
            for g in np.unique(groups)]

# =====================================================================
# Metrics in physical units
# =====================================================================
def metrics_ext(y_log, yp_log, sigma=None):
    """log10-space R2/RMSE/MAE plus physical-PPV metrics:
    MAPE (%) on PPV in mm/s, the under-prediction rate P(PPV_pred < PPV_obs),
    and, when the per-sample predictive sigma (log10) is given, the
    under-prediction rate of the one-sided 95% upper bound."""
    m = metrics(y_log, yp_log)
    P, Ph = 10.0 ** y_log, 10.0 ** yp_log
    ape = 100.0 * np.abs(P - Ph) / P
    m["MAPE"] = float(np.mean(ape))
    m["MdAPE"] = float(np.median(ape))
    m["Under"] = float(np.mean(Ph < P))
    if sigma is not None:
        m["Under95"] = float(np.mean(10.0 ** (yp_log + Z95 * sigma) < P))
    return m

# =====================================================================
# Empirical equations (all fitted by OLS on the training fold)
# =====================================================================
class _Lin:
    """OLS on a design built by `design(D, Q, extra)`; predicts log10 PPV."""
    def __init__(self, design):
        self.design = design
    def fit(self, D, Q, y, extra=None):
        self.m = LinearRegression().fit(self.design(D, Q, extra), y); return self
    def predict(self, D, Q, extra=None):
        return self.m.predict(self.design(D, Q, extra))

def usbm():                 # log PPV = b0 - B log(D / Q^1/2)
    return _Lin(lambda D, Q, e: np.log10(D / np.sqrt(Q))[:, None])

def ambraseys_hendron():    # log PPV = b0 - B log(D / Q^1/3)
    return _Lin(lambda D, Q, e: np.log10(D / np.cbrt(Q))[:, None])

def general_predictor():    # log PPV = b0 + A log Q - B log D  (Asteris Eq. 3)
    return _Lin(lambda D, Q, e: np.column_stack([np.log10(Q), np.log10(D)]))


class CMRI:
    """PPV = n + k (D/sqrt(Q))^-1, fitted by OLS in linear PPV space.
    Predictions are floored at a small positive value before taking log10."""
    def fit(self, D, Q, y, extra=None):
        X = (np.sqrt(Q) / D)[:, None]
        self.m = LinearRegression().fit(X, 10.0 ** y)
        self.floor = 0.5 * float(np.min(10.0 ** y)); return self
    def predict(self, D, Q, extra=None):
        p = self.m.predict((np.sqrt(Q) / D)[:, None])
        return np.log10(np.maximum(p, self.floor))


class Piecewise:
    """Two-regime power law: the manuscript's decoupled empirical form
    (log Q, log D [, D]) fitted separately for SD < sd_cut and SD >= sd_cut.
    A regime with fewer than `min_n` training records falls back to the global fit."""
    def __init__(self, sd_cut, d_lin, min_n=10):
        self.cut, self.d_lin, self.min_n = sd_cut, d_lin, min_n
    def _X(self, D, Q):
        cols = [np.log10(Q), np.log10(D)] + ([D] if self.d_lin else [])
        return np.column_stack(cols)
    def fit(self, D, Q, y, extra=None):
        X, near = self._X(D, Q), D / np.sqrt(Q) < self.cut
        mk = (lambda: AttenuationOLS(2)) if self.d_lin else LinearRegression   # gamma >= 0
        self.glob = mk().fit(X, y)
        self.sub = {}
        for key, m in (("near", near), ("far", ~near)):
            self.sub[key] = (mk().fit(X[m], y[m])
                             if m.sum() >= self.min_n else self.glob)
        return self
    def predict(self, D, Q, extra=None):
        X, near = self._X(D, Q), D / np.sqrt(Q) < self.cut
        p = np.empty(len(D))
        if near.any():    p[near] = self.sub["near"].predict(X[near])
        if (~near).any(): p[~near] = self.sub["far"].predict(X[~near])
        return p


ASTERIS_EQS = {"USBM": usbm, "CMRI": CMRI, "General": general_predictor,
               "A-H": ambraseys_hendron}


def asteris_features(D_tr, Q_tr, y_tr, D_te, Q_te):
    """In-fold EDML input features (Asteris & Armaghani 2025): the log10 PPV
    predictions of the four empirical equations, fitted on the training fold
    only and evaluated on both partitions."""
    ftr, fte = [], []
    for mk in ASTERIS_EQS.values():
        e = mk().fit(D_tr, Q_tr, y_tr)
        ftr.append(e.predict(D_tr, Q_tr)); fte.append(e.predict(D_te, Q_te))
    return np.column_stack(ftr), np.column_stack(fte)

# =====================================================================
# Model roster
# =====================================================================
BASE7 = ["Empirical", "ANN", "SVR", "XGBoost", "ANN+EDML", "SVR+EDML", "XGBoost+EDML"]
BASELINES = ["USBM", "A-H", "CMRI", "Piecewise"]
EDML_INPUT = ["ANN+EDMLin", "SVR+EDMLin", "XGBoost+EDMLin",
              "ANN+EDMLin+base", "SVR+EDMLin+base", "XGBoost+EDMLin+base"]


def _fit_fold(ds, feat, tr, te, roster, sd_cut):
    """Fit every model of `roster` on rows `tr` and predict rows `te`.
    Returns {model: (pred_te, sigma_train)} where sigma_train is the std of
    the model's training residuals (log10), used for the 95% upper bound."""
    df, y, D, Q = ds["df"], ds["y"], ds["D"], ds["Q"]
    Xml, Xemp = df[feat.cols_ml].values, df[feat.cols_emp].values
    learners = {"ANN": ds["tune_ann"], "SVR": ds["tune_svr"], "XGBoost": tune_xgb}
    res = {}

    def put(name, model_tr_pred, model_te_pred, y_tr=y[tr]):
        res[name] = (model_te_pred, float(np.std(y_tr - model_tr_pred, ddof=1)))

    need_emp = any(m == "Empirical" or m.endswith("+EDML") for m in roster)
    if need_emp:
        emp = empirical_ols(feat.cols_emp).fit(Xemp[tr], y[tr])
        pe_tr, pe_te = emp.predict(Xemp[tr]), emp.predict(Xemp[te])
        if "Empirical" in roster: put("Empirical", pe_tr, pe_te)
        r_tr = y[tr] - pe_tr

    for L, fit in learners.items():
        if L in roster:
            m = fit(Xml[tr], y[tr]); put(L, m.predict(Xml[tr]), m.predict(Xml[te]))
        if f"{L}+EDML" in roster:
            m = fit(Xml[tr], r_tr)
            put(f"{L}+EDML", pe_tr + m.predict(Xml[tr]), pe_te + m.predict(Xml[te]))

    bl = {"USBM": usbm, "A-H": ambraseys_hendron, "CMRI": CMRI,
          "Piecewise": lambda: Piecewise(sd_cut, ds["emp_d_lin"])}
    for name, mk in bl.items():
        if name in roster:
            e = mk().fit(D[tr], Q[tr], y[tr])
            put(name, e.predict(D[tr], Q[tr]), e.predict(D[te], Q[te]))

    if any(m in roster for m in EDML_INPUT):
        Ftr, Fte = asteris_features(D[tr], Q[tr], y[tr], D[te], Q[te])
        for L, fit in learners.items():
            if f"{L}+EDMLin" in roster:
                m = fit(Ftr, y[tr]); put(f"{L}+EDMLin", m.predict(Ftr), m.predict(Fte))
            if f"{L}+EDMLin+base" in roster:
                Atr, Ate = np.column_stack([Xml[tr], Ftr]), np.column_stack([Xml[te], Fte])
                m = fit(Atr, y[tr]); put(f"{L}+EDMLin+base", m.predict(Atr), m.predict(Ate))
    return res


def evaluate(ds, feat, folds, roster, sd_cut=10.0, n_jobs=-1):
    """Pool out-of-fold predictions of `roster` over `folds`.
    Folds run in parallel (each is independent and seeded, so the result is
    identical to a serial run). Returns (te_idx, {model: {"y_pred", "sigma"}})
    with predictions aligned to te_idx (the concatenated test indices)."""
    from joblib import Parallel, delayed
    fits = Parallel(n_jobs=n_jobs if len(folds) > 1 else 1)(
        delayed(_fit_fold)(ds, feat, tr, te, roster, sd_cut) for tr, te in folds)
    te_all, acc = [], {m: ([], []) for m in roster}
    for (tr, te), r in zip(folds, fits):
        te_all.append(te)
        for m in roster:
            acc[m][0].append(r[m][0]); acc[m][1].append(np.full(len(te), r[m][1]))
    te_idx = np.concatenate(te_all)
    return te_idx, {m: {"y_pred": np.concatenate(acc[m][0]),
                        "sigma": np.concatenate(acc[m][1])} for m in roster}


def score_table(ds, te_idx, preds, label, mask=None):
    """Long-format metrics table for one evaluated condition."""
    y = ds["y"][te_idx]
    keep = np.ones(len(y), bool) if mask is None else mask
    rows = []
    for m, p in preds.items():
        rows.append({"condition": label, "model": m, "n": int(keep.sum()),
                     **{k: round(v, 4) for k, v in
                        metrics_ext(y[keep], p["y_pred"][keep], p["sigma"][keep]).items()}})
    return pd.DataFrame(rows)


# =====================================================================
# Synthetic datasets in the same dict format (Scenarios C and D)
# =====================================================================
from types import SimpleNamespace as _NS
SY = importlib.import_module("synthetic_study")


def _synthetic_ds(name, df, groups, group_label, xy_cols):
    df = df.copy()
    df["logD"], df["logQ"] = np.log10(df["D"]), np.log10(df["Q"])
    df["logSD"] = np.log10(df["D"] / np.sqrt(df["Q"]))
    base = _NS(name="base", cols_ml=["logD", "logQ", "logSD"], cols_emp=["logD", "logQ"])
    sp = _NS(name="base+coords", cols_ml=base.cols_ml + xy_cols,
             cols_emp=base.cols_emp + xy_cols)
    return dict(name=name, df=df, y=df["y"].values, D=df["D"].values, Q=df["Q"].values,
                groups=np.asarray(groups), group_label=group_label,
                feats={"base": base, "base+coords": sp}, emp_d_lin=False,
                tune_ann=SY.tune_ann, tune_svr=SY.tune_svr,
                rs_stratify=np.asarray(groups))


def load_synthetic_C():
    """Scenario C of the manuscript (10 sites, discrete per-site offsets)."""
    df = SY.gen_C()
    return _synthetic_ds("SynC", df, df["site"].values, "LOSO", ["x_coord", "y_coord"])


# Scenario D: one region whose geology varies SMOOTHLY in space. Each blast
# has a source position (xs, ys) in a 1 km x 1 km region; the site constant and the
# distance exponent both follow smooth spatial gradients, so the coordinates carry
# genuine, interpolable geological information (the Dataset II mechanism), unlike
# the discrete site labels of Scenario C.
def offset_field(x, y):
    return 0.20 * (x - 0.5) / 0.5 + 0.10 * np.sin(np.pi * y)        # log10 units

def exponent_field(x, y):
    return B_TRUE_D + 0.25 * (y - 0.5) / 0.5                          # distance exponent b(x, y)

B_TRUE_D = SY.B_TRUE


def gen_D(n_blasts=30, n_per=7, seed=RANDOM_STATE):
    rng = np.random.default_rng(seed)
    rows = []
    for k in range(n_blasts):
        xs, ys = rng.uniform(0, 1, 2)
        D = 10.0 ** rng.uniform(np.log10(50), np.log10(1000), n_per)
        Q = np.full(n_per, 10.0 ** rng.uniform(np.log10(50), np.log10(500)))  # one charge per blast
        y = (np.log10(SY.C_TRUE) + SY.A_TRUE * np.log10(Q)
             - exponent_field(xs, ys) * np.log10(D) + offset_field(xs, ys)
             + rng.normal(0, SY.SIGMA_LOG10, n_per))
        for i in range(n_per):
            rows.append(dict(blast=k, D=D[i], Q=Q[i], y=y[i], xs=xs, ys=ys))
    return pd.DataFrame(rows)


def load_synthetic_D():
    df = gen_D()
    return _synthetic_ds("SynD", df, df["blast"].values, "LOBO", ["xs", "ys"])


# =====================================================================
# Fitted-model access (for interpretability / physical-consistency checks)
# =====================================================================
def fit_all(ds, feat, tr, roster=BASE7):
    """Fit the seven models on rows `tr` and return {model: predict(Xml, Xemp)}
    so that callers can query them on modified inputs (ALE, ICE, perturbations)."""
    df, y = ds["df"], ds["y"]
    Xml, Xemp = df[feat.cols_ml].values[tr], df[feat.cols_emp].values[tr]
    yt = y[tr]
    emp = empirical_ols(feat.cols_emp).fit(Xemp, yt)
    r = yt - emp.predict(Xemp)
    tuner = {"ANN": ds["tune_ann"], "SVR": ds["tune_svr"], "XGBoost": tune_xgb}
    f = {"Empirical": lambda A, E, m=emp: m.predict(E)}
    for L, t in tuner.items():
        if L in roster:
            m = t(Xml, yt); f[L] = lambda A, E, m=m: m.predict(A)
        if f"{L}+EDML" in roster:
            m = t(Xml, r); f[f"{L}+EDML"] = lambda A, E, m=m, e=emp: e.predict(E) + m.predict(A)
    return {k: v for k, v in f.items() if k in roster}


def rebuild_features(ds, df):
    """Recompute the derived columns of a (possibly perturbed) copy of the
    dataset frame from its primary D / Q columns, consistently with load_data()."""
    df = df.copy()
    if ds["name"] == "DI":
        df["logD"], df["logQ"] = np.log10(df["D"]), np.log10(df["Q"])
        df["SD"] = df["D"] / np.sqrt(df["Q"]); df["logSD"] = np.log10(df["SD"])
    elif ds["name"] == "DII":
        df["logDist"], df["logQret"] = np.log10(df["Dist"]), np.log10(df["Qret"])
        df["SD"] = df["Dist"] / np.sqrt(df["Qret"]); df["logSD"] = np.log10(df["SD"])
        df["logQtot"] = np.log10(df["Qtot"])
    else:
        df["logD"], df["logQ"] = np.log10(df["D"]), np.log10(df["Q"])
        df["logSD"] = np.log10(df["D"] / np.sqrt(df["Q"]))
    return df


def dq_cols(ds):
    """Names of the primary distance / charge-per-delay columns."""
    return ("Dist", "Qret") if ds["name"] == "DII" else ("D", "Q")
