"""
=====================================================================
SCRIPT 12 — Few-shot recalibration at an unseen site
=====================================================================
LOSO is a zero-shot worst case. Here, for each held-out site, k records of
that site (k = 0, 1, 2, 3, 5) are revealed as local calibration data and the
remaining records of the site are predicted. Strategies:

  offset    : the LOSO-trained model is kept and its prediction is shifted by
              the mean calibration residual (for the empirical and EDML
              models this is exactly re-fitting the anchor intercept while
              the learned residual is retained; for the plain learners it is
              the same post-hoc bias correction, applied for a fair contrast)
  retrain   : the model is re-fitted on training sites + k local records,
              hyperparameters fixed at those selected in the LOSO fold
  emp-full  : (empirical / EDML) the empirical anchor is re-fitted on
              training sites + k local records, residual learner retained

Each (site, k) is repeated over R random draws of the calibration records;
every strategy sees the same draws. Pooled R2/RMSE over all test records.
Datasets: Dataset I (base, base+LL) and Scenario C (base, base+coords).
Outputs (outputs/Extended/): few_shot.csv
=====================================================================
"""
import os

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.linear_model import LinearRegression

import extended_core as rc
from models import RANDOM_STATE, metrics, tune_xgb, empirical_ols

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs", "Extended")
os.makedirs(OUT, exist_ok=True)

KS = (0, 1, 2, 3, 5)
R = 20
LEARNERS = ("ANN", "SVR", "XGBoost")


def site_fold(ds, feat, site, seed):
    """Fit the LOSO models for one held-out site; return the per-strategy
    predictions for every (k, draw) on that site's non-calibration records."""
    df, y = ds["df"], ds["y"]
    Xml, Xe = df[feat.cols_ml].values, df[feat.cols_emp].values
    te = np.where(ds["groups"] == site)[0]
    tr = np.where(ds["groups"] != site)[0]
    tuner = {"ANN": ds["tune_ann"], "SVR": ds["tune_svr"], "XGBoost": tune_xgb}

    emp = empirical_ols(feat.cols_emp).fit(Xe[tr], y[tr])
    r_tr = y[tr] - emp.predict(Xe[tr])
    plain = {L: tuner[L](Xml[tr], y[tr]) for L in LEARNERS}
    resid = {L: tuner[L](Xml[tr], r_tr) for L in LEARNERS}

    # zero-shot predictions on all held-out records
    pe = emp.predict(Xe[te])
    base = {"Empirical": pe}
    for L in LEARNERS:
        base[L] = plain[L].predict(Xml[te])
        base[f"{L}+EDML"] = pe + resid[L].predict(Xml[te])

    rng = np.random.default_rng(RANDOM_STATE + seed)   # stable per-site stream
    out = []
    for k in KS:
        for r in range(R if k > 0 else 1):
            cal = rng.choice(len(te), size=k, replace=False) if k else np.array([], int)
            ev = np.setdiff1d(np.arange(len(te)), cal)
            yc, ye = y[te][cal], y[te][ev]
            rec = lambda strat, model, p: out.append(
                dict(site=site, k=k, draw=r, strategy=strat, model=model,
                     y_obs=ye, y_pred=p))
            # offset (anchor-intercept) recalibration
            for m, p in base.items():
                shift = float(np.mean(yc - p[cal])) if k else 0.0
                rec("offset", m, p[ev] + shift)
            if k == 0:
                continue
            tr2 = np.concatenate([tr, te[cal]])
            # retrain with fixed hyperparameters on training sites + local records
            for L in LEARNERS:
                m2 = clone(plain[L]).fit(Xml[tr2], y[tr2])
                rec("retrain", L, m2.predict(Xml[te][ev]))
            # re-fit the empirical anchor on tr + local records; residual retained
            emp2 = empirical_ols(feat.cols_emp).fit(Xe[tr2], y[tr2])
            pe2 = emp2.predict(Xe[te][ev])
            rec("emp-full", "Empirical", pe2)
            for L in LEARNERS:
                rec("emp-full", f"{L}+EDML", pe2 + resid[L].predict(Xml[te][ev]))
    return out


def run(ds):
    rows = []
    for fname, feat in ds["feats"].items():
        print(f"[{ds['name']}] few-shot | {fname}", flush=True)
        res = Parallel(n_jobs=-1)(delayed(site_fold)(ds, feat, s, i)
                                  for i, s in enumerate(np.unique(ds["groups"])))
        recs = pd.DataFrame([r for site in res for r in site])
        # pool over sites within each (strategy, model, k, draw), then average draws
        for (st, m, k, d), g in recs.groupby(["strategy", "model", "k", "draw"]):
            met = metrics(np.concatenate(g["y_obs"].values), np.concatenate(g["y_pred"].values))
            rows.append(dict(dataset=ds["name"], features=fname, strategy=st,
                             model=m, k=k, draw=d, **met))
    t = pd.DataFrame(rows)
    agg = (t.groupby(["dataset", "features", "strategy", "model", "k"])
             .agg(R2=("R2", "mean"), R2_sd=("R2", "std"),
                  RMSE=("RMSE", "mean"), RMSE_sd=("RMSE", "std")).reset_index())
    print(agg[agg.strategy == "offset"].pivot_table(index=["features", "model"],
          columns="k", values="R2").round(3).to_string(), flush=True)
    return agg


if __name__ == "__main__":
    tabs = [run(rc.load_dataset("DI")), run(rc.load_synthetic_C())]
    pd.concat(tabs, ignore_index=True).to_csv(f"{OUT}/few_shot.csv", index=False)
