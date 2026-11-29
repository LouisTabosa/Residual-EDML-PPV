"""
=====================================================================
SCRIPT 10 — Extended benchmark
=====================================================================
Re-runs the four experimental conditions of each field dataset
(random split / group-aware CV  x  base / spatial features) with an
extended model roster:

  - the seven original models (identical numbers to the manuscript);
  - classical empirical baselines USBM and Ambraseys-Hendron, plus CMRI
    and a two-regime piecewise power law at SD = 9.4
  - the original input-feature EDML (Asteris & Armaghani 2025), in original
    and augmented versions, for ANN / SVR / XGBoost

and reports physical-unit metrics (MAPE, MdAPE, under-prediction rate,
under-prediction rate of the 95% upper bound)
plus, for Dataset II, the near/far breakdown at SD_cut = 9.4 and 10.

Outputs (outputs/Extended/):
  ext_benchmark_<DS>.csv      all models x conditions x metrics
  ext_nearfar_DII.csv         Dataset II near/far breakdown
  preds_<DS>.pkl              pooled out-of-fold predictions (cache)
=====================================================================
"""
import os
import pickle
import sys

import numpy as np
import pandas as pd

import extended_core as rc

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs", "Extended")
os.makedirs(OUT, exist_ok=True)

SD_BREAK = 9.4
ROSTER = rc.BASE7 + rc.BASELINES + rc.EDML_INPUT


def run(name):
    ds = rc.load_dataset(name)
    cache, tables, nf = {}, [], []
    for fname, feat in ds["feats"].items():
        for proto, folds in (("RS", rc.rs_folds(ds)),
                             (ds["group_label"], rc.group_folds(ds["groups"]))):
            label = f"{proto} | {fname}"
            print(f"[{name}] {label}  ({len(folds)} folds)", flush=True)
            te, preds = rc.evaluate(ds, feat, folds, ROSTER, sd_cut=SD_BREAK)
            cache[label] = (te, preds)
            tables.append(rc.score_table(ds, te, preds, label))
            if name == "DII":
                SD = (ds["D"] / np.sqrt(ds["Q"]))[te]
                for cut in (SD_BREAK, 10.0):
                    for reg, m in (("near", SD < cut), ("far", SD >= cut)):
                        t = rc.score_table(ds, te, preds, label, mask=m)
                        t["regime"], t["sd_cut"] = reg, cut
                        nf.append(t)
    res = pd.concat(tables, ignore_index=True)
    res.to_csv(f"{OUT}/ext_benchmark_{name}.csv", index=False)
    if nf:
        pd.concat(nf, ignore_index=True).to_csv(f"{OUT}/ext_nearfar_{name}.csv", index=False)
    with open(f"{OUT}/preds_{name}.pkl", "wb") as fh:
        pickle.dump(cache, fh)
    print(res.pivot(index="model", columns="condition", values="R2")
             .loc[ROSTER].to_string(), flush=True)


if __name__ == "__main__":
    for n in (sys.argv[1:] or ["DI", "DII"]):
        run(n)
