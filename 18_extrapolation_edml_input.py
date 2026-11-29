"""
=====================================================================
SCRIPT 18 — Residual vs input-feature EDML under extrapolation
=====================================================================
Synthetic Scenario B (same generator, seed and split as the manuscript):
in-range 70/30 random split and near->far extrapolation (train D < median,
test D >= median). The roster adds the classical baselines and the
input-feature EDML of Asteris & Armaghani (2025), original and augmented,
to the seven original models. This isolates the property the residual
formulation is designed for: reversion to the physics baseline out of range.

Outputs (outputs/Extended/): extrap_edml_input.csv
=====================================================================
"""
import os
from types import SimpleNamespace as NS

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

import extended_core as rc
from models import RANDOM_STATE

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs", "Extended")
os.makedirs(OUT, exist_ok=True)
ROSTER = rc.BASE7 + ["USBM", "A-H"] + rc.EDML_INPUT


def main():
    D, Q, y = rc.SY.gen_AB(attenuation=True)
    df = pd.DataFrame(dict(D=D, Q=Q, y=y, logD=np.log10(D), logQ=np.log10(Q),
                           SD=D / np.sqrt(Q)))
    feat = NS(name="base", cols_ml=["logD", "logQ", "D", "SD"], cols_emp=["logQ", "logD"])
    ds = dict(name="SynB", df=df, y=y, D=D, Q=Q, emp_d_lin=False,
              tune_ann=rc.SY.tune_ann, tune_svr=rc.SY.tune_svr)
    idx = np.arange(len(y))
    tr, te = train_test_split(idx, test_size=0.30, random_state=RANDOM_STATE)
    med = np.median(D)
    folds = {"in-range (RS 70/30)": [(tr, te)],
             "extrapolation (D<med -> D>=med)": [(np.where(D < med)[0], np.where(D >= med)[0])]}
    tabs = []
    for lab, f in folds.items():
        print(f"[SynB] {lab}", flush=True)
        t, p = rc.evaluate(ds, feat, f, ROSTER)
        tabs.append(rc.score_table(ds, t, p, lab))
    res = pd.concat(tabs, ignore_index=True)
    res.to_csv(f"{OUT}/extrap_edml_input.csv", index=False)
    print(res.pivot(index="model", columns="condition", values="R2").loc[ROSTER].round(3).to_string())


if __name__ == "__main__":
    main()
