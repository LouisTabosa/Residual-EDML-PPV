"""
=====================================================================
SCRIPT 11 — Spatial block cross-validation and Scenario D
=====================================================================
Spatial block CV holds out contiguous spatial blocks made of WHOLE groups
(quarries or blasts), so a test block is spatially separated from the
training data, which is stricter than leave-one-group-out:

  Dataset I   : leave-one-city-out (Ibadan / Abeokuta, 2 blocks) and
                3 k-means blocks of the quarry coordinates
  Dataset II  : 5 k-means blocks of the blast source coordinates (Xd, Yd)
  Scenario C  : 3 k-means blocks of the site coordinates
  Scenario D  : smooth-geology single-region scenario, run under
                random split, leave-one-blast-out and 4 k-means blocks

Blocks are formed by k-means (seeded) on one coordinate pair per group.
Outputs (outputs/Extended/): block_cv.csv, block_assignment_<DS>.csv
=====================================================================
"""
import os

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

import extended_core as rc
from models import RANDOM_STATE

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs", "Extended")
os.makedirs(OUT, exist_ok=True)


def kmeans_blocks(groups, xy, k):
    """Assign every record to one of k spatial blocks, clustering one
    coordinate pair per group so that groups are never split."""
    g = pd.DataFrame({"g": groups, "x": xy[:, 0], "y": xy[:, 1]})
    cent = g.groupby("g")[["x", "y"]].mean()
    lab = KMeans(k, n_init=20, random_state=RANDOM_STATE).fit_predict(
        (cent - cent.mean()) / cent.std())
    return g["g"].map(dict(zip(cent.index, lab))).values


def run_protocols(ds, protocols):
    rows = []
    for fname, feat in ds["feats"].items():
        for plabel, blocks in protocols.items():
            folds = rc.rs_folds(ds) if blocks is None else rc.group_folds(blocks)
            print(f"[{ds['name']}] {plabel} | {fname} ({len(folds)} folds)", flush=True)
            te, p = rc.evaluate(ds, feat, folds, rc.BASE7)
            rows.append(rc.score_table(ds, te, p, f"{plabel} | {fname}"))
    t = pd.concat(rows, ignore_index=True)
    t.insert(0, "dataset", ds["name"])
    print(t.pivot(index="model", columns="condition", values="R2").loc[rc.BASE7].round(3)
          .to_string(), flush=True)
    return t


def main():
    tables = []

    ds = rc.load_dataset("DI")
    df = ds["df"]
    b3 = kmeans_blocks(ds["groups"], df[["Lat", "Lon"]].values, 3)
    pd.DataFrame({"Quarry": df["Quarry"], "City": df["City"], "block3": b3}) \
        .drop_duplicates().to_csv(f"{OUT}/block_assignment_DI.csv", index=False)
    tables.append(run_protocols(ds, {"LOCO (city)": df["City"].values,
                                     "Block-3": b3}))

    ds = rc.load_dataset("DII")
    df = ds["df"]
    b5 = kmeans_blocks(ds["groups"], df[["Xd", "Yd"]].values, 5)
    pd.DataFrame({"BlastID": df["BlastID"], "block5": b5}).drop_duplicates() \
        .to_csv(f"{OUT}/block_assignment_DII.csv", index=False)
    tables.append(run_protocols(ds, {"Block-5": b5}))

    ds = rc.load_synthetic_C()
    b3 = kmeans_blocks(ds["groups"], ds["df"][["x_coord", "y_coord"]].values, 3)
    tables.append(run_protocols(ds, {"Block-3": b3}))

    ds = rc.load_synthetic_D()
    b4 = kmeans_blocks(ds["groups"], ds["df"][["xs", "ys"]].values, 4)
    tables.append(run_protocols(ds, {"RS": None, "LOBO": ds["groups"], "Block-4": b4}))

    pd.concat(tables, ignore_index=True).to_csv(f"{OUT}/block_cv.csv", index=False)


if __name__ == "__main__":
    main()
