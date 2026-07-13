"""
=====================================================================
SYNTHETIC STUDY — controlled-conditions validation (PPV / EDML study)
=====================================================================
Self-contained companion to the two real-data scripts. Compares the
same seven models — Empirical, ANN, SVR, XGBoost, ANN+EDML, SVR+EDML,
XGBoost+EDML — under physics-consistent synthetic data where the
ground truth is known.

Scenario A — pure geometric spreading:
    PPV = C * Q^a * D^(-b) * noise
  The power-law empirical model is correctly specified, so no
  data-driven model (incl. the ensemble) should beat it.

Scenario B — with material attenuation:
    PPV = C * Q^a * D^(-b) * exp(-gamma * D) * noise
  The empirical baseline is structurally incomplete (missing the
  exp(-gamma*D) term). Models with access to raw D — and especially the
  EDML residual learners anchored on the empirical prediction — should
  recover the missing structure.

Scenario B (extrapolation) — train near (D < median), test far
  (D >= median). The mild mis-specification is nearly invisible under a
  random split but is exposed out of range: the empirical model carries
  its inflated distance exponent beyond the training range, whereas the
  learners with access to raw D transfer.

Scenario C — multi-site: a controlled reproduction of the
  spatial-leakage phenomenon observed on Dataset I. K sites each carry
  a private geology offset and a coordinate pair. Under a random split
  the coordinates leak site identity (high-capacity models inflate
  their R^2); under leave-one-site-out the held-out coordinates are
  novel, so coordinate-reliant models fail to transfer while the
  parsimonious empirical model stays stable.
=====================================================================
"""
import os
import time
import warnings

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

from models import (RANDOM_STATE, MODEL_NAMES, COLORS, MARKERS, metrics,
                    make_ann, make_svr, tune, bar_offsets, tune_xgb, dot_rows)

warnings.filterwarnings("ignore")
np.random.seed(RANDOM_STATE)

HERE     = os.path.dirname(os.path.abspath(__file__))
OUT_DIR  = os.path.join(HERE, "outputs", "Synthetic")
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12,
    "axes.labelsize": 13, "axes.titlesize": 13, "legend.fontsize": 9,
    "xtick.labelsize": 10, "ytick.labelsize": 10, "figure.dpi": 150})

# True generative parameters (physical convention: PPV = C Q^a D^-b exp(-gamma D)).
# GAMMA_TRUE = 0.001 /m corresponds to a quality factor Q ~ 38 via alpha = pi*f/(Q*v)
# (f ~ 30 Hz, v ~ 2500 m/s) -- a physically defensible weathered-rock value. A much
# stronger coefficient would be unrealistic (0.005 /m would imply Q ~ 7.5, i.e. 4+
# orders of anelastic loss at 2 km) and would anyway be largely absorbed by the
# geometric power law, since log(D) and D are nearly collinear over a bounded
# distance range (the geometric-spreading / anelastic-Q trade-off; Kotha et al. 2016).
C_TRUE, A_TRUE, B_TRUE, GAMMA_TRUE = 1200.0, 0.8, 1.6, 0.001
SIGMA_LOG10 = 0.20   # multiplicative noise std in log10(PPV); ~ real PPV-fit scatter

# =====================================================================
# Compact ANN / SVR tuning (mirrors the real-data scripts' machinery)
# =====================================================================
# Hyperparameter grids (kept local). Factory (make_ann/make_svr), grid-search
# loop (tune) and metrics are shared in models.py.
# Wider factorial grid: 4 architectures x 3 L2-regularisations x 2 activations = 24
ANN_GRID = [dict(hidden_layer_sizes=h, alpha=a, learning_rate_init=1e-3, activation=act, batch_size=32)
            for h in ((16,), (32,), (64,), (32,16))
            for a in (1e-4, 1e-3, 1e-2)
            for act in ("relu", "tanh")]
# Wider factorial grid: C x epsilon x gamma = 5 x 3 x 3 = 45 (literature-common ranges)
SVR_GRID = [dict(C=C, epsilon=eps, gamma=g)
            for C in (0.1, 1.0, 10.0, 100.0, 1000.0)
            for eps in (0.01, 0.05, 0.10)
            for g in ("scale", 0.1, 1.0)]

# Thin wrappers over the shared tuner (ANN uses 2000 iterations for both the
# inner CV and the refit here).
def tune_ann(X, y):
    return tune(ANN_GRID, X, y, lambda c: make_ann(c, 2000), lambda c: make_ann(c, 2000))
def tune_svr(X, y):
    return tune(SVR_GRID, X, y, make_svr, make_svr)

# =====================================================================
# Seven-model comparison on a single train/test split
# =====================================================================
def run_seven(Xemp_tr, Xemp_te, Xml_tr, Xml_te, ytr, yte):
    """Fit and score all seven models on one train/test split (nested-CV tuning).
    Each entry also keeps the fitted estimator (``model``) and an ``is_edml`` flag
    so the fit-curve plots can redraw any model along a distance grid."""
    afit, sfit, xfit = tune_ann, tune_svr, tune_xgb

    out = {}
    t0 = time.perf_counter()
    emp = LinearRegression().fit(Xemp_tr, ytr)
    pe_tr, pe_te = emp.predict(Xemp_tr), emp.predict(Xemp_te)
    out["Empirical"] = {**metrics(yte, pe_te), "y_pred": pe_te,
                        "time_s": time.perf_counter() - t0,
                        "model": emp, "is_edml": False}
    res_tr = ytr - pe_tr

    t0 = time.perf_counter()
    ann = afit(Xml_tr, ytr); out["ANN"] = {**metrics(yte, ann.predict(Xml_te)), "y_pred": ann.predict(Xml_te), "time_s": time.perf_counter() - t0, "model": ann, "is_edml": False}
    t0 = time.perf_counter()
    svr = sfit(Xml_tr, ytr); out["SVR"] = {**metrics(yte, svr.predict(Xml_te)), "y_pred": svr.predict(Xml_te), "time_s": time.perf_counter() - t0, "model": svr, "is_edml": False}
    t0 = time.perf_counter()
    ae = afit(Xml_tr, res_tr); y_ae = pe_te + ae.predict(Xml_te)
    out["ANN+EDML"] = {**metrics(yte, y_ae), "y_pred": y_ae, "time_s": time.perf_counter() - t0, "model": ae, "is_edml": True}
    t0 = time.perf_counter()
    se = sfit(Xml_tr, res_tr); y_se = pe_te + se.predict(Xml_te)
    out["SVR+EDML"] = {**metrics(yte, y_se), "y_pred": y_se, "time_s": time.perf_counter() - t0, "model": se, "is_edml": True}
    t0 = time.perf_counter()
    xg = xfit(Xml_tr, ytr); out["XGBoost"] = {**metrics(yte, xg.predict(Xml_te)), "y_pred": xg.predict(Xml_te), "time_s": time.perf_counter() - t0, "model": xg, "is_edml": False}
    t0 = time.perf_counter()
    xe = xfit(Xml_tr, res_tr); y_xe = pe_te + xe.predict(Xml_te)
    out["XGBoost+EDML"] = {**metrics(yte, y_xe), "y_pred": y_xe, "time_s": time.perf_counter() - t0, "model": xe, "is_edml": True}
    return out

# =====================================================================
# Scenario A / B
# =====================================================================
def gen_AB(N=1000, D_max=2000.0, attenuation=False, seed=RANDOM_STATE):
    """Generate Scenario A/B data from PPV = C * Q^a * D^(-b) [* exp(-gamma*D)]
    with log-normal noise calibrated to Dataset I. attenuation=False gives the
    geometric-only Scenario A; True adds the anelastic term (Scenario B).
    Returns (D, Q, log10 PVS)."""
    rng = np.random.default_rng(seed)
    D = 10.0 ** rng.uniform(np.log10(50), np.log10(D_max), size=N)
    Q = 10.0 ** rng.uniform(np.log10(180), np.log10(1100), size=N)
    log10_true = (np.log10(C_TRUE) + A_TRUE*np.log10(Q) - B_TRUE*np.log10(D))
    if attenuation:
        log10_true = log10_true - (GAMMA_TRUE/np.log(10.0)) * D   # exp(-gamma D) -> log10
    y = log10_true + rng.normal(0, SIGMA_LOG10, size=N)
    return D, Q, y

def run_scenario_AB(attenuation, tag):
    """Fit and score the seven models on a 70/30 split of Scenario A (geometric
    only) or B (with anelastic exp(-gamma*D)); returns the per-model results."""
    D, Q, y = gen_AB(attenuation=attenuation)
    SD = D / np.sqrt(Q)
    Xemp = np.column_stack([np.log10(Q), np.log10(D)])              # power-law (no D term)
    Xml  = np.column_stack([np.log10(D), np.log10(Q), D, SD])       # raw D lets ML learn exp(-gamma D)
    idx = np.arange(len(y))
    itr, ite = train_test_split(idx, test_size=0.30, random_state=RANDOM_STATE)
    out = run_seven(Xemp[itr], Xemp[ite], Xml[itr], Xml[ite], y[itr], y[ite])

    print(f"\n[Scenario {tag}] attenuation={attenuation}")
    for m in MODEL_NAMES:
        print(f"  {m:13s} | R2={out[m]['R2']:+.4f} | RMSE={out[m]['RMSE']:.4f}")

    gamma_rec = None
    if attenuation:
        # recover gamma by adding a raw-D term to the OLS fit
        Xg = np.column_stack([np.log10(Q), np.log10(D), D])
        cD = LinearRegression().fit(Xg, y).coef_[2]
        gamma_rec = -cD * np.log(10.0)   # physical gamma in exp(-gamma D)
        print(f"  -> recovered gamma = {gamma_rec:+.6f} (true {GAMMA_TRUE})")
    return out, gamma_rec


def run_scenario_B_extrap():
    """Scenario B under EXTRAPOLATION: train on near distances (D < median),
    test on far distances (D >= median). With a realistic (small) gamma the
    empirical mis-specification is nearly invisible under a random split, but
    extrapolation exposes it: the empirical model carries its inflated distance
    exponent out of range, whereas the ML/EDML learners (which can see raw D)
    transfer. Same data/seed as Scenario B."""
    D, Q, y = gen_AB(attenuation=True)
    SD = D / np.sqrt(Q)
    Xemp = np.column_stack([np.log10(Q), np.log10(D)])
    Xml  = np.column_stack([np.log10(D), np.log10(Q), D, SD])
    med = np.median(D)
    tr, te = np.where(D < med)[0], np.where(D >= med)[0]
    out = run_seven(Xemp[tr], Xemp[te], Xml[tr], Xml[te], y[tr], y[te])
    print("\n[Scenario B - EXTRAPOLATION: train D<median, test D>=median]")
    for m in MODEL_NAMES:
        print(f"  {m:13s} | R2={out[m]['R2']:+.4f} | RMSE={out[m]['RMSE']:.4f}")
    return out

# =====================================================================
# Scenario C — multi-site (spatial leakage)
# =====================================================================
def gen_C(K=10, n_per=20, seed=RANDOM_STATE):
    """Generate Scenario C: K sites, each with a private geology offset and a
    coordinate pair, mimicking the far-field multi-site structure of Dataset I.
    Returns a dataframe with per-site coordinates and PPV."""
    rng = np.random.default_rng(seed)
    site_offset = rng.normal(0, 0.20, size=K)            # private geology factor (log10)
    site_xy = rng.uniform(0, 1, size=(K, 2))             # coordinates
    rows = []
    for k in range(K):
        D = 10.0 ** rng.uniform(np.log10(300), np.log10(1250), size=n_per)  # far-field, like Dataset I
        Q = 10.0 ** rng.uniform(np.log10(650), np.log10(2950), size=n_per)
        base = np.log10(C_TRUE) + A_TRUE*np.log10(Q) - B_TRUE*np.log10(D)
        y = base + site_offset[k] + rng.normal(0, SIGMA_LOG10, size=n_per)
        for i in range(n_per):
            rows.append({"site": k, "D": D[i], "Q": Q[i], "y": y[i],
                         "x_coord": site_xy[k, 0], "y_coord": site_xy[k, 1]})
    return pd.DataFrame(rows)

def run_scenario_C():
    """Scenario C: evaluate the seven models under a stratified random split and
    Leave-One-Site-Out, with and without coordinates, reproducing the spatial
    leakage / coordinate-collapse effect of Dataset I under known ground truth."""
    df = gen_C()
    y = df["y"].values
    logD, logQ = np.log10(df["D"].values), np.log10(df["Q"].values)
    logSD = np.log10(df["D"].values / np.sqrt(df["Q"].values))
    coords = df[["x_coord", "y_coord"]].values
    site = df["site"].values

    feats = {
        "base":        (np.column_stack([logD, logQ]),
                        np.column_stack([logD, logQ, logSD])),
        "base+coords": (np.column_stack([logD, logQ, coords[:,0], coords[:,1]]),
                        np.column_stack([logD, logQ, logSD, coords[:,0], coords[:,1]])),
    }

    results = []  # (cond_name, out_dict)
    for fname, (Xemp, Xml) in feats.items():
        # Random split (stratified by site) — coordinates leak site identity
        idx = np.arange(len(y))
        itr, ite = train_test_split(idx, test_size=0.30, stratify=site, random_state=RANDOM_STATE)
        out_rs = run_seven(Xemp[itr], Xemp[ite], Xml[itr], Xml[ite], y[itr], y[ite])
        results.append((f"RS | {fname}", out_rs))

        # Leave-one-site-out — held-out coordinates are novel
        preds = {m: [] for m in MODEL_NAMES}; obs = []
        for s in np.unique(site):
            te = site == s; tr = ~te
            o = run_seven(Xemp[tr], Xemp[te], Xml[tr], Xml[te], y[tr], y[te])  # nested CV: re-tune per fold
            for m in MODEL_NAMES: preds[m].append(o[m]["y_pred"])
            obs.append(y[te])
        yo = np.concatenate(obs)
        out_loso = {m: {**metrics(yo, np.concatenate(preds[m])),
                        "y_pred": np.concatenate(preds[m])} for m in MODEL_NAMES}
        results.append((f"LOSO | {fname}", out_loso))

    print("\n[Scenario C] multi-site (spatial leakage)")
    for cond, out in results:
        print(f"  -- {cond}")
        for m in MODEL_NAMES:
            print(f"     {m:13s} | R2={out[m]['R2']:+.4f}")
    return results

# =====================================================================
# Plots
# =====================================================================
def plot_AB(outA, outB, fn):
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.2))
    for k, (ax, out, ttl) in enumerate(zip(axes, [outA, outB],
                            ["Scenario A: geometric spreading",
                             r"Scenario B: with $\exp(-\gamma D)$ attenuation"])):
        groups = [("", {m: out[m]["R2"] for m in MODEL_NAMES})]
        dot_rows(ax, groups, fmt="{:.3f}", show_ylabels=(k == 0))
        ax.set_xlim(0.92, 0.97)
        ax.set_xticks([0.92, 0.93, 0.94, 0.95, 0.96, 0.97])
        ax.set_xlabel(r"$R^2$ (test)", fontsize=10)
        ax.set_title(ttl, fontsize=10)
    plt.tight_layout(); plt.savefig(fn, dpi=300, bbox_inches="tight"); plt.close()

def plot_B_extrap(out_in, out_ex, fn):
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 5.0))
    for k, (ax, metric, xl) in enumerate(zip(axes, ["R2", "RMSE"],
                              [r"$R^2$ (test)", r"RMSE (log$_{10}$ PPV)"])):
        groups = [("In-range (random split)",
                   {m: out_in[m][metric] for m in MODEL_NAMES}),
                  (r"Extrapolation (near$\to$far)",
                   {m: out_ex[m][metric] for m in MODEL_NAMES})]
        dot_rows(ax, groups, show_ylabels=(k == 0))
        ax.set_xlabel(xl, fontsize=10)
    plt.tight_layout(); plt.savefig(fn, dpi=300, bbox_inches="tight"); plt.close()

def plot_C(results, fn):
    fig, ax = plt.subplots(figsize=(7.0, 7.2))
    groups = [(c.replace("RS |", "Random split —").replace("LOSO |", "LOSO —"),
               {m: out[m]["R2"] for m in MODEL_NAMES}) for c, out in results]
    dot_rows(ax, groups)
    ax.set_xlabel(r"$R^2$", fontsize=10)
    plt.tight_layout(); plt.savefig(fn, dpi=300, bbox_inches="tight"); plt.close()

# =====================================================================
# Main
# =====================================================================
def _curve_pred(out, name, Xemp_g, Xml_g):
    """log10(PVS) of model ``name`` along a feature grid (adds the empirical
    baseline back for the EDML variants)."""
    emp = out["Empirical"]["model"]
    if name == "Empirical":
        return emp.predict(Xemp_g)
    p = out[name]["model"].predict(Xml_g)
    return emp.predict(Xemp_g) + p if out[name]["is_edml"] else p


def _draw_fit(ax, out, D, Q, y, attenuation, family, train_mask=None, ylim=None, fs=1.0):
    """Draw one PPV-vs-distance fit onto ``ax``: observed scatter, the known true
    model, the empirical baseline, and ``family`` shown without and with EDML. ``fs``
    scales the tick fonts and ``ylim`` overrides the auto data-range; axis labels,
    title and legend are set by the caller."""
    Qf = float(np.median(Q))
    Dg = np.logspace(np.log10(D.min()), np.log10(D.max()), 300)
    qcol = np.full(Dg.shape, Qf)
    Xemp_g = np.column_stack([np.log10(qcol), np.log10(Dg)])
    Xml_g = np.column_stack([np.log10(Dg), np.log10(qcol), Dg, Dg / np.sqrt(Qf)])
    true = np.log10(C_TRUE) + A_TRUE * np.log10(Qf) - B_TRUE * np.log10(Dg)
    if attenuation:
        true = true - (GAMMA_TRUE / np.log(10.0)) * Dg
    base, edml = family, family + "+EDML"

    if train_mask is None:
        ax.scatter(D, 10 ** y, s=14, c="0.6", alpha=0.30, edgecolors="none",
                   label="Observed data", zorder=1)
    else:
        ax.scatter(D[train_mask], 10 ** y[train_mask], s=14, c="0.6", alpha=0.30,
                   edgecolors="none", label="Observed (train, near)", zorder=1)
        ax.scatter(D[~train_mask], 10 ** y[~train_mask], s=24, facecolors="none",
                   edgecolors="0.35", linewidths=0.6, alpha=0.6,
                   label="Observed (test, far)", zorder=1)
        ax.axvline(float(np.median(D)), color="0.5", ls=":", lw=1.2, zorder=0)

    ax.plot(Dg, 10 ** _curve_pred(out, "Empirical", Xemp_g, Xml_g),
            color=COLORS["Empirical"], lw=2.4, ls="--", label="Empirical", zorder=3)
    ax.plot(Dg, 10 ** _curve_pred(out, base, Xemp_g, Xml_g),
            color=COLORS[base], lw=2.2, label=base, zorder=4)
    ax.plot(Dg, 10 ** _curve_pred(out, edml, Xemp_g, Xml_g),
            color=COLORS[edml], lw=2.4, label=edml, zorder=5)
    ax.plot(Dg, 10 ** true, color="0.15", lw=2.8, label="True model", zorder=2)

    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_ylim(ylim if ylim is not None
                else (10 ** float(y.min()) * 0.4, 10 ** float(y.max()) * 2.5))
    ax.grid(True, which="both", ls="--", lw=0.5, alpha=0.5)
    ax.tick_params(labelsize=10 * fs)


def plot_ppv_vs_distance(out, D, Q, y, attenuation, title, fn, train_mask=None, family=None):
    """Single-panel PPV-vs-distance fit (observed + true model + empirical + a
    data-driven family with and without EDML). ``family`` defaults to the best learner
    by test R^2; ``train_mask`` marks the near-field training points (extrapolation)."""
    if family is None:
        best = max((m for m in MODEL_NAMES if m != "Empirical"), key=lambda m: out[m]["R2"])
        family = best[:-5] if best.endswith("+EDML") else best
    fig, ax = plt.subplots(figsize=(9.0, 5.6))
    _draw_fit(ax, out, D, Q, y, attenuation, family, train_mask)
    ax.set_xlabel("Distance D (m)", fontsize=12)
    ax.set_ylabel("PPV (mm/s)", fontsize=12)
    ax.set_title(f"{title}  (Q ≈ {float(np.median(Q)):.0f} kg)", fontsize=12.5)
    ax.legend(fontsize=10, framealpha=0.92, loc="upper right")
    plt.tight_layout(); plt.savefig(fn, dpi=300, bbox_inches="tight"); plt.close()


def plot_ppv_vs_distance_panel(scenes, fn, family="XGBoost"):
    """Three fit panels (A, B, B-extrapolation) stacked vertically in one manuscript
    figure (shared x-axis; each panel carries its own legend, so the extrapolation
    panel shows the train/test split). ``scenes`` is a list of
    (out, D, Q, y, attenuation, train_mask, subtitle) in display order."""
    ys = np.concatenate([s[3] for s in scenes])
    ylim = (10 ** float(ys.min()) * 0.4, 10 ** float(ys.max()) * 2.5)
    fig, axes = plt.subplots(3, 1, figsize=(7.5, 11.0), sharex=True)
    for ax, (out, D, Q, y, att, tmask, sub) in zip(axes, scenes):
        _draw_fit(ax, out, D, Q, y, att, family, tmask, ylim=ylim, fs=1.1)
        ax.set_title(sub, fontsize=15)
        ax.set_ylabel("PPV (mm/s)", fontsize=13)
        ax.legend(fontsize=10.5, framealpha=0.92, loc="upper right")
    axes[-1].set_xlabel("Distance D (m)", fontsize=14)
    plt.tight_layout()
    plt.savefig(fn, dpi=300, bbox_inches="tight")
    plt.close()


def main():
    """Run all synthetic scenarios (A, B, B-extrapolation, C), writing the
    comparison tables and figures to outputs/Synthetic/."""
    print("=" * 70 + "\nSYNTHETIC STUDY — Scenarios A, B, B-extrap, C\n" + "=" * 70)

    outA, _ = run_scenario_AB(attenuation=False, tag="A")
    outB, gamma_rec = run_scenario_AB(attenuation=True, tag="B")
    plot_AB(outA, outB, f"{OUT_DIR}/fig_scenario_AB.png")

    outB_ex = run_scenario_B_extrap()
    plot_B_extrap(outB, outB_ex, f"{OUT_DIR}/fig_scenario_B_extrap.png")

    # Fit curves: observed data + true model + empirical + a data-driven base learner
    # and its EDML variant (drawn at the median charge weight), generated for two
    # families (XGBoost, default names; SVR, "_svr" suffix). Re-deriving the data is
    # deterministic (same seed as above), so no new computation enters the metrics.
    DA, QA, yA = gen_AB(attenuation=False)
    DB, QB, yB = gen_AB(attenuation=True)
    for fam, sfx in [("XGBoost", ""), ("SVR", "_svr")]:
        plot_ppv_vs_distance(outA, DA, QA, yA, False,
                             "PPV vs Distance — Scenario A",
                             f"{OUT_DIR}/fig_fit_A{sfx}.png", family=fam)
        plot_ppv_vs_distance(outB, DB, QB, yB, True,
                             "PPV vs Distance — Scenario B",
                             f"{OUT_DIR}/fig_fit_B{sfx}.png", family=fam)
        plot_ppv_vs_distance(outB_ex, DB, QB, yB, True,
                             "PPV vs Distance — Scenario B (extrapolation)",
                             f"{OUT_DIR}/fig_fit_B_extrap{sfx}.png", family=fam,
                             train_mask=(DB < np.median(DB)))

    # Combined three-panel fit figure for the manuscript (one family per file).
    panel_scenes = [
        (outA, DA, QA, yA, False, None, "(a) Scenario A"),
        (outB, DB, QB, yB, True, None, "(b) Scenario B"),
        (outB_ex, DB, QB, yB, True, (DB < np.median(DB)), "(c) Scenario B (extrapolation)"),
    ]
    for fam, sfx in [("XGBoost", ""), ("SVR", "_svr")]:
        plot_ppv_vs_distance_panel(panel_scenes, f"{OUT_DIR}/fig_fit_panel{sfx}.png", family=fam)

    resC = run_scenario_C()
    plot_C(resC, f"{OUT_DIR}/fig_scenario_C.png")

    # Tables
    rowsAB = []
    for tag, out in [("A", outA), ("B", outB)]:
        for m in MODEL_NAMES:
            rowsAB.append({"scenario": tag, "model": m,
                           "RMSE": round(out[m]["RMSE"], 4), "R2": round(out[m]["R2"], 4)})
    pd.DataFrame(rowsAB).to_csv(f"{OUT_DIR}/scenario_AB.csv", index=False)

    rowsBx = []
    for proto, out in [("in_range_RS", outB), ("extrapolation", outB_ex)]:
        for m in MODEL_NAMES:
            rowsBx.append({"protocol": proto, "model": m,
                           "RMSE": round(out[m]["RMSE"], 4), "R2": round(out[m]["R2"], 4)})
    pd.DataFrame(rowsBx).to_csv(f"{OUT_DIR}/scenario_B_extrap.csv", index=False)

    rowsC = []
    for cond, out in resC:
        for m in MODEL_NAMES:
            rowsC.append({"condition": cond, "model": m,
                          "RMSE": round(out[m]["RMSE"], 4), "R2": round(out[m]["R2"], 4)})
    pd.DataFrame(rowsC).to_csv(f"{OUT_DIR}/scenario_C.csv", index=False)

    # Execution times (tuned single-call conditions only; LOSO aggregates have
    # no per-model timing). Kept in a separate file so the metric CSVs stay
    # bit-reproducible across runs.
    trows = []
    for cond, out in ([("Scenario A | RS", outA), ("Scenario B | RS", outB),
                       ("Scenario B | extrapolation", outB_ex)] +
                      [(c, o) for c, o in resC]):
        for m in MODEL_NAMES:
            t = out[m].get("time_s")
            if t is not None:
                trows.append({"condition": cond, "model": m,
                              "time_s": round(t, 2)})
    pd.DataFrame(trows).to_csv(f"{OUT_DIR}/training_times.csv", index=False)

    with open(f"{OUT_DIR}/gamma_recovery.txt", "w") as f:
        f.write(f"True gamma = {GAMMA_TRUE}\nRecovered gamma (Scenario B) = {gamma_rec:.6f}\n")

    print(f"\nAll synthetic outputs saved to: {OUT_DIR}")

if __name__ == "__main__":
    main()
