"""
=====================================================================
SCRIPT 01 — Dataset I (Hammed et al., 2018)
Comparative Analysis: Empirical, ANN, SVR, XGBoost, ANN+EDML, SVR+EDML, XGBoost+EDML
=====================================================================
Publication companion script. Produces all figures, tables and
metrics needed for the article.

Dataset: 200 records (198 after multivariate-outlier removal) from
         10 quarries in southwestern Nigeria.
Target:  PVS in mm/s (peak vector sum: the peak of the resultant
         particle-velocity time history, as recorded by the seismographs).

Diagnostics: multivariate-outlier removal (Mahalanobis) and the USBM
  scaled-distance coupling F-test (free a, b vs. a = -b/2).

Experiments:
  A. Random 70/30 split (stratified by quarry) × {base, base+LL}
  B. Leave-One-Site-Out (LOSO; site = quarry) × {base, base+LL}
  C. Validation protocol comparison (15% vs 30% vs LOSO)
  D. Attenuation grid search (3 functional forms of g(D))
=====================================================================
"""
import itertools, os, time, warnings, json
from dataclasses import dataclass
from typing import Dict, List, Tuple

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import KFold, train_test_split

from models import (make_ann, make_svr, tune, tune_xgb, coupling_ftest, metrics,
                    mahalanobis_mask, MODEL_NAMES, COLORS, MARKERS, bar_offsets, dot_rows,
                    plot_obs_vs_pred, plot_residuals, plot_summary)

warnings.filterwarnings("ignore")
np.random.seed(42)

# =====================================================================
# CONFIGURATION
# =====================================================================
RANDOM_STATE = 42
HERE         = os.path.dirname(os.path.abspath(__file__))
DATA_PATH    = os.path.join(HERE, "data", "Dataset_01.xlsx")
OUT_DIR      = os.path.join(HERE, "outputs", "Dataset_I")
os.makedirs(OUT_DIR, exist_ok=True)

TARGET = "PVS"
# TARGET = "Vert_PPV"   # uncomment to switch target
# TARGET = "Long_PPV"
# TARGET = "Trans_PPV"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 12,
    "axes.labelsize": 13, "axes.titlesize": 13,
    "legend.fontsize": 9, "xtick.labelsize": 10, "ytick.labelsize": 10,
    "lines.linewidth": 2.0, "figure.dpi": 150,
})
# COLORS, MARKERS and MODEL_NAMES (now 7 models incl. XGBoost) come from models.py

# =====================================================================
# 1. DATA LOADING
# =====================================================================
def load_data():
    """Load Dataset I (Hammed et al. 2018) and add the log10/ln derived columns
    used by the models (logD, logQ, logSD, and natural logs for attenuation)."""
    df = pd.read_excel(DATA_PATH)
    df["logD"]  = np.log10(df["D"])
    df["logQ"]  = np.log10(df["Q"])
    df["logSD"] = np.log10(df["SD"])
    # Natural log versions for the attenuation analysis (ln form of the
    # general power law, Eq. 3 of the manuscript)
    df["lnD"]   = np.log(df["D"])
    df["lnQ"]   = np.log(df["Q"])
    df["lnPVS"] = np.log(df[TARGET])
    return df

# =====================================================================
# 2. EXPLORATORY ANALYSIS
# =====================================================================
def run_exploratory(df):
    """Descriptive stats, normality, outliers, correlation matrix."""
    print("\n" + "="*74 + "\nEXPLORATORY DATA ANALYSIS\n" + "="*74)

    # 2.1 Descriptive statistics
    num_cols = ["D","Q","SD",
                "Vert_PPV","Long_PPV","Trans_PPV","PVS"]
    desc = df[num_cols].describe().T
    desc["skew"]     = df[num_cols].skew()
    desc["kurtosis"] = df[num_cols].kurtosis()
    desc["CV"]       = desc["std"] / desc["mean"]
    desc.round(3).to_csv(f"{OUT_DIR}/01_descriptive_stats.csv")
    print("[Descriptive statistics]")
    print(desc.round(3).to_string())

    # 2.2 Normality (Shapiro-Wilk)
    norm_rows = []
    for col in ["D","Q","SD",TARGET]:
        w_r, p_r = stats.shapiro(df[col])
        w_l, p_l = stats.shapiro(np.log10(df[col]))
        norm_rows.append({"variable":col,
            "W_raw":round(w_r,4),"p_raw":f"{p_r:.2e}",
            "W_log10":round(w_l,4),"p_log10":f"{p_l:.2e}"})
    pd.DataFrame(norm_rows).to_csv(f"{OUT_DIR}/01_normality.csv", index=False)
    print("\n[Shapiro-Wilk normality tests]")
    print(pd.DataFrame(norm_rows).to_string(index=False))

    # 2.3 Outliers (Mahalanobis distance on log10 D, Q, PVS; shared helper)
    outlier_mask = mahalanobis_mask(np.log10(df[["D", "Q", TARGET]].values), p=0.01)
    print(f"\n[Outliers] Mahalanobis p<0.01: {outlier_mask.sum()}/{len(df)}")

    # 2.4 Correlation matrix figure
    cols = ["Lat","Lon","logD","logQ","logSD","logPVS"]
    dl = pd.DataFrame({"Lat":df["Lat"],"Lon":df["Lon"],
        "logD":df["logD"],"logQ":df["logQ"],"logSD":df["logSD"],
        "logPVS":np.log10(df[TARGET])})
    corr = dl.corr("pearson")
    fig, ax = plt.subplots(figsize=(7.5, 6.2))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols, rotation=30)
    ax.set_yticks(range(len(cols))); ax.set_yticklabels(cols)
    for i in range(len(cols)):
        for j in range(len(cols)):
            v = corr.values[i,j]
            ax.text(j,i,f"{v:.2f}",ha="center",va="center",
                     color="white" if abs(v)>0.55 else "black",fontsize=10)
    ax.set_title("Pearson correlation matrix (log-transformed)")
    plt.colorbar(im, ax=ax, shrink=0.85)
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/fig_correlation_matrix.png",dpi=300,bbox_inches="tight")
    plt.close()

    # 2.5 Outlier scatter figure
    fig, axes = plt.subplots(1,2,figsize=(12.5,5.2))
    for ax, x_col, lbl in zip(axes,["D","Q"],
                                ["Distance (m)","Charge per delay (kg)"]):
        ax.scatter(df[x_col],df[TARGET],c="steelblue",s=28,alpha=0.7,
                    edgecolors="k",linewidths=0.2,label="Valid")
        if outlier_mask.sum()>0:
            ax.scatter(df.loc[outlier_mask,x_col],df.loc[outlier_mask,TARGET],
                        c="red",marker="x",s=85,label="Multivariate outlier")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel(lbl); ax.set_ylabel(f"{TARGET} (mm/s)")
        ax.legend(); ax.grid(True,which="both",ls="--",lw=0.5,alpha=0.7)
    axes[0].set_title("Outlier diagnostic (Mahalanobis, p<0.01)")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/fig_outliers.png",dpi=300,bbox_inches="tight")
    plt.close()

    return outlier_mask

# =====================================================================
# 3. FEATURE SPECIFICATIONS
# =====================================================================
@dataclass
class FeatSpec:
    name: str
    cols_ml: List[str]       # rich set for ANN / SVR / EDML residual
    cols_emp: List[str]      # parsimonious set for OLS empirical
    has_spatial: bool

FEAT_BASE = FeatSpec("base",
    cols_ml=["logD","logQ","logSD"],
    cols_emp=["logD","logQ"],
    has_spatial=False)

FEAT_LL = FeatSpec("base+LL",
    cols_ml=["logD","logQ","logSD","Lat","Lon"],
    cols_emp=["logD","logQ","Lat","Lon"],
    has_spatial=True)

# =====================================================================
# 4. MODEL BUILDING AND TUNING
# =====================================================================
# Hyperparameter grids (kept local: they differ across datasets). The model
# factory (make_ann/make_svr), the grid-search loop (tune) and metrics are shared
# in models.py. Wider factorial grid: 4 architectures x 3 L2 x 2 activations = 24.
ANN_GRID = [dict(hidden_layer_sizes=h, alpha=a, learning_rate_init=1e-3,
                 activation=act, batch_size=32)
            for h in ((16,), (32,), (64,), (32,16))
            for a in (1e-4, 1e-3, 1e-2)
            for act in ("relu", "tanh")]
# Wider factorial grid: C x epsilon x gamma = 5 x 3 x 3 = 45 (literature-common ranges).
SVR_GRID = [dict(C=C, epsilon=eps, gamma=g)
            for C in (0.1, 1.0, 10.0, 100.0, 1000.0)
            for eps in (0.01, 0.05, 0.10)
            for g in ("scale", 0.1, 1.0)]

# Thin wrappers over the shared tuner. The ANN runs fewer iterations inside the
# inner CV (1000) than for the final refit (2000); the trailing None preserves the
# (model, _) call signature used throughout this script.
def tune_ann(X, y):
    return tune(ANN_GRID, X, y, lambda c: make_ann(c, 1000),
                lambda c: make_ann(c, 2000)), None
def tune_svr(X, y):
    return tune(SVR_GRID, X, y, make_svr, make_svr), None

# =====================================================================
# 5. EXPERIMENT A: RANDOM SPLIT
# =====================================================================
def run_random_split(df, feat, target=TARGET):
    """Experiment A: stratified 70/30 random split. Fits all seven models on the
    training partition and scores them on the held-out 30%. The EDML variants fit
    the empirical model first, then a learner on its residual; the prediction is
    restored as y_emp + r_hat. Returns (label, {model: metrics + arrays})."""
    print(f"\n{'='*74}\n[Random Split 70/30] features = {feat.name}\n{'='*74}")
    y = np.log10(df[target].values)
    X_ml  = df[feat.cols_ml].values
    X_emp = df[feat.cols_emp].values
    q = df["Quarry"].astype("category").cat.codes.values

    idx = np.arange(len(y))
    itr,ite = train_test_split(idx,test_size=0.30,stratify=q,random_state=RANDOM_STATE)

    out = {}
    # Empirical
    t0=time.perf_counter()
    emp=LinearRegression().fit(X_emp[itr],y[itr])
    ye_te=emp.predict(X_emp[ite]); ye_tr=emp.predict(X_emp[itr])
    out["Empirical"]={**metrics(y[ite],ye_te),"time_s":time.perf_counter()-t0,
                      "y_pred":ye_te,"y_obs":y[ite],"q_te":q[ite]}

    # ANN
    t0=time.perf_counter()
    ann,_=tune_ann(X_ml[itr],y[itr])
    out["ANN"]={**metrics(y[ite],ann.predict(X_ml[ite])),"time_s":time.perf_counter()-t0,
                "y_pred":ann.predict(X_ml[ite]),"y_obs":y[ite],"q_te":q[ite]}

    # SVR
    t0=time.perf_counter()
    svr,_=tune_svr(X_ml[itr],y[itr])
    out["SVR"]={**metrics(y[ite],svr.predict(X_ml[ite])),"time_s":time.perf_counter()-t0,
                "y_pred":svr.predict(X_ml[ite]),"y_obs":y[ite],"q_te":q[ite]}

    # ANN+EDML
    t0=time.perf_counter()
    res_tr=y[itr]-ye_tr
    ae,_=tune_ann(X_ml[itr],res_tr)
    y_ae=ye_te+ae.predict(X_ml[ite])
    out["ANN+EDML"]={**metrics(y[ite],y_ae),"time_s":time.perf_counter()-t0,
                     "y_pred":y_ae,"y_obs":y[ite],"q_te":q[ite]}

    # SVR+EDML
    t0=time.perf_counter()
    se,_=tune_svr(X_ml[itr],res_tr)
    y_se=ye_te+se.predict(X_ml[ite])
    out["SVR+EDML"]={**metrics(y[ite],y_se),"time_s":time.perf_counter()-t0,
                     "y_pred":y_se,"y_obs":y[ite],"q_te":q[ite]}

    # XGBoost
    t0=time.perf_counter()
    xgb=tune_xgb(X_ml[itr],y[itr])
    y_xg=xgb.predict(X_ml[ite])
    out["XGBoost"]={**metrics(y[ite],y_xg),"time_s":time.perf_counter()-t0,
                    "y_pred":y_xg,"y_obs":y[ite],"q_te":q[ite]}

    # XGBoost+EDML
    t0=time.perf_counter()
    xe=tune_xgb(X_ml[itr],res_tr)
    y_xe=ye_te+xe.predict(X_ml[ite])
    out["XGBoost+EDML"]={**metrics(y[ite],y_xe),"time_s":time.perf_counter()-t0,
                         "y_pred":y_xe,"y_obs":y[ite],"q_te":q[ite]}

    for m,r in out.items():
        print(f"  {m:12s} | R²={r['R2']:.4f} | RMSE={r['RMSE']:.4f} | t={r['time_s']:.2f}s")
    return f"RS | {feat.name}", out

# =====================================================================
# 6. EXPERIMENT B: LOSO (leave-one-site-out; here each site is a quarry)
# =====================================================================
def run_loqo(df, feat, target=TARGET):
    """Experiment B: Leave-One-Site-Out CV (each of the 10 quarries held out in
    turn). Hyperparameters are re-selected within each fold (nested CV) on the
    remaining quarries. Returns (label, out) with pooled out-of-fold predictions."""
    print(f"\n{'='*74}\n[LOSO] features = {feat.name}\n{'='*74}")
    y = np.log10(df[target].values)
    X_ml  = df[feat.cols_ml].values
    X_emp = df[feat.cols_emp].values
    q_ids = df["Quarry"].values; quarries = np.unique(q_ids)

    preds = {m:[] for m in MODEL_NAMES}
    obs=[]; qacc=[]

    for qh in quarries:
        mte=q_ids==qh; mtr=~mte
        emp=LinearRegression().fit(X_emp[mtr],y[mtr])
        ye_te=emp.predict(X_emp[mte]); ye_tr=emp.predict(X_emp[mtr])
        ann,_=tune_ann(X_ml[mtr],y[mtr])      # nested CV: re-tune within each fold
        svr,_=tune_svr(X_ml[mtr],y[mtr])
        res_tr=y[mtr]-ye_tr
        ae,_=tune_ann(X_ml[mtr],res_tr)
        se,_=tune_svr(X_ml[mtr],res_tr)
        xgb=tune_xgb(X_ml[mtr],y[mtr])
        xe=tune_xgb(X_ml[mtr],res_tr)

        preds["Empirical"].append(ye_te)
        preds["ANN"].append(ann.predict(X_ml[mte]))
        preds["SVR"].append(svr.predict(X_ml[mte]))
        preds["ANN+EDML"].append(ye_te+ae.predict(X_ml[mte]))
        preds["SVR+EDML"].append(ye_te+se.predict(X_ml[mte]))
        preds["XGBoost"].append(xgb.predict(X_ml[mte]))
        preds["XGBoost+EDML"].append(ye_te+xe.predict(X_ml[mte]))
        obs.append(y[mte]); qacc.append(np.full(mte.sum(),qh))

    y_obs=np.concatenate(obs); q_te=np.concatenate(qacc)
    out={}
    for m in MODEL_NAMES:
        yp=np.concatenate(preds[m])
        out[m]={**metrics(y_obs,yp),"y_pred":yp,"y_obs":y_obs,"q_te":q_te}
    for m,r in out.items():
        print(f"  {m:12s} | R²={r['R2']:.4f} | RMSE={r['RMSE']:.4f}")
    return f"LOSO | {feat.name}", out

# =====================================================================
# 7. EXPERIMENT C: VALIDATION PROTOCOL COMPARISON
# =====================================================================
def run_protocol_comparison(df, target=TARGET):
    """Experiment C: R² of EDML-ANN under four validation protocols.

    Deliberately mirrors the literature's typical pipeline rather than the
    base+LL configuration of Experiments A/B: the feature set is the extended
    raw+log spatial set (D, Q, SD, logD, logQ, Lat, Lon; no logSD), and
    Protocol 1 (70/15/15) selects its network on the validation split instead
    of the inner 3-fold grid search. Protocols 2-4 share tune_ann(), so among
    them only the test-set construction changes (manuscript Table 2)."""
    print(f"\n{'='*74}\nVALIDATION PROTOCOL COMPARISON\n{'='*74}")

    y = np.log10(df[target].values)
    feats = ["D","Q","SD","logD","logQ","Lat","Lon"]
    X = df[feats].values
    X_emp = df[["logD","logQ","Lat","Lon"]].values
    q = df["Quarry"].astype("category").cat.codes.values

    results = {}

    # Protocol 1: 70/15/15 with validation-set model selection (the split
    # typical of the PPV literature)
    idx = np.arange(len(y))
    i_temp,i_te = train_test_split(idx,test_size=0.15,random_state=42)
    i_tr,i_va = train_test_split(i_temp,test_size=0.176,random_state=42)

    emp1 = LinearRegression().fit(X_emp[i_tr],y[i_tr])
    r_tr1 = y[i_tr]-emp1.predict(X_emp[i_tr])
    # Select best ANN by validation set
    best_rmse,best_ann=np.inf,None
    for cfg in [dict(hidden_layer_sizes=(32,),alpha=1e-4,learning_rate_init=1e-3,batch_size=32,activation="relu"),
                dict(hidden_layer_sizes=(32,16),alpha=1e-4,learning_rate_init=1e-3,batch_size=32,activation="relu"),
                dict(hidden_layer_sizes=(64,),alpha=1e-3,learning_rate_init=2e-3,batch_size=64,activation="relu"),
                dict(hidden_layer_sizes=(32,16),alpha=1e-3,learning_rate_init=1e-3,batch_size=32,activation="tanh")]:
        p=make_ann(cfg,2000); p.fit(X[i_tr],r_tr1)
        rmse=np.sqrt(mean_squared_error(y[i_va]-emp1.predict(X_emp[i_va]),p.predict(X[i_va])))
        if rmse<best_rmse: best_rmse,best_ann=rmse,p
    yp1=emp1.predict(X_emp[i_te])+best_ann.predict(X[i_te])
    results["70/15/15\n(n_test=30)"] = r2_score(y[i_te],yp1)
    print(f"  70/15/15 (n_test={len(i_te)}): R² = {results['70/15/15\n(n_test=30)']:.4f}")

    # Protocol 2: 70/30 (our approach, no stratification)
    i_tr2,i_te2 = train_test_split(idx,test_size=0.30,random_state=42)
    emp2=LinearRegression().fit(X_emp[i_tr2],y[i_tr2])
    r_tr2=y[i_tr2]-emp2.predict(X_emp[i_tr2])
    ae2,_=tune_ann(X[i_tr2],r_tr2)
    yp2=emp2.predict(X_emp[i_te2])+ae2.predict(X[i_te2])
    results["70/30\n(n_test=60)"] = r2_score(y[i_te2],yp2)
    print(f"  70/30 (n_test={len(i_te2)}): R² = {results['70/30\n(n_test=60)']:.4f}")

    # Protocol 3: 70/30 stratified
    i_tr3,i_te3 = train_test_split(idx,test_size=0.30,stratify=q,random_state=42)
    emp3=LinearRegression().fit(X_emp[i_tr3],y[i_tr3])
    r_tr3=y[i_tr3]-emp3.predict(X_emp[i_tr3])
    ae3,_=tune_ann(X[i_tr3],r_tr3)
    yp3=emp3.predict(X_emp[i_te3])+ae3.predict(X[i_te3])
    results["70/30 stratified\n(n_test=60)"] = r2_score(y[i_te3],yp3)
    print(f"  70/30 stratified (n_test={len(i_te3)}): R² = {results['70/30 stratified\n(n_test=60)']:.4f}")

    # Protocol 4: LOSO
    q_ids=df["Quarry"].values; quarries=np.unique(q_ids)
    preds4=[]; obs4=[]
    for qh in quarries:
        mte=q_ids==qh; mtr=~mte
        e4=LinearRegression().fit(X_emp[mtr],y[mtr])
        r4=y[mtr]-e4.predict(X_emp[mtr])
        a4,_=tune_ann(X[mtr],r4)      # nested CV: re-tune per fold (consistent with Protocols 1-3)
        preds4.append(e4.predict(X_emp[mte])+a4.predict(X[mte]))
        obs4.append(y[mte])
    results["LOSO\n(10 folds)"] = r2_score(np.concatenate(obs4),np.concatenate(preds4))
    print(f"  LOSO (10 folds): R² = {results['LOSO\n(10 folds)']:.4f}")

    # Plot
    fig,ax=plt.subplots(figsize=(8,5))
    names=list(results.keys()); vals=list(results.values())
    colors_p=["#e41a1c","#377eb8","#4daf4a","#984ea3"]
    bars=ax.bar(range(len(names)),vals,color=colors_p,alpha=0.85,edgecolor="k",lw=0.5)
    for b,v in zip(bars,vals):
        ax.text(b.get_x()+b.get_width()/2,v+0.01,f"{v:.3f}",
                 ha="center",va="bottom",fontsize=12,fontweight="bold")
    ax.set_xticks(range(len(names))); ax.set_xticklabels(names,fontsize=10)
    ax.set_ylabel("R² (test set)"); ax.set_ylim(min(0,min(vals)-0.1),1.05)
    ax.set_title("EDML-ANN (base+LL) — effect of validation protocol on R²")
    ax.grid(True,axis="y",ls="--",lw=0.5,alpha=0.7); ax.axhline(0,color="k",lw=0.8)
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/fig_protocol_comparison.png",dpi=300,bbox_inches="tight")
    plt.close()
    return results

# =====================================================================
# 8. EXPERIMENT D: ATTENUATION GRID SEARCH
# =====================================================================
def run_attenuation_search(df, target=TARGET):
    """Test 3 functional forms of attenuation: exp(-γD), exp(-γ√D), exp(-γD²).
    For each form, grid search γ ∈ [0, γ_max] via 5-fold CV.
    Eq: ln(PPV) = lnC + a·lnQ − b·lnD − γ·g(D)"""
    print(f"\n{'='*74}\nATTENUATION GRID SEARCH (3 functional forms)\n{'='*74}")

    y = df["lnPVS"].values
    D = df["D"].values
    lnD = df["lnD"].values; lnQ = df["lnQ"].values
    X_ols = np.column_stack([lnQ, lnD])  # 2 features for OLS

    forms = {
        "exp(−γD)":   (D,        np.linspace(0, 0.010, 201)),
        "exp(−γ√D)":  (np.sqrt(D), np.linspace(0, 0.100, 201)),
        "exp(−γD²)":  (D**2,     np.linspace(0, 0.00005, 201)),
    }

    kf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    results = {}

    for fname, (gD, gamma_grid) in forms.items():
        gs = []
        for g in gamma_grid:
            y_star = y + g * gD
            rmses = []
            for tr,va in kf.split(X_ols):
                emp = LinearRegression().fit(X_ols[tr], y_star[tr])
                yp = emp.predict(X_ols[va]) - g * gD[va]
                rmses.append(np.sqrt(mean_squared_error(y[va], yp)))
            gs.append({"gamma":g, "RMSE":float(np.mean(rmses))})
        df_gs = pd.DataFrame(gs)
        best = df_gs.loc[df_gs["RMSE"].idxmin()]
        results[fname] = {"df_gs":df_gs, "gamma_opt":best["gamma"],
                          "RMSE_opt":best["RMSE"]}
        # Fit with best gamma
        g_opt = best["gamma"]; gD_opt = gD
        y_star_opt = y + g_opt * gD_opt
        emp_opt = LinearRegression().fit(X_ols, y_star_opt)
        a = emp_opt.coef_[0]; b = -emp_opt.coef_[1]; C = np.exp(emp_opt.intercept_)
        r2 = r2_score(y, emp_opt.predict(X_ols) - g_opt*gD_opt)
        results[fname]["a"]=a; results[fname]["b"]=b; results[fname]["C"]=C
        results[fname]["R2"]=r2
        print(f"  {fname:12s}: γ_opt={g_opt:.6f}, RMSE={best['RMSE']:.4f}, R²={r2:.4f}")
        print(f"    PPV = {C:.2f}·Q^{a:.3f}·D^(-{b:.3f})·{fname.replace('γ',f'{g_opt:.5f}')}")

    # Plot
    fig, ax = plt.subplots(figsize=(10,5.5))
    colors_a = ["#e41a1c","#377eb8","#4daf4a"]
    for (fname,res),c in zip(results.items(),colors_a):
        df_gs = res["df_gs"]
        rmse0 = df_gs.loc[df_gs["gamma"]==0,"RMSE"].values[0]
        rel = (df_gs["RMSE"]-rmse0)/rmse0*100
        ax.plot(df_gs["gamma"],rel,"-",color=c,lw=2.5,label=fname)
        if res["gamma_opt"]>0:
            best_rel=(res["RMSE_opt"]-rmse0)/rmse0*100
            ax.plot(res["gamma_opt"],best_rel,"o",color=c,ms=10,
                     markeredgecolor="k",markeredgewidth=1,zorder=5)
    ax.axhline(0,color="gray",ls=":",lw=1)
    ax.set_xlabel("γ"); ax.set_ylabel("Relative change in CV RMSE from γ=0 (%)")
    ax.set_title("Dataset I — Attenuation grid search (3 functional forms)")
    ax.legend(fontsize=11); ax.grid(True,ls="--",lw=0.5,alpha=0.7)
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/fig_attenuation_search.png",dpi=300,bbox_inches="tight")
    plt.close()
    return results

# =====================================================================
# 9. PLOTTING UTILITIES
# =====================================================================
# plot_obs_vs_pred and plot_residuals are imported from models.py (shared).
def plot_per_quarry_rmse(title, out, df, fn):
    quarries=df["Quarry"].unique()
    fig,ax=plt.subplots(figsize=(7.6,4.6))
    x=np.arange(len(quarries))
    for mn in MODEL_NAMES:
        r=out[mn]; per_q=[]
        for q in quarries:
            mask=r["q_te"]==q
            per_q.append(np.sqrt(mean_squared_error(r["y_obs"][mask],r["y_pred"][mask]))
                          if mask.sum()>0 else np.nan)
        ax.plot(x,per_q,color=COLORS[mn],marker=MARKERS[mn],ms=6,lw=1.4,
                mec="black",mew=0.4,alpha=0.9,label=mn)
    ax.set_xticks(x); ax.set_xticklabels(quarries,rotation=30,ha="right",fontsize=10)
    ax.set_ylabel(r"Per-quarry RMSE in $\log_{10}$(PVS)",fontsize=11)
    ax.set_title(title,fontsize=11); ax.tick_params(axis="y",labelsize=10)
    ax.legend(fontsize=9,ncol=2)
    ax.grid(True,axis="y",ls="--",lw=0.5,alpha=0.7)
    plt.tight_layout(); plt.savefig(fn,dpi=300,bbox_inches="tight"); plt.close()

# plot_summary is imported from models.py (shared).

# =====================================================================
# 10. MAIN
# =====================================================================
def main():
    """Full Dataset I pipeline: exploratory stats, multivariate-outlier removal,
    the USBM-coupling F-test, the random-split and LOSO experiments (base and
    +Lat/Lon feature sets), the validation-protocol comparison, and the
    attenuation grid search. Writes all tables and figures to outputs/Dataset_I/."""
    print("="*74)
    print(f"DATASET I ANALYSIS — target = {TARGET}")
    print("="*74)

    df = load_data()
    print(f"Shape: {df.shape}, Quarries: {df['Quarry'].nunique()}")

    # Exploratory (identify multivariate outliers on the full dataset, then
    # remove them prior to all modelling)
    outlier_mask = run_exploratory(df)
    df = df.loc[~outlier_mask].reset_index(drop=True)
    print(f"[Outliers] removed {int(outlier_mask.sum())}; "
          f"modelling on {len(df)} records, {df['Quarry'].nunique()} quarries")

    # USBM scaled-distance coupling test (free-exponent a, b vs. a = -b/2)
    ft = coupling_ftest(np.log10(df[TARGET].values), df["logQ"].values, df["logD"].values)
    print(f"[USBM coupling] a={ft['a']:.3f} b={ft['b']:.3f} ratio={ft['ratio']:.3f} "
          f"F={ft['F']:.2f} p={ft['p']:.4g} (df=1,{ft['df2']})")
    pd.DataFrame([ft]).to_csv(f"{OUT_DIR}/coupling_ftest.csv", index=False)

    # Experiments A+B
    all_results = []
    for feat in [FEAT_BASE, FEAT_LL]:
        tag = f"rs_{feat.name.replace('+','p')}"
        exp_name, out = run_random_split(df, feat)
        all_results.append((exp_name, out))
        plot_obs_vs_pred(f"Observed vs Predicted — {exp_name}", out,
                          f"{OUT_DIR}/fig_obs_pred_{tag}.png")
        plot_residuals(f"Residuals — {exp_name}", out,
                        f"{OUT_DIR}/fig_resid_{tag}.png")

    for feat in [FEAT_BASE, FEAT_LL]:
        tag = f"loqo_{feat.name.replace('+','p')}"
        exp_name, out = run_loqo(df, feat)
        all_results.append((exp_name, out))
        plot_obs_vs_pred(f"Observed vs Predicted — {exp_name}", out,
                          f"{OUT_DIR}/fig_obs_pred_{tag}.png")
        plot_residuals(f"Residuals — {exp_name}", out,
                        f"{OUT_DIR}/fig_resid_{tag}.png")
        plot_per_quarry_rmse(f"Per-quarry RMSE — {exp_name}", out, df,
                              f"{OUT_DIR}/fig_per_quarry_{tag}.png")

    # Summary
    plot_summary(all_results, f"{OUT_DIR}/fig_summary.png")

    # Summary table (deterministic metrics only; execution times go to a
    # separate file so the metrics CSV is bit-reproducible across runs)
    rows, trows = [], []
    for exp,out in all_results:
        for m,r in out.items():
            rows.append({"experiment":exp,"model":m,
                         "RMSE":round(r["RMSE"],4),"MAE":round(r["MAE"],4),
                         "R2":round(r["R2"],4)})
            if r.get("time_s") is not None:
                trows.append({"experiment":exp,"model":m,
                              "time_s":round(r["time_s"],2)})
    df_sum = pd.DataFrame(rows)
    df_sum.to_csv(f"{OUT_DIR}/summary_table.csv",index=False)
    pd.DataFrame(trows).to_csv(f"{OUT_DIR}/training_times.csv",index=False)
    print(f"\n{'='*74}\nSUMMARY TABLE\n{'='*74}")
    print(df_sum.to_string(index=False))

    # Experiment C: Protocol comparison
    run_protocol_comparison(df)

    # Experiment D: Attenuation
    run_attenuation_search(df)

    print(f"\n\nAll outputs saved to: {OUT_DIR}")

if __name__ == "__main__":
    main()
