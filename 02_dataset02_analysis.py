"""
=====================================================================
SCRIPT 02 — Dataset II (Iron ore mine, single region)
Comparative Analysis: Empirical, ANN, SVR, XGBoost, ANN+EDML, SVR+EDML, XGBoost+EDML
=====================================================================
Publication companion script. Produces all figures, tables and
metrics needed for the article.

Dataset: 202 usable records (201 after multivariate-outlier removal) from
         30 blast events in a single iron ore mine.
Target:  PVS in mm/s (peak vector sum: the peak of the resultant
         particle-velocity time history, as recorded; same definition
         as Dataset I).

Diagnostics: multivariate-outlier removal (Mahalanobis) and the USBM
  scaled-distance coupling F-test (free a, b vs. a = -b/2, with D term).

Experiments:
  A. Random 70/30 split × {base, base+coords}
  B. Leave-One-Blast-Out (LOBO) × {base, base+coords}
  C. Breakpoint analysis (SD_crit for near/far-field boundary)
  D. Near/far-field evaluation (SD < 10 vs SD ≥ 10)
  E. Attenuation grid search (3 forms × full/near/far)
  F. Simpson's paradox diagnostic for γ
  G. Frequency analysis (correlations, spectral attenuation)
=====================================================================
"""
import os, time, warnings
from dataclasses import dataclass
from typing import Dict, List

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import KFold, train_test_split

from models import (make_ann, make_svr, tune, tune_xgb, coupling_ftest, metrics, empirical_ols,
                    mahalanobis_mask, MODEL_NAMES, COLORS, MARKERS, bar_offsets, dot_rows,
                    plot_obs_vs_pred, plot_residuals, plot_summary)

warnings.filterwarnings("ignore")
np.random.seed(42)

# =====================================================================
# CONFIGURATION
# =====================================================================
RANDOM_STATE = 42
HERE         = os.path.dirname(os.path.abspath(__file__))
DATA_PATH    = os.path.join(HERE, "data", "Dataset_02.xlsx")
OUT_DIR      = os.path.join(HERE, "outputs", "Dataset_II")
os.makedirs(OUT_DIR, exist_ok=True)

TARGET    = "PVS"
SD_CUT    = 10.0   # Near/far-field boundary (identified by breakpoint analysis)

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
    """Load Dataset II (de-identified iron-ore mine) and add derived columns:
    scaled distance SD = Dist / sqrt(Qret), log10/ln transforms, a per-blast
    identifier (BlastID), and the f_max/f_mean dominant frequencies."""
    df = pd.read_excel(DATA_PATH)
    df = df.rename(columns={"Diametro (pol)":"Phi","Nº de furos":"N_furos",
        "Qtotal":"Qtot","Q/retardo":"Qret","Distance":"Dist"})
    df = df.dropna(subset=["vt","vv","vl","PVS"]).reset_index(drop=True)
    # Identifiers
    df["BlastID"] = (df["Xd"].round(2).astype(str)+"_"+
                      df["Yd"].round(2).astype(str)+"_"+
                      df["Zd"].round(0).astype(int).astype(str))
    # Derived features
    df["SD"]      = df["Dist"]/np.sqrt(df["Qret"])
    df["logDist"] = np.log10(df["Dist"])
    df["logQret"] = np.log10(df["Qret"])
    df["logQtot"] = np.log10(df["Qtot"])
    df["logSD"]   = np.log10(df["SD"])
    # Natural log for the attenuation analysis (ln form of the general
    # power law, Eq. 3 of the manuscript)
    df["lnD"]     = np.log(df["Dist"])
    df["lnQ"]     = np.log(df["Qret"])
    df["lnPVS"]   = np.log(df[TARGET])
    # Frequency
    df["f_max"]   = df[["ft","fv","fl"]].max(axis=1)
    df["f_mean"]  = df[["ft","fv","fl"]].mean(axis=1)
    return df

# =====================================================================
# 2. EXPLORATORY ANALYSIS
# =====================================================================
def run_exploratory(df):
    print("\n" + "="*74 + "\nEXPLORATORY DATA ANALYSIS\n" + "="*74)
    num_cols = ["H","Phi","N_furos","Qtot","Qret","Dist","SD",
                "Xd","Yd","Zd","Xm","Ym","Zm","PVS","vt","vv","vl",
                "ft","fv","fl"]
    desc = df[num_cols].describe().T
    desc["skew"] = df[num_cols].skew(); desc["kurtosis"] = df[num_cols].kurtosis()
    desc["CV"] = desc["std"]/desc["mean"].replace(0,np.nan)
    desc.round(3).to_csv(f"{OUT_DIR}/01_descriptive_stats.csv")
    print(desc.round(3).to_string())

    # Normality
    norm_rows = []
    for col in ["Dist","Qret","Qtot","SD","PVS"]:
        w_r,p_r=stats.shapiro(df[col]); w_l,p_l=stats.shapiro(np.log10(df[col]))
        norm_rows.append({"variable":col,"W_raw":round(w_r,4),"p_raw":f"{p_r:.2e}",
                          "W_log10":round(w_l,4),"p_log10":f"{p_l:.2e}"})
    pd.DataFrame(norm_rows).to_csv(f"{OUT_DIR}/01_normality.csv",index=False)

    # Outliers
    outlier_mask = mahalanobis_mask(np.log10(df[["Dist", "Qret", "PVS"]].values), p=0.01)
    print(f"\n[Outliers] Mahalanobis p<0.01: {outlier_mask.sum()}/{len(df)}")

    # Correlation matrix restricted to the independent blast measurements
    # plus the target (7 variables). Coordinates are kept as model features
    # but excluded here (location is independent of blast design by
    # convention; the one exception, Phi vs Zd, is reported separately),
    # and logSD is excluded as an exact combination of logDist and logQret.
    # Display labels use the manuscript's English mathematical notation.
    cols_c = ["H","Phi","N_furos","logQtot","logQret","logDist","logPVS"]
    disp = {"H":"$H$","Phi":r"$\Phi$","N_furos":"$N$",
            "logQtot":r"$\log Q_{\mathrm{tot}}$","logQret":r"$\log Q_{\mathrm{delay}}$",
            "logDist":r"$\log D$","logPVS":r"$\log PVS$"}
    labels=[disp[c] for c in cols_c]
    dl = df[cols_c[:-1]].copy(); dl["logPVS"]=np.log10(df[TARGET])
    corr = dl.corr("pearson")
    r_phi_zd = df["Phi"].corr(df["Zd"])
    print(f"\n[Design-location confounding] r(Phi, Zd) = {r_phi_zd:.3f}")
    fig,ax=plt.subplots(figsize=(6.2,5.2))
    im=ax.imshow(corr.values,cmap="RdBu_r",vmin=-1,vmax=1)
    ax.set_xticks(range(len(cols_c))); ax.set_xticklabels(labels,rotation=45,ha="right",fontsize=12)
    ax.set_yticks(range(len(cols_c))); ax.set_yticklabels(labels,fontsize=12)
    for i in range(len(cols_c)):
        for j in range(len(cols_c)):
            v=corr.values[i,j]
            ax.text(j,i,f"{v:.2f}",ha="center",va="center",
                     color="white" if abs(v)>0.55 else "black",fontsize=10)
    cb=plt.colorbar(im,ax=ax,shrink=0.82)
    cb.ax.tick_params(labelsize=10)
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/fig_correlation_matrix.png",dpi=300,bbox_inches="tight")
    plt.close()

    # Multicollinearity diagnostic. The astronomical condition number of the
    # full 7-feature design is driven by the EXACT dependence
    # logSD = logDist - 0.5*logQret; the near-identity Qtot ~ N*Qret keeps the
    # design ill-conditioned even after that column is removed.
    from numpy.linalg import cond
    X_full = df[["H","Phi","N_furos","logQtot","logQret","logDist","logSD"]].values
    X_noSD = df[["H","Phi","N_furos","logQtot","logQret","logDist"]].values
    X_pars = df[["logSD"]].values
    print(f"\n[Multicollinearity] Condition number:")
    print(f"  Full 7-feature matrix (incl. exact logSD column): {cond(X_full):.1e}")
    print(f"  Without the exact logSD column:                   {cond(X_noSD):.1e}")
    print(f"  Parsimonious (logSD):                             {cond(X_pars):.1e}")

    return outlier_mask

# =====================================================================
# 3. FEATURE SPECIFICATIONS
# =====================================================================
@dataclass
class FeatSpec:
    name: str
    cols_ml: List[str]
    cols_emp: List[str]    # parsimonious for OLS (avoids multicollinearity)
    has_spatial: bool

FEAT_BASE = FeatSpec("base",
    cols_ml=["H","Phi","N_furos","logQtot","logQret","logDist","logSD","Dist"],
    cols_emp=["logDist","logQret","Dist"],    # free power law + raw D for attenuation
    has_spatial=False)

FEAT_COORDS = FeatSpec("base+coords",
    cols_ml=["H","Phi","N_furos","logQtot","logQret","logDist","logSD","Dist",
             "Xd","Yd","Zd","Xm","Ym","Zm"],
    cols_emp=["logDist","logQret","Dist","Xd","Yd","Zd","Xm","Ym","Zm"],
    has_spatial=True)

# =====================================================================
# 4. MODEL BUILDING AND TUNING
# =====================================================================
# Hyperparameter grids (kept local: Dataset II uses a larger (64,32) net for its
# richer feature set). The factory (make_ann/make_svr), grid-search loop (tune)
# and metrics are shared in models.py.
# Wider factorial grid: 5 architectures x 3 L2-regularisations x 2 activations = 30.
ANN_GRID = [dict(hidden_layer_sizes=h, alpha=a, learning_rate_init=1e-3,
                 activation=act, batch_size=32)
            for h in ((16,), (32,), (64,), (32,16), (64,32))
            for a in (1e-4, 1e-3, 1e-2)
            for act in ("relu", "tanh")]
# Wider factorial grid: C x epsilon x gamma = 5 x 3 x 3 = 45 (literature-common ranges).
SVR_GRID = [dict(C=C, epsilon=eps, gamma=g)
            for C in (0.1, 1.0, 10.0, 100.0, 1000.0)
            for eps in (0.01, 0.05, 0.10)
            for g in ("scale", 0.1, 1.0)]

# Thin wrappers over the shared tuner. ANN uses fewer iterations in the inner CV
# (1000) than for the final refit (2500, specific to this dataset).
def tune_ann(X, y):
    return tune(ANN_GRID, X, y, lambda c: make_ann(c, 1000), lambda c: make_ann(c, 2500))
def tune_svr(X, y):
    return tune(SVR_GRID, X, y, make_svr, make_svr)

# =====================================================================
# 5. EXPERIMENT A: RANDOM SPLIT
# =====================================================================
def run_random_split(df, feat, target=TARGET):
    """Experiment A: 70/30 random split; fits and scores all seven models (EDML
    variants predict the empirical residual, restored as y_emp + r_hat). The
    split is stratified by BlastID only when every blast has >= 2 records;
    this dataset has singleton blasts, so it runs UNSTRATIFIED (same-blast
    records still fall on both sides of the split, which is what the
    coordinate-leakage analysis relies on). Stores held-out scaled distances
    for the later near/far breakdown."""
    print(f"\n{'='*74}\n[Random Split 70/30] features = {feat.name}\n{'='*74}")
    y = np.log10(df[target].values)
    X_ml = df[feat.cols_ml].values; X_emp = df[feat.cols_emp].values
    b = df["BlastID"].astype("category").cat.codes.values
    counts = pd.Series(b).value_counts()
    strat = b if counts.min()>=2 else None
    if strat is None:
        print("  [note] blasts with <2 records present -> split is UNSTRATIFIED")
    idx=np.arange(len(y))
    itr,ite=train_test_split(idx,test_size=0.30,stratify=strat,random_state=RANDOM_STATE)

    out = {}
    t0=time.perf_counter()
    emp=empirical_ols(feat.cols_emp).fit(X_emp[itr],y[itr])  # gamma >= 0 (Sec. 2.1)
    ye_te=emp.predict(X_emp[ite]); ye_tr=emp.predict(X_emp[itr])
    out["Empirical"]={**metrics(y[ite],ye_te),"y_pred":ye_te,"y_obs":y[ite],
                      "time_s":time.perf_counter()-t0}

    t0=time.perf_counter()
    ann=tune_ann(X_ml[itr],y[itr])
    out["ANN"]={**metrics(y[ite],ann.predict(X_ml[ite])),"y_pred":ann.predict(X_ml[ite]),"y_obs":y[ite],
                "time_s":time.perf_counter()-t0}

    t0=time.perf_counter()
    svr=tune_svr(X_ml[itr],y[itr])
    out["SVR"]={**metrics(y[ite],svr.predict(X_ml[ite])),"y_pred":svr.predict(X_ml[ite]),"y_obs":y[ite],
                "time_s":time.perf_counter()-t0}

    res_tr=y[itr]-ye_tr
    t0=time.perf_counter()
    ae=tune_ann(X_ml[itr],res_tr); y_ae=ye_te+ae.predict(X_ml[ite])
    out["ANN+EDML"]={**metrics(y[ite],y_ae),"y_pred":y_ae,"y_obs":y[ite],
                     "time_s":time.perf_counter()-t0}

    t0=time.perf_counter()
    se=tune_svr(X_ml[itr],res_tr); y_se=ye_te+se.predict(X_ml[ite])
    out["SVR+EDML"]={**metrics(y[ite],y_se),"y_pred":y_se,"y_obs":y[ite],
                     "time_s":time.perf_counter()-t0}

    t0=time.perf_counter()
    xgb=tune_xgb(X_ml[itr],y[itr]); y_xg=xgb.predict(X_ml[ite])
    out["XGBoost"]={**metrics(y[ite],y_xg),"y_pred":y_xg,"y_obs":y[ite],
                    "time_s":time.perf_counter()-t0}

    t0=time.perf_counter()
    xe=tune_xgb(X_ml[itr],res_tr); y_xe=ye_te+xe.predict(X_ml[ite])
    out["XGBoost+EDML"]={**metrics(y[ite],y_xe),"y_pred":y_xe,"y_obs":y[ite],
                         "time_s":time.perf_counter()-t0}

    # Store SD for near/far eval
    out["_SD_te"] = df["SD"].values[ite]
    out["_y_te"]  = y[ite]

    for m,r in out.items():
        if m.startswith("_"): continue
        print(f"  {m:12s} | R²={r['R2']:.4f} | RMSE={r['RMSE']:.4f}")
    return f"RS | {feat.name}", out

# =====================================================================
# 6. EXPERIMENT B: LOBO
# =====================================================================
def run_lobo(df, feat, target=TARGET):
    """Experiment B: Leave-One-Blast-Out CV (each of the ~30 blast events held out
    in turn), with per-fold nested-CV tuning. Returns (label, out) with pooled
    out-of-fold predictions and the held-out scaled distances."""
    print(f"\n{'='*74}\n[LOBO] features = {feat.name}\n{'='*74}")
    y=np.log10(df[target].values)
    X_ml=df[feat.cols_ml].values; X_emp=df[feat.cols_emp].values
    bids=df["BlastID"].values; blasts=np.unique(bids)

    preds={m:[] for m in MODEL_NAMES}; obs=[]; bacc=[]; sd_acc=[]
    for bh in blasts:
        mte=bids==bh; mtr=~mte
        emp=empirical_ols(feat.cols_emp).fit(X_emp[mtr],y[mtr])  # gamma >= 0 (Sec. 2.1)
        ye_te=emp.predict(X_emp[mte]); ye_tr=emp.predict(X_emp[mtr])
        ann=tune_ann(X_ml[mtr],y[mtr]); svr=tune_svr(X_ml[mtr],y[mtr])  # nested CV: re-tune per fold
        res_tr=y[mtr]-ye_tr
        ae=tune_ann(X_ml[mtr],res_tr); se=tune_svr(X_ml[mtr],res_tr)
        xgb=tune_xgb(X_ml[mtr],y[mtr]); xe=tune_xgb(X_ml[mtr],res_tr)
        preds["Empirical"].append(ye_te)
        preds["ANN"].append(ann.predict(X_ml[mte]))
        preds["SVR"].append(svr.predict(X_ml[mte]))
        preds["ANN+EDML"].append(ye_te+ae.predict(X_ml[mte]))
        preds["SVR+EDML"].append(ye_te+se.predict(X_ml[mte]))
        preds["XGBoost"].append(xgb.predict(X_ml[mte]))
        preds["XGBoost+EDML"].append(ye_te+xe.predict(X_ml[mte]))
        obs.append(y[mte]); bacc.append(np.full(mte.sum(),bh))
        sd_acc.append(df["SD"].values[mte])

    y_obs=np.concatenate(obs); b_te=np.concatenate(bacc); SD_all=np.concatenate(sd_acc)
    out={}
    for m in MODEL_NAMES:
        yp=np.concatenate(preds[m])
        out[m]={**metrics(y_obs,yp),"y_pred":yp,"y_obs":y_obs,"b_te":b_te}
    out["_SD_all"]=SD_all; out["_y_obs"]=y_obs

    for m,r in out.items():
        if m.startswith("_"): continue
        print(f"  {m:12s} | R²={r['R2']:.4f} | RMSE={r['RMSE']:.4f}")
    return f"LOBO | {feat.name}", out

# =====================================================================
# 7. NEAR/FAR-FIELD EVALUATION
# =====================================================================
def eval_near_far(exp_name, out, sd_key="_SD_all"):
    """Evaluate metrics by SD regime on already-computed predictions."""
    SD = out.get(sd_key, out.get("_SD_te"))
    y_obs = out.get("_y_obs", out.get("_y_te"))
    if SD is None: return

    print(f"\n  Near/Far breakdown (SD_cut={SD_CUT}):")
    rows = []
    for regime, mask in [("Near SD<10", SD<SD_CUT),
                          ("Far SD≥10", SD>=SD_CUT),
                          ("Full", np.ones(len(SD),bool))]:
        for mn in MODEL_NAMES:
            yp = out[mn]["y_pred"]
            if mask.sum()<3: continue
            m = metrics(y_obs[mask], yp[mask])
            rows.append({"experiment":exp_name,"regime":regime,"model":mn,**m})
            if regime != "Full":
                print(f"    {regime:12s} | {mn:12s} | R²={m['R2']:.4f} | RMSE={m['RMSE']:.4f}")
    return rows

# =====================================================================
# 8. BREAKPOINT ANALYSIS
# =====================================================================
def run_breakpoint(df):
    """Locate the near/far-field boundary by a two-segment piecewise-linear fit of
    log10(PVS) on log10(SD); returns SD_crit, the cut that maximises the combined
    two-segment R^2 (compared against the single-regression baseline)."""
    print(f"\n{'='*74}\nBREAKPOINT ANALYSIS (SD_crit)\n{'='*74}")
    logSD=np.log10(df["SD"].values); logPVS=np.log10(df[TARGET].values)

    candidates=np.linspace(np.percentile(logSD,15),np.percentile(logSD,85),200)
    results=[]
    for ls in candidates:
        left=logSD<=ls; right=logSD>ls
        if left.sum()<15 or right.sum()<15: continue
        sl_l,il_l,rl,_,_=stats.linregress(logSD[left],logPVS[left])
        sl_r,ir_r,rr,_,_=stats.linregress(logSD[right],logPVS[right])
        pred=np.empty_like(logPVS)
        pred[left]=il_l+sl_l*logSD[left]; pred[right]=ir_r+sl_r*logSD[right]
        results.append({"logSD_break":ls,"SD_break":10**ls,
            "R2":r2_score(logPVS,pred),"slope_near":sl_l,"slope_far":sl_r,
            "n_near":left.sum(),"n_far":right.sum()})
    df_bp=pd.DataFrame(results)
    best=df_bp.loc[df_bp["R2"].idxmax()]

    # Single regression
    sl_s,il_s,rs,_,_=stats.linregress(logSD,logPVS)

    print(f"  Optimal: SD_crit = {best['SD_break']:.1f} m/kg^0.5 (R²={best['R2']:.4f})")
    print(f"  Single regression R²={rs**2:.4f}")
    print(f"  Slopes: near={best['slope_near']:.3f}, far={best['slope_far']:.3f}")

    # Plot
    fig,ax=plt.subplots(figsize=(10,6))
    ax.plot(df_bp["SD_break"],df_bp["R2"],"b-",lw=2)
    ax.axvline(best["SD_break"],color="r",ls="--",lw=2,
        label=f"SD_crit={best['SD_break']:.1f} (R²={best['R2']:.4f})")
    ax.axhline(rs**2,color="gray",ls=":",lw=1.5,label=f"Single R²={rs**2:.4f}")
    ax.set_xlabel("Breakpoint SD (m/kg$^{0.5}$)"); ax.set_ylabel("Combined R²")
    ax.set_title("Piecewise regression — optimal SD breakpoint")
    ax.legend(fontsize=11); ax.grid(True,ls="--",lw=0.5,alpha=0.7)
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/fig_breakpoint.png",dpi=300,bbox_inches="tight"); plt.close()
    return best["SD_break"]

# =====================================================================
# 9. ATTENUATION GRID SEARCH (3 forms × 3 regimes)
# =====================================================================
def run_attenuation_per_regime(df):
    """Grid search for γ in ln(PPV) = lnC + a·lnQ − b·lnD − γ·g(D)
    for g(D) ∈ {D, √D, D²} and regime ∈ {Full, Near, Far}."""
    print(f"\n{'='*74}\nATTENUATION GRID SEARCH (3 forms × 3 regimes)\n{'='*74}")

    y=df["lnPVS"].values; D=df["Dist"].values
    lnD=df["lnD"].values; lnQ=df["lnQ"].values
    X_ols=np.column_stack([lnQ,lnD])
    near=(df["SD"]<SD_CUT).values

    forms = {
        "exp(−γD)":   (D,         np.linspace(0,0.020,201)),
        "exp(−γ√D)":  (np.sqrt(D),np.linspace(0,0.200,201)),
        "exp(−γD²)":  (D**2,      np.linspace(0,0.0001,201)),
    }
    regimes = {"Full":np.ones(len(df),bool), "Near":near, "Far":~near}

    all_results = {}
    kf=KFold(n_splits=5,shuffle=True,random_state=RANDOM_STATE)

    for fname,(gD,gamma_grid) in forms.items():
        for rname,rmask in regimes.items():
            if rmask.sum()<15: continue
            y_sub=y[rmask]; gD_sub=gD[rmask]; X_sub=X_ols[rmask]
            gs=[]
            for g in gamma_grid:
                y_star=y_sub+g*gD_sub
                rmses=[]
                for tr,va in kf.split(X_sub):
                    emp=LinearRegression().fit(X_sub[tr],y_star[tr])
                    yp=emp.predict(X_sub[va])-g*gD_sub[va]
                    rmses.append(np.sqrt(mean_squared_error(y_sub[va],yp)))
                gs.append({"gamma":g,"RMSE":float(np.mean(rmses))})
            df_gs=pd.DataFrame(gs)
            best=df_gs.loc[df_gs["RMSE"].idxmin()]
            g_opt=best["gamma"]
            # Fit with best γ
            y_star_opt=y_sub+g_opt*gD_sub
            emp_opt=LinearRegression().fit(X_sub,y_star_opt)
            a=emp_opt.coef_[0]; b=-emp_opt.coef_[1]; C=np.exp(emp_opt.intercept_)
            r2=r2_score(y_sub,emp_opt.predict(X_sub)-g_opt*gD_sub)
            key=f"{fname}|{rname}"
            all_results[key]={"gamma_opt":g_opt,"RMSE":best["RMSE"],
                               "a":a,"b":b,"C":C,"R2":r2,"df_gs":df_gs,
                               "form":fname,"regime":rname,"n":rmask.sum()}
            if g_opt>0:
                D_half=np.log(2)/g_opt if fname=="exp(−γD)" else None
                dh_str=f", D₁/₂={D_half:.0f}m" if D_half else ""
            else:
                dh_str=""
            print(f"  {fname:12s} | {rname:5s} (n={rmask.sum():3d}): "
                  f"γ={g_opt:.6f}, R²={r2:.4f}{dh_str}")

    # Summary plot
    fig,axes=plt.subplots(1,3,figsize=(18,5.5))
    colors_r={"Full":"#2ca02c","Near":"#d62728","Far":"#1f77b4"}
    for ax,fname in zip(axes,["exp(−γD)","exp(−γ√D)","exp(−γD²)"]):
        for rname in ["Full","Near","Far"]:
            key=f"{fname}|{rname}"
            if key not in all_results: continue
            res=all_results[key]; df_gs=res["df_gs"]
            rmse0=df_gs.loc[df_gs["gamma"]==0,"RMSE"].values[0]
            rel=(df_gs["RMSE"]-rmse0)/rmse0*100
            ax.plot(df_gs["gamma"],rel,"-",color=colors_r[rname],lw=2,label=rname)
            if res["gamma_opt"]>0:
                best_rel=(res["RMSE"]-rmse0)/rmse0*100
                ax.plot(res["gamma_opt"],best_rel,"o",color=colors_r[rname],
                         ms=8,markeredgecolor="k",zorder=5)
        ax.axhline(0,color="gray",ls=":",lw=1)
        ax.set_xlabel("γ"); ax.set_ylabel("Δ RMSE from γ=0 (%)")
        ax.set_title(fname); ax.legend(fontsize=10)
        ax.grid(True,ls="--",lw=0.5,alpha=0.7)
    plt.suptitle("Attenuation grid search — per regime and functional form",fontsize=13)
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/fig_attenuation_per_regime.png",dpi=300,bbox_inches="tight")
    plt.close()

    # Save table
    rows=[]
    for k,v in all_results.items():
        rows.append({"form":v["form"],"regime":v["regime"],"n":v["n"],
                     "gamma_opt":round(v["gamma_opt"],6),"R2":round(v["R2"],4),
                     "a":round(v["a"],4),"b":round(v["b"],4),"C":round(v["C"],4)})
    pd.DataFrame(rows).to_csv(f"{OUT_DIR}/attenuation_results.csv",index=False)
    return all_results

# =====================================================================
# 10. SIMPSON'S PARADOX DIAGNOSTIC
# =====================================================================
def run_simpson_diagnostic(df):
    """Attenuation coefficient gamma by regime (full / near / far) from the
    unrestricted OLS fit, with standard errors, p-values and 95% CIs, plus the
    log PVS ~ log SD slopes. Demonstrates the Simpson reversal (a globally
    negative gamma masking a genuinely positive near-field gamma). Writes
    simpson_gamma.csv."""
    print(f"\n{'='*74}\nSIMPSON'S PARADOX DIAGNOSTIC\n{'='*74}")
    y=df["lnPVS"].values; D=df["Dist"].values
    lnD=df["lnD"].values; lnQ=df["lnQ"].values
    near=(df["SD"]<SD_CUT).values
    gammas={}; gamma_rows=[]
    for label,mask in [("Full",np.ones(len(df),bool)),("Near",near),("Far",~near)]:
        # OLS y = b0 + b1 lnQ + b2 lnD + b3 D  (γ = -b3, already in ln space);
        # standard errors from σ²(XᵀX)⁻¹ give the CI/p-value reported in the text.
        Xc=np.column_stack([np.ones(int(mask.sum())),lnQ[mask],lnD[mask],D[mask]])
        yc=y[mask]
        XtX_inv=np.linalg.inv(Xc.T@Xc); beta=XtX_inv@Xc.T@yc
        resid=yc-Xc@beta; nobs=len(yc); kpar=Xc.shape[1]
        se=np.sqrt(np.diag((resid@resid/(nobs-kpar))*XtX_inv))
        b3=beta[3]; g=-b3; g_se=se[3]
        pval=2.0*stats.t.sf(abs(b3/g_se), nobs-kpar)
        tcrit=stats.t.ppf(0.975, nobs-kpar); lo,hi=g-tcrit*g_se, g+tcrit*g_se
        gammas[label]=g
        dh = f", D₁/₂={np.log(2)/g:.1f}m" if g>0 else ""
        print(f"  {label:5s}: γ={g:+.6f} ± {g_se:.6f} (SE)  p={pval:.4g}  "
              f"95%CI=[{lo:+.6f},{hi:+.6f}]{dh}")
        gamma_rows.append({"regime":label,"n":nobs,"gamma":g,"se":g_se,
                           "p":pval,"ci_lo":lo,"ci_hi":hi})
    pd.DataFrame(gamma_rows).to_csv(f"{OUT_DIR}/simpson_gamma.csv",index=False)

    # Simpson's paradox figure — two panels; the regime-resolved gamma values
    # are reported in the manuscript text with uncertainties
    logSD=np.log10(df["SD"].values); logPVS=np.log10(df[TARGET].values)
    # SD-domain slopes feeding the hinge (manuscript reports β = -slope)
    sl_glob=stats.linregress(logSD,logPVS).slope
    sl_far=stats.linregress(logSD[~near],logPVS[~near]).slope
    print(f"  SD slopes (logPVS~logSD): global={sl_glob:.3f} (β={-sl_glob:.2f}), "
          f"far={sl_far:.3f} (β={-sl_far:.2f})")
    fig,axes=plt.subplots(1,2,figsize=(7.6,3.8))

    # (a) Hinge
    ax=axes[0]
    ax.scatter(logSD[near],logPVS[near],s=18,alpha=0.55,c="#d62728",label="Near (SD<10)")
    ax.scatter(logSD[~near],logPVS[~near],s=18,alpha=0.55,c="#1f77b4",label="Far (SD≥10)")
    for mask,c in [(near,"#d62728"),(~near,"#1f77b4")]:
        sl,ic,_,_,_=stats.linregress(logSD[mask],logPVS[mask])
        xf=np.linspace(logSD[mask].min(),logSD[mask].max(),100)
        ax.plot(xf,ic+sl*xf,c=c,ls="--",lw=2)
    sl_g,ic_g,_,_,_=stats.linregress(logSD,logPVS)
    xf=np.linspace(logSD.min(),logSD.max(),100)
    ax.plot(xf,ic_g+sl_g*xf,"k-",lw=1.8,label=f"Global: slope={sl_g:.2f}")
    ax.set_xlabel("log₁₀(SD)",fontsize=11); ax.set_ylabel("log₁₀(PVS)",fontsize=11)
    ax.set_title("(a) Global slope vs. within-regime slopes",fontsize=10.5)
    ax.tick_params(labelsize=10)
    ax.legend(fontsize=9); ax.grid(True,ls="--",lw=0.5,alpha=0.6)

    # (b) Residual vs D
    ax=axes[1]
    resid=logPVS-(ic_g+sl_g*logSD)
    ax.scatter(D[near],resid[near],s=18,alpha=0.55,c="#d62728",label="Near")
    ax.scatter(D[~near],resid[~near],s=18,alpha=0.55,c="#1f77b4",label="Far")
    sl_r,ic_r,rv_r,_,_=stats.linregress(D,resid)
    ax.plot([D.min(),D.max()],[ic_r+sl_r*D.min(),ic_r+sl_r*D.max()],
             "k-",lw=1.8,label=f"slope={sl_r:.5f}")
    ax.axhline(0,color="gray",ls=":",lw=1)
    ax.set_xlabel("Distance D (m)",fontsize=11)
    ax.set_ylabel("Residual of pure power law",fontsize=11)
    ax.set_title("(b) D term compensates the over-steep slope",fontsize=10.5)
    ax.tick_params(labelsize=10)
    ax.legend(fontsize=9); ax.grid(True,ls="--",lw=0.5,alpha=0.6)

    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/fig_simpson_paradox.png",dpi=300,bbox_inches="tight")
    plt.close()
    return gammas

# =====================================================================
# 11. FREQUENCY ANALYSIS
# =====================================================================
def run_frequency_analysis(df):
    """Frequency analysis: per-component dominant-frequency decay with distance
    (f ~ D^b), near- vs far-field median f_max, and whether frequency adds
    information beyond distance (correlation of log f_max with the empirical
    residual, and the in-sample Delta-R^2 of adding it). Writes frequency_stats.csv."""
    print(f"\n{'='*74}\nFREQUENCY ANALYSIS\n{'='*74}")

    # Correlations
    logPVS=np.log10(df[TARGET].values); logD=df["logDist"].values
    print("\n  Pearson correlations:")
    for fc in ["ft","fv","fl","f_max"]:
        r,p=stats.pearsonr(df[fc],logD)
        print(f"    {fc:6s} vs logD:  r={r:+.3f}  p={p:.2e}")
    for fc in ["f_max","f_mean"]:
        r,p=stats.pearsonr(np.log10(df[fc]),logPVS)
        print(f"    log({fc:4s}) vs logPVS: r={r:+.3f}  p={p:.2e}")

    # Does frequency add information beyond distance? Correlate log f_max with the
    # empirical-model residual, and measure the in-sample R² gain from adding it.
    Xe=np.column_stack([np.ones(len(df)),df["logQret"].values,
                        df["logDist"].values,df["Dist"].values])
    be=np.linalg.lstsq(Xe,logPVS,rcond=None)[0]; resid_emp=logPVS-Xe@be
    r_fr,p_fr=stats.pearsonr(np.log10(df["f_max"].values),resid_emp)
    Xf=np.column_stack([Xe,np.log10(df["f_max"].values)])
    bf=np.linalg.lstsq(Xf,logPVS,rcond=None)[0]
    sst=float(((logPVS-logPVS.mean())**2).sum())
    r2_e=1.0-float(((logPVS-Xe@be)**2).sum())/sst
    r2_f=1.0-float(((logPVS-Xf@bf)**2).sum())/sst
    print(f"    corr(log f_max, empirical residual): r={r_fr:+.3f}  p={p_fr:.2e}")
    print(f"    ΔR² from adding log f_max: {r2_f-r2_e:+.3f}  (R²: {r2_e:.3f} → {r2_f:.3f})")
    pd.DataFrame([{"r_resid_fmax":r_fr,"p":p_fr,"R2_emp":r2_e,
                   "R2_emp_plus_fmax":r2_f,"delta_R2":r2_f-r2_e}]).to_csv(
                   f"{OUT_DIR}/frequency_stats.csv",index=False)

    # Frequency decay exponent per component
    print("\n  Frequency decay: f ∝ D^b")
    for fc,lbl in zip(["ft","fv","fl"],["Transverse","Vertical","Longitudinal"]):
        mask=df[fc]>0
        sl,_,rv,_,_=stats.linregress(logD[mask],np.log10(df.loc[mask,fc]))
        print(f"    {lbl:13s}: b={sl:.3f}, R²={rv**2:.3f}")

    # Attenuation by frequency tercile
    df_copy=df.copy()
    df_copy["f_tercile"]=pd.qcut(df_copy["f_max"],q=3,labels=["Low f","Mid f","High f"])

    fig,axes=plt.subplots(1,2,figsize=(7.6,3.8))

    # (a) Frequency vs distance
    ax=axes[0]
    for fc,c,lbl in zip(["ft","fv","fl"],["#e41a1c","#377eb8","#4daf4a"],
                          ["Transverse","Vertical","Longitudinal"]):
        ax.scatter(df["Dist"],df[fc],s=12,alpha=0.4,c=c,label=lbl)
        mask=df[fc]>0
        sl,ic,rv,_,_=stats.linregress(logD[mask],np.log10(df.loc[mask,fc]))
        Df=np.linspace(df["Dist"].min(),df["Dist"].max(),200)
        ax.plot(Df,10**(ic+sl*np.log10(Df)),c=c,ls="--",lw=1.8)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Distance (m)",fontsize=11)
    ax.set_ylabel("Dominant frequency (Hz)",fontsize=11)
    ax.set_title("(a) Frequency decay with distance",fontsize=10.5)
    ax.tick_params(labelsize=10)
    ax.legend(fontsize=9); ax.grid(True,which="both",ls="--",lw=0.5,alpha=0.5)

    # (b) PVS attenuation by frequency tercile
    ax=axes[1]
    colors_t={"Low f":"#2166ac","Mid f":"#92c5de","High f":"#b2182b"}
    for t in ["Low f","Mid f","High f"]:
        sub=df_copy[df_copy["f_tercile"]==t]
        ax.scatter(sub["Dist"],sub[TARGET],s=14,alpha=0.4,c=colors_t[t],
                    label=f"{t} ({sub['f_max'].min():.0f}–{sub['f_max'].max():.0f} Hz)")
        sl,ic,rv,_,_=stats.linregress(np.log10(sub["Dist"]),np.log10(sub[TARGET]))
        Df=np.linspace(sub["Dist"].min(),sub["Dist"].max(),200)
        ax.plot(Df,10**(ic+sl*np.log10(Df)),c=colors_t[t],ls="--",lw=2)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Distance (m)",fontsize=11); ax.set_ylabel("PVS (mm/s)",fontsize=11)
    ax.set_title("(b) PVS attenuation by frequency tercile",fontsize=10.5)
    ax.tick_params(labelsize=10)
    ax.legend(fontsize=9); ax.grid(True,which="both",ls="--",lw=0.5,alpha=0.5)

    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/fig_frequency_analysis.png",dpi=300,bbox_inches="tight")
    plt.close()

# =====================================================================
# 12. PLOTTING UTILITIES
# =====================================================================
# plot_obs_vs_pred, plot_residuals and plot_summary are imported from models.py.
def plot_near_far_r2(all_results, df, fn):
    """R² comparison by SD regime for RS and LOBO."""
    fig,axes=plt.subplots(1,2,figsize=(7.6,6.4))
    pairs=[(n,o) for n,o in all_results if "base" in n and "coords" not in n][:2]
    for k,(ax,(exp_name,out)) in enumerate(zip(axes,pairs)):
        SD=out.get("_SD_all",out.get("_SD_te"))
        yo=out.get("_y_obs",out.get("_y_te"))
        if SD is None: continue
        groups=[]
        for regime,mask in [(f"Near (SD<{SD_CUT:.0f})",SD<SD_CUT),
                             (f"Far (SD≥{SD_CUT:.0f})",SD>=SD_CUT),
                             ("Full range",np.ones(len(SD),bool))]:
            vals={mn:(r2_score(yo[mask],out[mn]["y_pred"][mask]) if mask.sum()>=3 else np.nan)
                  for mn in MODEL_NAMES}
            groups.append((regime,vals))
        dot_rows(ax, groups, show_ylabels=(k==0))
        ax.set_xlabel(r"$R^2$", fontsize=10)
        ax.set_title(exp_name.replace("RS |","Random split —").replace("LOBO |","LOBO —"),
                     fontsize=10)
    plt.tight_layout(); plt.savefig(fn,dpi=300,bbox_inches="tight"); plt.close()

# =====================================================================
# 13. MAIN
# =====================================================================
def main():
    """Full Dataset II pipeline: exploratory stats, multivariate-outlier removal,
    the USBM-coupling F-test, the breakpoint analysis, the random-split and LOBO
    experiments (base and +coords), the near/far breakdown, the attenuation +
    Simpson diagnostic, and the frequency analysis. Outputs to outputs/Dataset_II/."""
    print("="*74)
    print(f"DATASET II ANALYSIS — target = {TARGET}")
    print("="*74)

    df = load_data()
    print(f"Shape: {df.shape}, Blasts: {df['BlastID'].nunique()}")
    print(f"D=[{df['Dist'].min():.1f}, {df['Dist'].max():.1f}] m")
    print(f"PVS=[{df[TARGET].min():.3f}, {df[TARGET].max():.2f}] mm/s")
    print(f"SD=[{df['SD'].min():.2f}, {df['SD'].max():.1f}]")
    print(f"Near (SD<{SD_CUT}): {(df['SD']<SD_CUT).sum()} | Far: {(df['SD']>=SD_CUT).sum()}")

    # Exploratory (identify multivariate outliers on the full dataset, then
    # remove them prior to all modelling, breakpoint, and attenuation analyses)
    outlier_mask = run_exploratory(df)
    df = df.loc[~outlier_mask].reset_index(drop=True)
    print(f"[Outliers] removed {int(outlier_mask.sum())}; "
          f"modelling on {len(df)} records, {df['BlastID'].nunique()} blasts")

    # USBM scaled-distance coupling test (free-exponent a, b vs. a = -b/2; with D term)
    ft = coupling_ftest(np.log10(df[TARGET].values), df["logQret"].values,
                        df["logDist"].values, d_lin=df["Dist"].values)
    print(f"[USBM coupling] a={ft['a']:.3f} b={ft['b']:.3f} ratio={ft['ratio']:.3f} "
          f"F={ft['F']:.2f} p={ft['p']:.4g} (df=1,{ft['df2']})")
    pd.DataFrame([ft]).to_csv(f"{OUT_DIR}/coupling_ftest.csv", index=False)

    # Breakpoint
    sd_crit = run_breakpoint(df)

    # Experiments A+B: Random split and LOBO
    all_results = []
    nf_rows = []

    for feat in [FEAT_BASE, FEAT_COORDS]:
        tag=f"rs_{feat.name.replace('+','p')}"
        exp_name, out = run_random_split(df, feat)
        all_results.append((exp_name, out))
        plot_obs_vs_pred(f"Observed vs Predicted — {exp_name}", out,
                          f"{OUT_DIR}/fig_obs_pred_{tag}.png")
        plot_residuals(f"Residuals — {exp_name}", out,
                        f"{OUT_DIR}/fig_resid_{tag}.png")
        r = eval_near_far(exp_name, out, "_SD_te")
        if r: nf_rows.extend(r)

    for feat in [FEAT_BASE, FEAT_COORDS]:
        tag=f"lobo_{feat.name.replace('+','p')}"
        exp_name, out = run_lobo(df, feat)
        all_results.append((exp_name, out))
        plot_obs_vs_pred(f"Observed vs Predicted — {exp_name}", out,
                          f"{OUT_DIR}/fig_obs_pred_{tag}.png")
        plot_residuals(f"Residuals — {exp_name}", out,
                        f"{OUT_DIR}/fig_resid_{tag}.png")
        r = eval_near_far(exp_name, out, "_SD_all")
        if r: nf_rows.extend(r)

    # Summary
    plot_summary(all_results, f"{OUT_DIR}/fig_summary.png")

    # Near/far R² plot (base features, RS vs LOBO)
    base_results = [(n,o) for n,o in all_results if "coords" not in n]
    if len(base_results)>=2:
        plot_near_far_r2(base_results, df, f"{OUT_DIR}/fig_r2_nearfar.png")

    # Summary tables (metrics only; execution times go to a separate file so
    # the metrics CSV is bit-reproducible across runs)
    rows, trows = [], []
    for exp,out in all_results:
        for m in MODEL_NAMES:
            r=out[m]
            rows.append({"experiment":exp,"model":m,"RMSE":round(r["RMSE"],4),
                         "MAE":round(r["MAE"],4),"R2":round(r["R2"],4)})
            if r.get("time_s") is not None:
                trows.append({"experiment":exp,"model":m,
                              "time_s":round(r["time_s"],2)})
    pd.DataFrame(rows).to_csv(f"{OUT_DIR}/summary_table.csv",index=False)
    pd.DataFrame(trows).to_csv(f"{OUT_DIR}/training_times.csv",index=False)
    if nf_rows:
        pd.DataFrame(nf_rows).to_csv(f"{OUT_DIR}/nearfar_table.csv",index=False)

    print(f"\n{'='*74}\nSUMMARY\n{'='*74}")
    print(pd.DataFrame(rows).to_string(index=False))

    # Experiment E: Attenuation per regime
    run_attenuation_per_regime(df)

    # Experiment F: Simpson's paradox
    run_simpson_diagnostic(df)

    # Experiment G: Frequency analysis
    run_frequency_analysis(df)

    print(f"\n\nAll outputs saved to: {OUT_DIR}")

if __name__ == "__main__":
    main()
