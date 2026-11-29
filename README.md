# PPV prediction with Empirical-Driven Machine Learning (EDML) + Data-Driven Models

Reproducible code for the article *"When Does Machine Learning Improve on
Empirical Peak-Particle-Velocity Models? A Residual Empirical-Driven Formulation
and the Role of Evaluation Protocols"*, submitted to the
*International Journal of Rock Mechanics and Mining Sciences* (IJRMMS).
It predicts Peak Particle Velocity (PPV) from rock-blasting parameters and
benchmarks **seven models** under both random-split and group-aware
cross-validation:

> **Empirical** (free-exponent power law), **ANN**, **SVR**, **XGBoost**, and the
> residual EDML variants **ANN+EDML**, **SVR+EDML**, **XGBoost+EDML**.

The EDML variants predict only the *residual* of the empirical power law
(`ŷ = ŷ_emp + r̂`); the physical baseline is restored analytically.

## Layout

```
.
├── models.py                  # shared core: model factory, tuner, metrics,
│                              #   coupling F-test, Mahalanobis, plots, XGBoost
├── 01_dataset01_analysis.py   # Dataset I  — Hammed et al. (2018), 10 quarries (Nigeria)
├── 02_dataset02_analysis.py   # Dataset II — single iron-ore mine (Brazil), near/far field
├── synthetic_study.py         # controlled synthetic scenarios A, B, B-extrapolation, C
├── 03_shap_analysis.py        # SHAP feature attribution (all 7 models, 3 datasets)
├── extended_core.py           # shared core of the extended analyses (10–19): datasets,
│                              #   extended model roster, fold evaluation, scoring
├── 10_extended_benchmark.py   # classical baselines (USBM, A–H, General, CMRI), piecewise
│                              #   empirical, input-feature EDML; near/far by SD_cut
├── 11_spatial_block_cv.py     # spatial block CV (DI, DII, Scenarios C and D)
├── 12_few_shot.py             # few-shot recalibration at a held-out site (DI, Scenario C)
├── 13_interpretability_physics.py  # permutation/ablation, ALE + conditional importance of H,
│                              #   monotonicity diagnostics
├── 14_regimes_and_trees.py    # SD_cut sensitivity, breakpoint bootstrap, LOSO error decomposition
├── 15_hparam_sensitivity.py   # SVR / SVR+EDML over the 45-config grid; nested-CV selections
├── 16_dataset_comparison.py   # distributions, KS statistics, residual ICC of the two datasets
├── 17_bias_variance.py        # bias–variance decomposition on Scenario B
├── 18_extrapolation_edml_input.py  # residual vs input-feature EDML under extrapolation
├── 19_article_figures.py      # vector PDFs of the manuscript figures
├── data/
│   ├── Dataset_01.xlsx        # public (Hammed et al. 2018, Data in Brief)
│   └── Dataset_02.xlsx        # de-identified data, bundled here (see Data availability)
├── requirements.txt           # pinned Python dependencies
└── outputs/                   # created on the first run: CSV tables + figures (not versioned)
```

Each script discovers its own location (`__file__`), so the repository runs from
anywhere without editing paths.

## Setup

```bash
python3 -m venv venv
venv/bin/python -m pip install -r requirements.txt
```

## Reproducing the results

```bash
venv/bin/python 01_dataset01_analysis.py   # ~10–20 min -> outputs/Dataset_I/
venv/bin/python 02_dataset02_analysis.py   # ~30–40 min -> outputs/Dataset_II/
venv/bin/python synthetic_study.py         # ~10–15 min -> outputs/Synthetic/
venv/bin/python 03_shap_analysis.py        # ~3–25 min  -> outputs/SHAP/
# extended analyses -> outputs/Extended/
venv/bin/python 10_extended_benchmark.py DI    # and: ... DII
venv/bin/python 11_spatial_block_cv.py
venv/bin/python 12_few_shot.py
venv/bin/python 13_interpretability_physics.py
venv/bin/python 14_regimes_and_trees.py
venv/bin/python 15_hparam_sensitivity.py
venv/bin/python 16_dataset_comparison.py
venv/bin/python 17_bias_variance.py
venv/bin/python 18_extrapolation_edml_input.py
venv/bin/python 19_article_figures.py      # -> outputs/Article_figures/
```

**Empirical anchor with γ ≥ 0.** Whenever the empirical design contains the
linear distance term (`D`, Dataset II), it is fitted by `models.AttenuationOLS`
under the physical constraint γ ≥ 0 (β₃ ≤ 0 on raw D). With a single inequality
constraint the least-squares solution is exact: the unconstrained fit is kept if
admissible, otherwise the model is refitted without `D`. The constraint is active
on the base features of Dataset II and never with coordinates. The attenuation
grid search and the Simpson diagnostic (`simpson_gamma.csv`, `sdcut_gamma.csv`)
remain unconstrained on purpose, since they measure the sign of γ.

Timings are indicative single-machine wall-clock values and vary substantially
with hardware.

The repository ships only the code and the input data. Every script writes its
CSV tables and figures to a subfolder of `outputs/`, which is created on the
first run and is not versioned. The analysis scripts emit a superset of granular
PNGs (more panels than the paper shows), named `fig_<description>.png`.
Scripts 14 and 19 read the cached results of earlier scripts, so the scripts
should be run in the order listed above.

The SHAP script computes feature attributions for all seven models on the three
datasets (TreeExplainer for the gradient-boosted models, KernelSHAP for the kernel
and neural models, LinearExplainer for the empirical baseline). Set `SHAP_FAST=1`
for a quick pass with fixed hyper-parameters and lighter KernelSHAP
sampling; the exact TreeExplainer/LinearExplainer figures are unaffected by this flag.

All runs are deterministic (`RANDOM_STATE = 42`); the metric CSVs are
deterministic given the pinned environment (byte-identical across re-runs on the
same machine, and expected to agree to the published 4 decimals across machines).
Group-aware cross-validation (LOSO/LOBO and the synthetic multi-site Scenario C)
re-tunes the ANN/SVR/XGBoost hyperparameters **inside each held-out fold**
(nested CV) over factorial grids, which is what makes the runs take tens of
minutes rather than seconds.

Key reproducible outputs include `summary_table.csv` (the 7×4 R² tables),
`nearfar_table.csv`, `coupling_ftest.csv`, `simpson_gamma.csv`,
`frequency_stats.csv`, `scenario_{AB,B_extrap,C}.csv`, and `shap_importance.csv`
(per-feature mean|SHAP| and coordinate share for every model and dataset; a small
`shap_dii_distance_robustness.csv` records the Dataset II coordinate-vs-distance check).
Wall-clock timings are written separately to `training_times.csv`
(machine-dependent; excluded from checksum comparisons). The KernelSHAP estimates
for the kernel/neural models are Monte-Carlo (seeded, hence reproducible on a given
machine); the TreeExplainer and LinearExplainer values are exact.

## Data availability

- **Dataset I** is publicly available in Hammed et al. (2018), *Data in Brief*, and
  a copy is bundled here as `data/Dataset_01.xlsx`.
- **Dataset II** is bundled here as `data/Dataset_02.xlsx` in **de-identified** form:
  the mine identity and absolute location are withheld for confidentiality, but all
  relative distances and coordinates are preserved, so every result in the paper is
  reproducible directly from this repository.

## Requirements

Python 3.12+ (tested on 3.14) with the packages pinned in `requirements.txt`
(numpy, pandas, scipy, scikit-learn, xgboost, shap, matplotlib, openpyxl).

## Citation

Companion code to a manuscript submitted to the *International Journal of
Rock Mechanics and Mining Sciences* (IJRMMS). The full citation and DOI will be
added upon publication.

## Authors

- **Louis D. G. Tabosa** (corresponding author) — UFPA / Unifesspa
- **José J. S. de Figueiredo** — UFPA (Geophysics Graduate Program, CPGf)
- **Vidal F. N. Torres** — Vale Institute of Technology (ITV)
- **Saulo S. Martins** — UFPA (Geophysics Graduate Program, CPGf)

## License

To be determined upon publication.
