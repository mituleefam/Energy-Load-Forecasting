# Energy Load Forecasting

Day-ahead forecasting of hourly electricity load in the PJM East region (PJME), using tree-based models, Optuna tuning and SHAP explanations.

## Problem

Predict the load (MW) at hour `t` using only information available 24 hours earlier (`H = 24`). All lag and rolling features are therefore built from load values at `t - 24` or older.

| Split | Period | Hours |
|---|---|---:|
| Train | 2002-01-09 → 2016-12-31 | 131,304 |
| Validation | 2017 | 8,760 |
| Test (holdout) | 2018-01-01 → 2018-08-03 | 5,137 |

Hyperparameters are tuned with a 3-fold expanding-window CV (validation years 2015, 2016 and 2017). The test set is not used for tuning or early stopping.

## Data

[Hourly Energy Consumption](https://www.kaggle.com/datasets/robikscube/hourly-energy-consumption) (Kaggle), file `PJME_hourly.csv`: 145,366 hourly records from 2002 to 2018. The data is not included in this repository; see [data/README.md](data/README.md).

## Features

20 features in three groups:

- **Load history:** `lag_24`, `lag_48`, `lag_168`, 24h rolling mean/std, 168h rolling mean
- **Calendar:** day of week, month, quarter, year, day of year, weekend, US holidays, season, hour × season
- **Time of day and cyclical encoding:** hour, sin/cos of hour and month

## Results

**Baseline comparison on validation (2017)** – [notebook 02](notebooks/02_tree_models_benchmark.ipynb)

| Model | RMSE (MW) | MAE (MW) | MAPE (%) | R² |
|---|---:|---:|---:|---:|
| **XGBoost** | **2355.06** | 1771.71 | 5.71 | **0.8455** |
| Random Forest | 2371.70 | **1745.32** | **5.60** | 0.8433 |
| LightGBM | 2382.89 | 1793.13 | 5.78 | 0.8418 |
| Gradient Boosting | 2389.40 | 1798.49 | 5.80 | 0.8410 |
| Decision Tree | 2542.69 | 1866.75 | 5.98 | 0.8199 |
| Naive `lag_24` (same hour, previous day) | 2969.18 | 2164.97 | 6.98 | 0.7544 |
| Naive `lag_168` (same hour, previous week) | 4701.41 | 3446.49 | 10.92 | 0.3843 |

**Final result on test (2018)** – [notebook 03](notebooks/03_optuna_cv.ipynb)

| Model | RMSE (MW) | MAE (MW) | MAPE (%) | R² |
|---|---:|---:|---:|---:|
| Naive `lag_168` | 4947.85 | 3621.49 | 11.11 | 0.3791 |
| Naive `lag_24` | 3397.10 | 2530.47 | 7.90 | 0.7073 |
| XGBoost, baseline parameters | 2745.44 | 2053.62 | 6.34 | 0.8088 |
| **XGBoost, Optuna + early stopping** | **2737.37** | **2044.59** | **6.34** | **0.8099** |

The tuned model lowers RMSE by 19.4% compared with the best naive baseline (`lag_24`). Tuning itself only lowers RMSE by 0.29%, so better features are likely to matter more than further tuning.

**What drives the predictions** – [notebook 04](notebooks/04_shap_explainability.ipynb)

- Load history accounts for about 70% of total mean |SHAP|; `lag_24` alone contributes about 50%.
- Calendar features mainly correct `lag_24` around weekends.
- The model underestimates the highest 5% of load hours by about 3,028 MW on average and overestimates the lowest 5% by about 1,053 MW.

![SHAP beeswarm plot](reports/figures/shap_beeswarm.png)

## Project structure

```text
├── data/                              # CSV files (not committed)
├── models/                            # tuned XGBoost model and parameters
├── notebooks/
│   ├── 01_eda_and_fe.ipynb            # cleaning, EDA, feature engineering
│   ├── 02_tree_models_benchmark.ipynb # naive baselines vs 5 tree-based models
│   ├── 03_optuna_cv.ipynb             # time series CV, tuning, test evaluation
│   └── 04_shap_explainability.ipynb   # SHAP analysis
├── reports/                           # SHAP results and figures
├── pyproject.toml
└── uv.lock
```

## How to run

Requires Python 3.13 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/AIVIETNAM-AIO-mituleefam/Energy-Load-Forecasting.git
cd Energy-Load-Forecasting
uv sync
```

1. Download `PJME_hourly.csv` into `data/` (see [data/README.md](data/README.md)).
2. Open the notebooks in VS Code or Jupyter and select the `.venv` kernel.
3. Run notebook 01 first, since it creates the feature file used by the others. Then run 02, 03 and 04 in order.

Notebook 03 takes roughly 3–10 minutes depending on the machine. It can be skipped, because the tuned model is already in `models/`.

## Limitations and next steps

- There are no weather features (e.g. temperature). This is the next thing to try, especially for peak hours.
- The test set covers January to early August only, not a full year.
- Only XGBoost was tuned.
- Some features overlap (raw time features and their sin/cos versions); an ablation test has not been done.

## Acknowledgements

- This project is based on the Module 3 project (retail sales forecasting) of the AIO 2026 course. The no-leakage lag rule, the set of five tree-based models and their baseline parameters, the time-based cross-validation and the structure of the SHAP analysis were adapted from it to hourly electricity load.
- Data: [Hourly Energy Consumption](https://www.kaggle.com/datasets/robikscube/hourly-energy-consumption) on Kaggle.
