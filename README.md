# NBA Playoff Data Analysis

A script-driven machine-learning study of NBA playoff player statistics. The project explores how box-score and advanced statistics relate to **Box Plus/Minus (BPM)**, compares several regression approaches, and produces exploratory and model-diagnostic visualizations.

> **Project status:** published research and reproducibility repository. The code is organized as runnable scripts and notebooks rather than as a packaged application or production training pipeline.

## Publication

This repository accompanies the following peer-reviewed conference paper:

> Xiaoyang Su, Yanming Li, Yiheng Chen, and Xiangyu Huang. *From Player Tracking Data to Impact Quantification: An XGBoost Framework for Playoff BPM Estimation.* In **ICCDE 2026: 2026 12th International Conference on Computing and Data Engineering**, 2026. [https://doi.org/10.1145/3801839.3801860](https://doi.org/10.1145/3801839.3801860)

The repository was created after the research was completed, primarily to document the implementation and support reproducibility. Much of the original project development and collaboration occurred offline; therefore, the Git history is not a complete chronological record of the research process.

Please cite the paper when referring to the research. Repository citation metadata is provided in [`CITATION.cff`](CITATION.cff).

## What this project does

- Examines relationships between usage rate (USG%), true shooting percentage (TS%), BPM, defensive BPM, season, and playing time.
- Fits baseline single-feature regressors using USG% to predict BPM.
- Builds multi-feature regression pipelines with categorical position encoding.
- Compares Random Forest, AdaBoost, and XGBoost models with 5-fold cross-validation.
- Measures the value of incrementally adding features.
- Generates feature-importance, actual-vs-predicted, residual, and presentation-ready charts.

The primary modeling population is filtered to playoff records from 1980 onward with more than 3 minutes per game and more than 2 games played. Rows missing the selected target or features are then removed.

## Repository layout

```
├── data/
│   ├── raw/                           # Original datasets
│   │   └── playoffStats.csv           # 10,648 player-season rows, 51 columns, 1950–2022
│   └── processed/                     # Derived / intermediate data
│       ├── bpm_usg_data.csv           # USG%/BPM subset (6,941 rows)
│       ├── tableau_model_predictions.csv  # Per-player predicted vs actual BPM for Tableau
│       ├── tableau_feature_importance.csv # Feature importance scores for Tableau
│       └── ...
│
├── src/
│   ├── exploration/                   # EDA & exploratory regression
│   │   ├── bpm_usg.py                 # USG% vs BPM univariate linear regression
│   │   ├── bpm_usg_ts.py             # USG% + TS% bivariate OLS + 3D plane
│   │   ├── multivariate_rf.py        # 5-feature Random Forest exploration
│   │   └── three_model_comparison.py  # RF / AdaBoost / XGBoost incremental comparison
│   │
│   ├── baselines/                     # Single-feature baseline models
│   │   ├── baseline_adaboost.py       # AdaBoost baseline (USG% → BPM)
│   │   ├── baseline_random_forest.py  # Random Forest baseline
│   │   ├── baseline_ridge_regression.py # Ridge regression baseline
│   │   ├── baseline_xgboost.py        # XGBoost baseline
│   │   ├── baseline_rf_pipeline.py    # RF pipeline single-feature test
│   │   └── soft_vote.py              # VotingRegressor ensemble baseline
│   │
│   ├── models/                        # Full multi-feature pipelines & experiments
│   │   ├── random_forest.py           # End-to-end RF: preprocessing, CV, plots, model export
│   │   ├── xgboost_pipeline.py        # XGBoost grid search + 3D performance surface
│   │   ├── adaboost_pipeline.py       # AdaBoost grid search + 3D score scatter
│   │   ├── rf_feature_study.py        # RF incremental features + RandomizedSearchCV
│   │   ├── rf_feature_study_fixed.py  # RF incremental features + fixed params + OOB
│   │   └── adaboost_feature_study.py  # AdaBoost incremental feature experiment
│   │
│   └── visualization/                 # Result visualization & presentation
│       ├── model_comparison_chart.py  # Multi-model R² line chart (publication figure)
│       ├── model_performance_table.py # Benchmark table rendering
│       ├── export_tableau_data.py     # Export predictions & feature importances for Tableau
│       └── presentation/             # Player case study & presentation figures
│           ├── playoff_bpm_scatter.py # USG% vs BPM/DBPM multi-panel charts
│           ├── lebron_career.py       # LeBron James career trajectory plot
│           └── player_highlight.py    # League-wide scatter with player highlights
│
├── notebooks/
│   ├── baseline_pipeline.ipynb        # Notebook version of early baseline experiments
│   └── pipeline.ipynb                 # Notebook version of full pipeline experiments
│
├── outputs/
│   ├── figures/                       # Generated analysis plots
│   │   ├── actual_vs_predicted.png
│   │   ├── residual_plot.png
│   │   ├── model_comparison_line_chart.png
│   │   └── ...
│   ├── figures/presentation/          # Presentation-ready player & league figures
│   │   ├── playoff_bpm.png
│   │   ├── LeBron James_usg_ts_trend.png
│   │   └── ...
│   └── models/                        # Serialized trained models (gitignored)
│
├── docs/                              # Supporting images for documentation
├── requirements.txt                   # Python dependencies
├── CITATION.cff                       # Citation metadata (ICCDE 2026)
├── .gitignore
└── README.md
```

## Data and features

`data/raw/playoffStats.csv` contains player, team, season, playing-time, per-game, percentage, and advanced-statistics fields. The target is `bpm`.

The main multivariate scripts use these 13 predictors:

```text
pos, usg_pct, fg_pct, fg3_pct, ft_pct, ast_pct, tov_pct,
orb_pct, drb_pct, blk_pct, stl_pct, pf_per_g, ts_pct
```

`pos` is one-hot encoded with `OneHotEncoder(handle_unknown="ignore")`; all remaining selected columns are passed through as numeric features. Some comparison scripts intentionally use a different incremental feature order based on per-game fields (`fg_per_g`, `orb_per_g`, and so on), so results from those scripts should be compared within their own experiment setup.

## Installation

Create an environment and install the dependencies for the core analysis workflows:

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Python 3.10+ is recommended. The code uses the current scikit-learn `OneHotEncoder(sparse_output=False)` API, so `scikit-learn>=1.2` is required.

## Quick start

Run commands from the **repository root** so scripts can find their data files by relative path.

```bash
# Main multi-feature Random Forest workflow
python src/models/random_forest.py

# Compare the three tree-based models across incremental feature sets
python src/exploration/three_model_comparison.py

# Recreate the committed comparison charts from stored results
python src/visualization/model_comparison_chart.py

# Export XGBoost predictions and feature importances for Tableau
python src/visualization/export_tableau_data.py
```

`src/models/random_forest.py` writes the following files:

- `outputs/models/random_forest_model.pkl`
- `outputs/figures/random_forest_feature_importance.png`
- `outputs/figures/actual_vs_predicted.png`
- `outputs/figures/residual_plot.png`

`src/visualization/export_tableau_data.py` writes the following files:

- `data/processed/tableau_model_predictions.csv` — per-player predicted vs actual BPM, residuals, and error categories
- `data/processed/tableau_feature_importance.csv` — feature importance scores with human-readable names and categories

The scripts call `matplotlib.pyplot.show()`. In a non-interactive environment, configure a non-GUI backend (for example, set `MPLBACKEND=Agg`) before running them.

## Modeling workflows

### Baselines

The scripts in `src/baselines/` establish compact BPM prediction experiments, generally using only `usg_pct`. They use holdout or 5-fold evaluation and report variations of R², MSE/RMSE, and mean bias error.

### Full-feature pipelines

`src/models/random_forest.py`, `src/models/adaboost_pipeline.py`, and `src/models/xgboost_pipeline.py` use the filtered 13-feature dataset. The Random Forest workflow uses an 80/20 split (`random_state=42`), 5-fold R² cross-validation, and out-of-bag scoring. The AdaBoost and XGBoost workflows search small parameter grids and visualize tuning or feature importance.

### Incremental feature study

The comparison scripts add predictors one at a time and assess 5-fold cross-validated R². The saved comparison series reports the following all-feature results:

| Model | R² with all 13 features |
| --- | ---: |
| XGBoost | 0.9000 |
| Random Forest | 0.7622–0.7874* |
| AdaBoost | 0.7512 |

\*`src/visualization/model_performance_table.py` and `src/visualization/model_comparison_chart.py` contain slightly different stored Random Forest values, reflecting separate experiment runs/configurations. Treat these charts as recorded exploratory outputs, not a single benchmark leaderboard.

![Incremental model comparison](outputs/figures/model_comparison_line_chart.png)

## Reproducibility notes

- Most model scripts set `random_state=42`; results can still vary with package version, CPU parallelism, and differences between scripts.
- `requirements.txt` provides a shared environment for the core analysis workflows. This remains a script-based research repository without centralized configuration, a test suite, or a command-line interface.
- Output PNG/PDF files are committed artifacts under `outputs/`. Re-running a script may overwrite files with the same name.
- `.gitignore` excludes Python bytecode, Jupyter checkpoints, editor temporary files, local environments, and the generated serialized model.
- The code has evolved as independent experiments; inspect a script's feature list, filtering conditions, and validation method before comparing its metrics with another script.

## License

No license file is included. Do not assume permission for reuse beyond the rights granted by the repository owner.
