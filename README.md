# NBA Playoff Data Analysis

This project estimates NBA playoff **Box Plus/Minus (BPM)** from box-score and advanced player statistics. The scripts and notebooks explore shooting efficiency, playmaking, rebounding, and defense, then compare regression models and explain individual BPM predictions.

## Publication

This repository accompanies the following peer-reviewed conference paper:

> Xiaoyang Su, Yanming Li, Yiheng Chen, and Xiangyu Huang. *From Player Tracking Data to Impact Quantification: An XGBoost Framework for Playoff BPM Estimation.* In **ICCDE 2026: 2026 12th International Conference on Computing and Data Engineering**, 2026. [https://doi.org/10.1145/3801839.3801860](https://doi.org/10.1145/3801839.3801860)

[`CITATION.cff`](CITATION.cff) provides citation metadata for the paper.

## What this project does

- Examines relationships between usage rate (USG%), true shooting percentage (TS%), BPM, defensive BPM, season, and playing time.
- Fits baseline single-feature regressors using USG% to predict BPM.
- Builds multi-feature regression pipelines with categorical position encoding.
- Compares Random Forest, AdaBoost, and XGBoost models with 5-fold cross-validation.
- Tracks how cross-validated R² changes as each predictor is added.
- Compares [15 models](#extension-workflows) on the same held-out players, including linear regression, polynomial regression, and gradient boosting.
- Ranks features with permutation importance and uses SHAP values to explain predictions across players and for individual playoff seasons.
- Generates prediction and residual plots, player profiles, and Tableau data exports.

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
├── extensions/
│   ├── Boosting.ipynb                 # Player-grouped boosting, feature importance, and SHAP
│   ├── Linear_Models.ipynb            # Linear, polynomial, and interaction regressions
│   └── benchmark.ipynb                # Test metrics and comparison plots for all 15 models
│
├── outputs/
│   ├── extensions/                    # Model metrics and benchmark plots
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

The full-feature pipelines and both extension modeling notebooks use the same 13 predictors.

```text
pos, usg_pct, fg_pct, fg3_pct, ft_pct, ast_pct, tov_pct,
orb_pct, drb_pct, blk_pct, stl_pct, pf_per_g, ts_pct
```

The full-feature scripts select playoff records from 1980 onward with more than 3 minutes per game, more than 2 games played, and complete values for BPM and all 13 predictors. They one-hot encode `pos` and use the numeric features as recorded.

## Installation

Use Python 3.10 or later. Create a virtual environment and install the dependencies for the scripts and notebooks from the repository root.

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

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

# Open the extension notebooks in Jupyter
jupyter notebook extensions/
```

`src/models/random_forest.py` writes the trained pipeline and three diagnostic plots.

- `outputs/models/random_forest_model.pkl`
- `outputs/figures/random_forest_feature_importance.png`
- `outputs/figures/actual_vs_predicted.png`
- `outputs/figures/residual_plot.png`

`src/visualization/export_tableau_data.py` writes two CSV files for Tableau.

- `data/processed/tableau_model_predictions.csv` — per-player predicted vs actual BPM, residuals, and error categories
- `data/processed/tableau_feature_importance.csv` — feature importance scores with human-readable names and categories

Set `MPLBACKEND=Agg` to render figures without opening plot windows.

## Modeling workflows

### Baselines

The scripts in `src/baselines/` use USG% to predict BPM with Ridge regression, Random Forest, AdaBoost, XGBoost, and a voting ensemble. They use holdout or 5-fold evaluation and report metrics such as R², RMSE, and mean bias error.

### Full-feature pipelines

`src/models/random_forest.py`, `src/models/adaboost_pipeline.py`, and `src/models/xgboost_pipeline.py` use the filtered 13-feature dataset. The Random Forest workflow uses an 80/20 split (`random_state=42`), 5-fold R² cross-validation, and out-of-bag scoring. The AdaBoost and XGBoost workflows search small parameter grids and visualize tuning or feature importance.

### Incremental feature study

[`three_model_comparison.py`](src/exploration/three_model_comparison.py) starts with USG%, adds position, and then adds predictors one at a time. It uses per-game counts for field goals, three-pointers, free throws, rebounds, and blocks. Each step reports mean R² across five folds.

The saved chart and table report the following R² scores with all 13 predictors.

| Model | [Comparison chart](src/visualization/model_comparison_chart.py) | [Performance table](src/visualization/model_performance_table.py) |
| --- | ---: | ---: |
| XGBoost | 0.9000 | 0.9000 |
| Random Forest | 0.7874 | 0.7622 |
| AdaBoost | 0.7512 | 0.7512 |

![Incremental model comparison](outputs/figures/model_comparison_line_chart.png)

## Extension Workflows

[`Boosting.ipynb`](extensions/Boosting.ipynb) and [`Linear_Models.ipynb`](extensions/Linear_Models.ipynb) read `../data/raw/playoffStats.csv` from the `extensions/` directory. Both select records from 1980 onward with more than 3 minutes per game, more than 2 games played, and complete values for the player name, BPM, and all 13 predictors. This yields **4,716 playoff records from 1,307 players**.

Both notebooks use `GroupShuffleSplit` with seed 42 to assign approximately 60% of players to training, 20% to validation, and 20% to testing. All seasons for each player stay together. The pipelines standardize the 12 numeric predictors and one-hot encode position. Hyperparameter tuning uses five-fold `GroupKFold` on the training players to minimize RMSE.

Run both modeling notebooks to export their test metrics, then run [`benchmark.ipynb`](extensions/benchmark.ipynb) to compare the results. The repository includes the CSV files and plots in `outputs/extensions/`.

### Player-grouped boosting

The boosting notebook uses randomized search to tune LightGBM, XGBoost, and CatBoost. It plots training and validation RMSE by boosting round and uses validation RMSE for early stopping. CatBoost has the highest test R² and the lowest RMSE and MAE among the [three boosting models](outputs/extensions/boosting_metrics.csv).

| Model | Best validation round | Test R² | RMSE (BPM) | MAE (BPM) |
| --- | ---: | ---: | ---: | ---: |
| LightGBM | 333 | 0.8649 | 1.6459 | 1.2647 |
| XGBoost | 586 | 0.8735 | 1.5932 | 1.2383 |
| CatBoost | 375 | 0.8754 | 1.5808 | 1.2256 |

#### Feature importance and SHAP

The notebook compares gain per split for LightGBM and XGBoost and reports CatBoost's `PredictionValuesChange` and `LossFunctionChange` scores.

Permutation importance measures the average increase in test RMSE across 20 shuffles of each feature. **True shooting percentage (TS%)** ranks first for all three models, followed by assist percentage (AST%). Shuffling TS% increases test RMSE by 2.33 BPM for LightGBM, 2.31 for XGBoost, and 2.32 for CatBoost.

The notebook compares mean absolute SHAP values across the three models to rank features by their contribution to predicted BPM. LightGBM plots show how TS% relates to predicted BPM and how feature contributions differ between point guards and other players.

In the 2017 playoffs, Kevin Durant recorded a BPM of 9.9 and Chris Paul recorded 10.4. LightGBM predicts 9.32 for Durant and 11.05 for Paul, widening the gap from 0.50 to 1.73 BPM. The SHAP waterfall plots show that Durant's largest contribution comes from TS% (+4.68 BPM), while Paul's comes from AST% (+5.94 BPM).

### Linear and polynomial regression

The linear models notebook compares ordinary least squares (OLS) with Ridge, Lasso, and Elastic Net. Test R² ranges from 0.8314 for OLS to 0.8318 for Elastic Net with the original predictors. The notebook also explores best subset selection with `l0bnb` and compares principal component regression (PCR) with partial least squares (PLS). Grouped cross-validation selects 16 components for PCR and 9 for PLS.

Adding pairwise interactions raises OLS test R² to 0.8894. Including squared terms as well raises it to 0.8907. The notebook then fits Ridge, Lasso, and Elastic Net on the same degree-two polynomial features and examines the 73 nonzero coefficients in the Lasso fit. The [linear model metrics](outputs/extensions/linear_models_metrics.csv) cover all 12 fits.

### Model benchmark

The benchmark notebook combines the two metric files and ranks all 15 models by test R². The five models with interaction or polynomial terms occupy the top five positions. **Polynomial Lasso** achieves the highest test R² (0.8938) and the lowest RMSE (1.4594 BPM) and MAE (1.1324 BPM).

The [ranked metrics](outputs/extensions/benchmark_metrics.csv) include R², RMSE, and MAE for every model. The saved charts show the R² ranking ![R² ranking](outputs/extensions/benchmark_r2.png) and the R² versus MAE distribution ![R² versus MAE plot](outputs/extensions/benchmark_r2_mae.png), which also include a close-up of the four degree-two polynomial models.

## Reproducibility

Most model scripts use `random_state=42`. The boosting notebook uses seed 42 for the player splits, grouped folds, permutation importance, and SHAP analysis. The repository includes the generated PNG and PDF figures in `outputs/figures/` and the Tableau CSV files in `data/processed/`. Running the corresponding scripts regenerates these files.
