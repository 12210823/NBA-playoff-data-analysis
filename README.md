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

| Path | Purpose |
| --- | --- |
| `playoffStats.csv` | Main dataset: 10,648 player-season playoff rows, 51 columns, spanning 1950–2022. |
| `bpm_usg_data.csv` | Two-column USG%/BPM subset (6,941 rows) used by early baseline scripts. |
| `rf.py` | Main end-to-end Random Forest experiment: preprocessing, train/test evaluation, 5-fold CV, OOB score, plots, and serialized model output. |
| `rf_graph.py`, `rf_refined.py` | Random Forest feature-increment experiments; the latter uses fixed parameters and reports uncertainty/OOB scores. |
| `pipeline_xgboost.py`, `pipeline_adaboost.py` | Multi-feature XGBoost and AdaBoost hyperparameter experiments. |
| `3metrics.py` | Compares Random Forest, AdaBoost, and XGBoost as features are added sequentially. |
| `baseline_*.py`, `pipeline_random_forset.py`, `soft_vote.py` | Baseline and alternative-model experiments. (`pipeline_random_forset.py` retains the repository's original filename.) |
| `bpm_usg.py`, `bpm_usg_ts.py`, `nD_random_forest.py` | Exploratory regression and visualization scripts. |
| `Presentation/` | Scripts and exported figures for player-focused and presentation visualizations. |
| `*.png`, `*.pdf`, `model_features_increment.xlsx` | Committed output figures and result tables from prior runs. |
| `Baseline Pipeline.ipynb`, `Pipeline.ipynb` | Notebook versions of early experiments. |
| `requirements.txt` | Python dependencies for the core analysis workflows and notebooks. |
| `CITATION.cff` | GitHub-compatible citation metadata for the associated ICCDE 2026 paper. |

## Data and features

`playoffStats.csv` contains player, team, season, playing-time, per-game, percentage, and advanced-statistics fields. The target is `bpm`.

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

Python 3.10+ is recommended. The code uses the current scikit-learn `OneHotEncoder(sparse_output=False)` API, so `scikit-learn>=1.2` is required. The dependency list covers the NBA analysis scripts and notebooks; unrelated practice files under `Online/` may require additional packages.

## Quick start

Run commands from the repository root so scripts can find their CSV files by relative path.

```bash
# Main multi-feature Random Forest workflow
python rf.py

# Compare the three tree-based models across incremental feature sets
python 3metrics.py

# Recreate the committed comparison charts from stored results
python print.py
```

`rf.py` writes the following files in the repository root:

- `random_forest_model.pkl`
- `random_forest_feature_importance.png`
- `actual_vs_predicted.png`
- `residual_plot.png`

The scripts call `matplotlib.pyplot.show()`. In a non-interactive environment, configure a non-GUI backend (for example, set `MPLBACKEND=Agg`) before running them.

## Modeling workflows

### Baselines

The `baseline_random_forest.py`, `baseline_adaBoost.py`, `baseline_ridge_regression.py`, and `baseline_xgboost.py` scripts establish compact BPM prediction experiments, generally using only `usg_pct`. They use holdout or 5-fold evaluation and report variations of R², MSE/RMSE, and mean bias error.

### Full-feature pipelines

`rf.py`, `pipeline_adaboost.py`, and `pipeline_xgboost.py` use the filtered 13-feature dataset. The Random Forest workflow uses an 80/20 split (`random_state=42`), 5-fold R² cross-validation, and out-of-bag scoring. The AdaBoost and XGBoost workflows search small parameter grids and visualize tuning or feature importance.

### Incremental feature study

The comparison scripts add predictors one at a time and assess 5-fold cross-validated R². The saved comparison series reports the following all-feature results:

| Model | R² with all 13 features |
| --- | ---: |
| XGBoost | 0.9000 |
| Random Forest | 0.7622–0.7874* |
| AdaBoost | 0.7512 |

\*`diagram.py` and `print.py` contain slightly different stored Random Forest values, reflecting separate experiment runs/configurations. Treat these charts as recorded exploratory outputs, not a single benchmark leaderboard.

![Incremental model comparison](model_comparison_line_chart.png)

## Reproducibility notes

- Most model scripts set `random_state=42`; results can still vary with package version, CPU parallelism, and differences between scripts.
- `requirements.txt` provides a shared environment for the core analysis workflows. This remains a script-based research repository without centralized configuration, a test suite, or a command-line interface.
- Output PNG/PDF files are committed artifacts. Re-running a script may overwrite files with the same name.
- `.gitignore` excludes Python bytecode, Jupyter checkpoints, editor temporary files, local environments, and the generated serialized model.
- The code has evolved as independent experiments; inspect a script's feature list, filtering conditions, and validation method before comparing its metrics with another script.

## Git history

The Git history currently consists of one commit:

```text
212c101  Initial commit: NBA playoff analysis project
```

That initial commit (29 October 2025) added the datasets, exploratory notebooks, Python experiments, presentation assets, and exported figures together. This reflects when the repository was created for public documentation, rather than the full timeline of the offline research and collaboration. There are no later commits available to establish a finer-grained development chronology.

## License

No license file is included. Do not assume permission for reuse beyond the rights granted by the repository owner.
