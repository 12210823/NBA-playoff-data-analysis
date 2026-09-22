# -*- coding: utf-8 -*-
"""
Export feature importances and model predictions for Tableau Dashboard (Pure English version).
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.compose import make_column_transformer
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBRegressor

# 1. Load data
features = [
    'pos', 'usg_pct', 'fg_pct', 'fg3_pct', 'ft_pct',
    'ast_pct', 'tov_pct', 'orb_pct', 'drb_pct',
    'blk_pct', 'stl_pct', 'pf_per_g', 'ts_pct'
]

raw_df = pd.read_csv('data/raw/playoffStats.csv')

# Filter exactly as in paper / repo
filtered_df = raw_df[
    (raw_df['season'] >= 1980) &
    (raw_df['mp_per_g'] > 3) &
    (raw_df['g'] > 2)
].copy()

# Drop rows missing bpm or features
valid_rows = filtered_df[['bpm'] + features].dropna()
df = filtered_df.loc[valid_rows.index].copy()

X = df[features]
y = df['bpm'].astype(float)

# Preprocessing
ohe = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
ct = make_column_transformer(
    (ohe, ['pos']),
    remainder='passthrough'
)

# Best XGBoost model
xgb_model = XGBRegressor(
    n_estimators=1100,
    max_depth=4,
    learning_rate=0.02,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    verbosity=0
)

pipeline = make_pipeline(ct, xgb_model)

# Train/Test Split (80/20)
X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
    X, y, df.index, test_size=0.2, random_state=42
)

pipeline.fit(X_train, y_train)

# Predictions on all records for Tableau interactive analysis
df['predicted_bpm'] = pipeline.predict(X).round(2)
df['actual_bpm'] = df['bpm'].round(2)
df['residual'] = (df['actual_bpm'] - df['predicted_bpm']).round(2)
df['abs_residual'] = df['residual'].abs().round(2)
df['is_test_set'] = df.index.isin(idx_test)

def categorize_residual(row):
    r = row['residual']
    if abs(r) <= 1.5:
        return 'Accurate (|Residual| <= 1.5)'
    elif r > 1.5:
        return 'Outperformed Model (Residual > 1.5)'
    else:
        return 'Underperformed Model (Residual < -1.5)'

df['error_category'] = df.apply(categorize_residual, axis=1)

# Export predictions
pred_cols = [
    'player', 'season', 'pos', 'team_id', 'g', 'mp', 'mp_per_g',
    'actual_bpm', 'predicted_bpm', 'residual', 'abs_residual',
    'error_category', 'is_test_set', 'usg_pct', 'ts_pct', 'ast_pct'
]
df[pred_cols].to_csv('data/processed/tableau_model_predictions.csv', index=False, encoding='utf-8')
print("Successfully generated data/processed/tableau_model_predictions.csv with", len(df), "rows.")

# Feature importances
feature_names = pipeline.named_steps['columntransformer'].get_feature_names_out(features)
importances = pipeline.named_steps['xgbregressor'].feature_importances_

feature_map = {
    'remainder__ts_pct': ('True Shooting % (TS%)', 'Shooting Efficiency'),
    'remainder__fg_pct': ('Field Goal % (FG%)', 'Shooting Efficiency'),
    'remainder__ast_pct': ('Assist % (AST%)', 'Playmaking'),
    'remainder__usg_pct': ('Usage % (USG%)', 'Offensive Load'),
    'remainder__stl_pct': ('Steal % (STL%)', 'Defense'),
    'remainder__tov_pct': ('Turnover % (TOV%)', 'Ball Security'),
    'remainder__drb_pct': ('Defensive Rebound % (DRB%)', 'Rebounding'),
    'remainder__blk_pct': ('Block % (BLK%)', 'Defense'),
    'remainder__orb_pct': ('Offensive Rebound % (ORB%)', 'Rebounding'),
    'remainder__fg3_pct': ('3-Point % (FG3%)', 'Shooting Efficiency'),
    'remainder__pf_per_g': ('Personal Fouls (PF/G)', 'Discipline'),
    'remainder__ft_pct': ('Free Throw % (FT%)', 'Shooting Efficiency'),
    'onehotencoder__pos_PG': ('Point Guard (pos_PG)', 'Position'),
    'onehotencoder__pos_SG': ('Shooting Guard (pos_SG)', 'Position'),
    'onehotencoder__pos_SF': ('Small Forward (pos_SF)', 'Position'),
    'onehotencoder__pos_PF': ('Power Forward (pos_PF)', 'Position'),
    'onehotencoder__pos_C': ('Center (pos_C)', 'Position')
}

fi_data = []
for fname, imp in zip(feature_names, importances):
    name, cat = feature_map.get(fname, (fname, 'Other'))
    fi_data.append({
        'Feature_Code': fname,
        'Feature_Name': name,
        'Category': cat,
        'Importance': round(float(imp), 4),
        'Importance_Pct': round(float(imp) * 100, 2)
    })

fi_df = pd.DataFrame(fi_data).sort_values(by='Importance', ascending=False)
fi_df.to_csv('data/processed/tableau_feature_importance.csv', index=False, encoding='utf-8')
print("Successfully generated data/processed/tableau_feature_importance.csv.")
print(fi_df.head(10).to_string(index=False))
