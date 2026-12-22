# Step 1: Import required libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.compose import make_column_transformer
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBRegressor
from mpl_toolkits.mplot3d import Axes3D
# Step 1: Load and filter valid data
features = [
    'pos', 'usg_pct', 'fg_pct', 'fg3_pct', 'ft_pct',
    'ast_pct', 'tov_pct', 'orb_pct', 'drb_pct',
    'blk_pct', 'stl_pct', 'pf_per_g', 'ts_pct'
]
# Load data
playoffStats = pd.read_csv('data/raw/playoffStats.csv')
# Filter playoff data: after 1980, > 3 minutes per game, > 2 games played
playoffStats = (
    playoffStats[
        (playoffStats['season'] >= 1980) &
        (playoffStats['mp_per_g'] > 3) &
        (playoffStats['g'] > 2)
    ][['bpm'] + features]
    .dropna()
)

# Step 2: Separate features and labels
X = playoffStats[features]
y = playoffStats['bpm']

# Step 3: Create the encoder and ColumnTransformer to one-hot encode pos
ohe = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
ct = make_column_transformer(
    (ohe, ['pos']),         # Encode only 'pos'
    remainder='passthrough'  # Keep the remaining columns as they are
)

# Step 5: Build the parameter grid
n_estimators_list = [1000,1100,1200]
subsample_list = [0.4, 0.6, 0.8, 1.0]

# Step 6: Iterate over and evaluate parameter combinations
results = []
for n in n_estimators_list:
    for s in subsample_list:
        model = XGBRegressor(
            n_estimators=n,
            max_depth=4,
            learning_rate=0.02,
            subsample=s,
            colsample_bytree=0.8,
            random_state=42,
            verbosity=0
        )
        pipeline = make_pipeline(ct, model)
        score = cross_val_score(pipeline, X, y, cv=5, scoring='r2').mean()
        results.append((n, s, score))

# Step 7: Organize results into a DataFrame
results_df = pd.DataFrame(results, columns=['n_estimators', 'subsample', 'r2'])

# Step 8: 3D visualization
fig = plt.figure(figsize=(10, 7))
ax = fig.add_subplot(111, projection='3d')
ax.plot_trisurf(results_df['n_estimators'], results_df['subsample'], results_df['r2'], cmap='viridis', edgecolor='none')
ax.set_xlabel('n_estimators')
ax.set_ylabel('subsample')
ax.set_zlabel('R² Score')
ax.set_title('XGBoost R² Score\nvs. n_estimators & subsample')
plt.tight_layout()
plt.show()

# Step 9: Output R² for the optimal parameter combination
best_row = results_df.loc[results_df['r2'].idxmax()]
print("Optimal parameter combination:")
print(f"n_estimators = {int(best_row['n_estimators'])}, subsample = {best_row['subsample']}")
print(f"Corresponding mean cross-validation R²: {best_row['r2']:.5f}")


# Step 10: Train the best model to obtain feature importance
best_model = XGBRegressor(
    n_estimators=int(best_row['n_estimators']),
    max_depth=4,
    learning_rate=0.02,
    subsample=best_row['subsample'],
    colsample_bytree=0.8,
    random_state=42,
    verbosity=0
)
best_pipeline = make_pipeline(ct, best_model)
best_pipeline.fit(X, y)

# Get feature names (ColumnTransformer expands one-hot encoding)
feature_names = best_pipeline.named_steps['columntransformer'].get_feature_names_out(features)

# Get feature importance
importances = best_pipeline.named_steps['xgbregressor'].feature_importances_

# Organize into a DataFrame
feature_importance_df = pd.DataFrame({
    'Feature': feature_names,
    'Importance': importances
}).sort_values(by='Importance', ascending=False)

print("\nFeature Importances:")
print(feature_importance_df)

# Visualize feature importance
plt.figure(figsize=(10, 6))
plt.barh(feature_importance_df['Feature'], feature_importance_df['Importance'])
plt.xlabel("Importance")
plt.title("Feature Importances")
plt.gca().invert_yaxis()
plt.tight_layout()
plt.show()
