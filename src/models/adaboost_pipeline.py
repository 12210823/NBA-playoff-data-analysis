# -*- coding: utf-8 -*-
"""
Complete AdaBoost regression implementation (compatible with the latest scikit-learn)
"""

# Step 1: Import required libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.compose import make_column_transformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import AdaBoostRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import r2_score
from mpl_toolkits.mplot3d import Axes3D

# Step 1: Load and filter valid data
features = [
    'pos', 'usg_pct', 'fg_pct', 'fg3_pct', 'ft_pct',
    'ast_pct', 'tov_pct', 'orb_pct', 'drb_pct',
    'blk_pct', 'stl_pct', 'pf_per_g', 'ts_pct'
]

# Load data (using a more memory-efficient format)
dtypes = {col: np.float32 for col in features if col != 'pos'}
dtypes['pos'] = 'category'
playoffStats = pd.read_csv('data/raw/playoffStats.csv', dtype=dtypes)

# Filter data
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
y = playoffStats['bpm'].astype(np.float32)  # Ensure consistent data types

# Step 3: Feature engineering
ct = make_column_transformer(
    (OneHotEncoder(sparse_output=False, handle_unknown='ignore'), ['pos']),
    remainder='passthrough'
)

# Step 4: Parameter grid
param_grid = {
    'n_estimators': [50, 100, 150],
    'learning_rate': [0.01, 0.1, 1.0],
    'max_depth': [3, 4]
}

# Step 5: Parameter search
results = []
for n in param_grid['n_estimators']:
    for lr in param_grid['learning_rate']:
        for depth in param_grid['max_depth']:
            # Create the base learner
            base_est = DecisionTreeRegressor(
                max_depth=depth,
                random_state=42
            )
            
            # Initialize AdaBoost for compatibility with old and new versions
            try:
                model = AdaBoostRegressor(
                    estimator=base_est,  # Parameter name in newer versions
                    n_estimators=n,
                    learning_rate=lr,
                    random_state=42
                )
            except TypeError:
                model = AdaBoostRegressor(
                    base_estimator=base_est,  # Parameter name in older versions
                    n_estimators=n,
                    learning_rate=lr,
                    random_state=42
                )
            
            pipeline = make_pipeline(ct, model)
            score = cross_val_score(pipeline, X, y, cv=5, scoring='r2').mean()
            results.append((n, lr, depth, score))
            print(f"n_estimators={n}, lr={lr}, depth={depth} | R2={score:.4f}")

# Step 6: Analyze results
results_df = pd.DataFrame(results, columns=['n_estimators', 'learning_rate', 'max_depth', 'r2'])
best_params = results_df.loc[results_df['r2'].idxmax()]

# Visualization
fig = plt.figure(figsize=(12, 8))
ax = fig.add_subplot(111, projection='3d')
sc = ax.scatter(
    results_df['n_estimators'],
    results_df['learning_rate'],
    results_df['r2'],
    c=results_df['max_depth'],
    cmap='viridis',
    s=50
)
ax.set_xlabel('n_estimators')
ax.set_ylabel('learning_rate')
ax.set_zlabel('R² Score')
plt.colorbar(sc, label='Tree Depth')
plt.title('AdaBoost Hyperparameter Tuning')
plt.tight_layout()
plt.show()

# Step 7: Train the final model
best_base_est = DecisionTreeRegressor(
    max_depth=int(best_params['max_depth']),
    random_state=42
)

# Initialize for compatibility
try:
    final_model = AdaBoostRegressor(
        estimator=best_base_est,
        n_estimators=int(best_params['n_estimators']),
        learning_rate=best_params['learning_rate'],
        random_state=42
    )
except TypeError:
    final_model = AdaBoostRegressor(
        base_estimator=best_base_est,
        n_estimators=int(best_params['n_estimators']),
        learning_rate=best_params['learning_rate'],
        random_state=42
    )

# Create the complete pipeline
final_pipeline = make_pipeline(ct, final_model)

# Split into training and validation sets
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

# Train the model
final_pipeline.fit(X_train, y_train)

# Evaluate
val_pred = final_pipeline.predict(X_val)
print(f"\nValidation set R2 score: {r2_score(y_val, val_pred):.4f}")

# Step 8: Feature importance
feature_names = final_pipeline.named_steps['columntransformer'].get_feature_names_out()
importances = final_pipeline.named_steps['adaboostregressor'].feature_importances_

# Visualization
plt.figure(figsize=(10, 6))
pd.Series(importances, index=feature_names).sort_values().plot.barh()
plt.xlabel('Importance')
plt.title('AdaBoost Feature Importances')
plt.tight_layout()
plt.show()

# Output the best parameters
print("\nBest parameter combination:")
print(f"n_estimators: {best_params['n_estimators']}")
print(f"learning_rate: {best_params['learning_rate']}")
print(f"max_depth: {best_params['max_depth']}")
print(f"Cross-validation R2: {best_params['r2']:.4f}")