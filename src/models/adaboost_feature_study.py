# -*- coding: utf-8 -*-
"""
Complete AdaBoost Regression Implementation - Feature Increment Tuning Analysis
"""

# Step 1: Import necessary libraries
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

# Step 1: Read data and filter valid data
all_features = [
    'pos', 'usg_pct', 'fg_pct', 'fg3_pct', 'ft_pct',
    'ast_pct', 'tov_pct', 'orb_pct', 'drb_pct',
    'blk_pct', 'stl_pct', 'pf_per_g', 'ts_pct'
]

# Read data (using more efficient memory format)
dtypes = {col: np.float32 for col in all_features if col != 'pos'}
dtypes['pos'] = 'category'
playoffStats = pd.read_csv('data/raw/playoffStats.csv', dtype=dtypes)

# Filter data
playoffStats = (
    playoffStats[
        (playoffStats['season'] >= 1980) &
        (playoffStats['mp_per_g'] > 3) &
        (playoffStats['g'] > 2)
    ][['bpm'] + all_features]
    .dropna()
)

# Step 2: Parameter grid
param_grid = {
    'n_estimators': [50, 100, 150],
    'learning_rate': [0.01, 0.1, 1.0],
    'max_depth': [3, 4]
}

# Store best results for each feature count
feature_increment_results = []

# Add features sequentially one by one
for num_features in range(1, len(all_features) + 1):
    current_features = all_features[:num_features]
    print(f"\n=== Using {num_features} features: {current_features} ===")
    
    # Feature and label separation
    X = playoffStats[current_features]
    y = playoffStats['bpm'].astype(np.float32)
    
    # Feature engineering - only encode categorical features
    categorical_features = ['pos'] if 'pos' in current_features else []
    numeric_features = [f for f in current_features if f != 'pos']
    
    transformers = []
    if categorical_features:
        transformers.append(
            (OneHotEncoder(sparse_output=False, handle_unknown='ignore'), categorical_features)
        )
    
    ct = make_column_transformer(
        (OneHotEncoder(sparse_output=False, handle_unknown='ignore'), ['pos']),
        remainder='passthrough'
    )
    
    # Parameter search
    best_score = -np.inf
    best_params = {}
    
    for n in param_grid['n_estimators']:
        for lr in param_grid['learning_rate']:
            for depth in param_grid['max_depth']:
                # Create base estimator
                base_est = DecisionTreeRegressor(
                    max_depth=depth,
                    random_state=42
                )
                
                # Compatibility for old and new AdaBoost initialization
                try:
                    model = AdaBoostRegressor(
                        estimator=base_est,
                        n_estimators=n,
                        learning_rate=lr,
                        random_state=42
                    )
                except TypeError:
                    model = AdaBoostRegressor(
                        base_estimator=base_est,
                        n_estimators=n,
                        learning_rate=lr,
                        random_state=42
                    )
                
                pipeline = make_pipeline(ct, model)
                
                # Evaluate using cross-validation
                try:
                    score = cross_val_score(pipeline, X, y, cv=5, scoring='r2').mean()
                except Exception as e:
                    print(f"Parameter combination n={n}, lr={lr}, depth={depth} error: {e}")
                    score = -np.inf
                
                if score > best_score:
                    best_score = score
                    best_params = {
                        'n_estimators': n,
                        'learning_rate': lr,
                        'max_depth': depth
                    }
                
                print(f"  n={n}, lr={lr}, depth={depth} | R2={score:.4f}")
    
    # Store best results for current feature count
    feature_increment_results.append({
        'num_features': num_features,
        'features': current_features.copy(),
        'best_r2': best_score,
        'best_params': best_params
    })
    
    print(f"Best parameters: {best_params}, R2={best_score:.4f}")

# Step 3: Visualize results
plt.figure(figsize=(12, 6))

# Plot R² vs feature count
r2_scores = [result['best_r2'] for result in feature_increment_results]
feature_counts = [result['num_features'] for result in feature_increment_results]

plt.plot(feature_counts, r2_scores, 'o-', linewidth=2, markersize=8)
plt.xlabel('Number of Features')
plt.ylabel('R² Score')
plt.title('AdaBoost Regression Performance vs Feature Count')
plt.grid(True, alpha=0.3)

# Label each point with the corresponding feature
for i, result in enumerate(feature_increment_results):
    plt.annotate(
        f"{result['features'][-1]}", 
        (feature_counts[i], r2_scores[i]),
        xytext=(5, 5), 
        textcoords='offset points',
        fontsize=8,
        alpha=0.7
    )

plt.tight_layout()
plt.savefig('outputs/figures/feature_increment_analysis.png', dpi=300, bbox_inches='tight')
plt.show()

# Step 4: Output detailed results
print("\n=== Feature Increment Analysis Results ===")
for result in feature_increment_results:
    print(f"\nNumber of features: {result['num_features']}")
    print(f"Features: {result['features']}")
    print(f"Best R²: {result['best_r2']:.4f}")
    print(f"Best parameters: {result['best_params']}")

# Step 5: Find best feature combination
best_result = max(feature_increment_results, key=lambda x: x['best_r2'])
print(f"\n=== Best Feature Combination ===")
print(f"Number of features: {best_result['num_features']}")
print(f"Features: {best_result['features']}")
print(f"Best R²: {best_result['best_r2']:.4f}")
print(f"Best parameters: {best_result['best_params']}")

# Step 6: Train final best model (using all features)
print(f"\n=== Training Final Model (using all {len(all_features)} features) ===")
X = playoffStats[all_features]
y = playoffStats['bpm'].astype(np.float32)

# Feature engineering
categorical_features = ['pos'] if 'pos' in all_features else []
numeric_features = [f for f in all_features if f != 'pos']

transformers = []
if categorical_features:
    transformers.append(
        (OneHotEncoder(sparse_output=False, handle_unknown='ignore'), categorical_features)
    )

ct = make_column_transformer(
    *transformers,
    remainder='passthrough'
)

# Use best parameters
best_base_est = DecisionTreeRegressor(
    max_depth=best_result['best_params']['max_depth'],
    random_state=42
)

try:
    final_model = AdaBoostRegressor(
        estimator=best_base_est,
        n_estimators=best_result['best_params']['n_estimators'],
        learning_rate=best_result['best_params']['learning_rate'],
        random_state=42
    )
except TypeError:
    final_model = AdaBoostRegressor(
        base_estimator=best_base_est,
        n_estimators=best_result['best_params']['n_estimators'],
        learning_rate=best_result['best_params']['learning_rate'],
        random_state=42
    )

final_pipeline = make_pipeline(ct, final_model)

# Train-validation split
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
final_pipeline.fit(X_train, y_train)

# Evaluate
val_pred = final_pipeline.predict(X_val)
final_r2 = r2_score(y_val, val_pred)
print(f"Validation R2 score: {final_r2:.4f}")

# Step 7: Feature importance analysis
feature_names = final_pipeline.named_steps['columntransformer'].get_feature_names_out()
importances = final_pipeline.named_steps['adaboostregressor'].feature_importances_

# Visualize
plt.figure(figsize=(12, 8))
importance_series = pd.Series(importances, index=feature_names)
importance_series.sort_values().plot.barh()
plt.xlabel('Importance')
plt.title('AdaBoost Feature Importances')
plt.tight_layout()
plt.savefig('outputs/figures/feature_importance_analysis.png', dpi=300, bbox_inches='tight')
plt.show()

print("Program execution completed!")