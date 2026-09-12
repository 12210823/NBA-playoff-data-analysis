# -*- coding: utf-8 -*-
"""
Complete Random Forest Regression Implementation - Feature Increment Tuning Analysis
"""

# Step 1: Import necessary libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.compose import make_column_transformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
import time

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

# Fixed hyperparameters
fixed_params = {
    'n_estimators': 1500,
    'max_depth': None,           # No maximum depth (nodes expanded until pure)
    'max_features': 1.0,         # Use all features for split
    'min_samples_split': 2,      # Minimum samples required to split a node
    'min_samples_leaf': 1,       # Minimum samples required at a leaf node
    'random_state': 42,          # For reproducibility
    'n_jobs': -1,               # Use all available cores
    'bootstrap': True,           # Bootstrap samples when building trees
    'oob_score': True           # Calculate out-of-bag score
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
    
    ct = make_column_transformer(
        (OneHotEncoder(sparse_output=False, handle_unknown='ignore'), categorical_features),
        remainder='passthrough'
    )
    
    # Create Random Forest model with fixed parameters
    rf_model = RandomForestRegressor(**fixed_params)
    
    # Create pipeline
    pipeline = make_pipeline(ct, rf_model)
    
    # Use 5-fold cross-validation
    start_time = time.time()
    
    try:
        # Perform 5-fold cross-validation
        cv_scores = cross_val_score(pipeline, X, y, cv=5, scoring='r2', n_jobs=1)
        mean_score = cv_scores.mean()
        std_score = cv_scores.std()
        
        # Also train the model to get OOB score
        pipeline.fit(X, y)
        rf_model_trained = pipeline.named_steps['randomforestregressor']
        oob_score = rf_model_trained.oob_score_ if hasattr(rf_model_trained, 'oob_score_') else None
        
    except Exception as e:
        print(f"Cross-validation error: {e}")
        mean_score = -np.inf
        std_score = 0
        oob_score = None
        print("Using fallback approach...")
        
        # Fallback: simple train-test split
        try:
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
            pipeline.fit(X_train, y_train)
            y_pred = pipeline.predict(X_test)
            mean_score = r2_score(y_test, y_pred)
            std_score = 0
        except Exception as e2:
            print(f"Fallback also failed: {e2}")
            mean_score = -np.inf
            std_score = 0
    
    end_time = time.time()
    print(f"Cross-validation completed in {end_time - start_time:.2f} seconds")
    
    # Store results for current feature count
    feature_increment_results.append({
        'num_features': num_features,
        'features': current_features.copy(),
        'mean_r2': mean_score,
        'std_r2': std_score,
        'cv_scores': cv_scores if 'cv_scores' in locals() else None,
        'oob_score': oob_score
    })
    
    print(f"Mean R²: {mean_score:.4f} (+/- {std_score:.4f})")
    if oob_score is not None:
        print(f"OOB Score: {oob_score:.4f}")

# Step 3: Visualize results
plt.figure(figsize=(14, 7))

# Plot R² vs feature count
r2_scores = [result['mean_r2'] for result in feature_increment_results]
r2_std = [result['std_r2'] for result in feature_increment_results]
feature_counts = [result['num_features'] for result in feature_increment_results]

plt.plot(feature_counts, r2_scores, 'o-', linewidth=2, markersize=8, color='blue')
plt.fill_between(feature_counts, 
                np.array(r2_scores) - np.array(r2_std), 
                np.array(r2_scores) + np.array(r2_std), 
                alpha=0.2, color='blue')

plt.xlabel('Number of Features')
plt.ylabel('R² Score')
plt.title('Random Forest Regression Performance vs Feature Count (5-Fold CV)')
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
plt.savefig('outputs/figures/random_forest_feature_increment_analysis_fixed_params.png', dpi=300, bbox_inches='tight')
plt.show()

# Step 4: Output detailed results
print("\n=== Random Forest Feature Increment Analysis Results ===")
print(f"Fixed Parameters: {fixed_params}")
for result in feature_increment_results:
    print(f"\nNumber of features: {result['num_features']}")
    print(f"Features: {result['features']}")
    print(f"Mean R²: {result['mean_r2']:.4f} (+/- {result['std_r2']:.4f})")
    if result['oob_score'] is not None:
        print(f"OOB Score: {result['oob_score']:.4f}")

# Step 5: Find best feature combination
best_result = max(feature_increment_results, key=lambda x: x['mean_r2'])
print(f"\n=== Best Feature Combination ===")
print(f"Number of features: {best_result['num_features']}")
print(f"Features: {best_result['features']}")
print(f"Mean R²: {best_result['mean_r2']:.4f} (+/- {best_result['std_r2']:.4f})")
if best_result['oob_score'] is not None:
    print(f"OOB Score: {best_result['oob_score']:.4f}")

# Step 6: Train final model (using all features)
print(f"\n=== Training Final Random Forest Model (using all {len(all_features)} features) ===")
X = playoffStats[all_features]
y = playoffStats['bpm'].astype(np.float32)

# Feature engineering
categorical_features = ['pos'] if 'pos' in all_features else []

ct = make_column_transformer(
    (OneHotEncoder(sparse_output=False, handle_unknown='ignore'), categorical_features),
    remainder='passthrough'
)

# Use fixed parameters
final_model = RandomForestRegressor(**fixed_params)

final_pipeline = make_pipeline(ct, final_model)

# Train-validation split
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
start_time = time.time()
final_pipeline.fit(X_train, y_train)
end_time = time.time()
print(f"Model training completed in {end_time - start_time:.2f} seconds")

# Evaluate
val_pred = final_pipeline.predict(X_val)
final_r2 = r2_score(y_val, val_pred)

# Get OOB score from the trained model
rf_model_trained = final_pipeline.named_steps['randomforestregressor']
final_oob_score = rf_model_trained.oob_score_ if hasattr(rf_model_trained, 'oob_score_') else None

print(f"Validation R2 score: {final_r2:.4f}")
if final_oob_score is not None:
    print(f"OOB Score: {final_oob_score:.4f}")

# Step 7: Feature importance analysis
feature_names = final_pipeline.named_steps['columntransformer'].get_feature_names_out()
importances = final_pipeline.named_steps['randomforestregressor'].feature_importances_

# Create feature importance visualization
plt.figure(figsize=(14, 8))
importance_series = pd.Series(importances, index=feature_names)
importance_series = importance_series.sort_values(ascending=True)

# Plot
bars = plt.barh(range(len(importance_series)), importance_series.values)
plt.yticks(range(len(importance_series)), importance_series.index)
plt.xlabel('Feature Importance')
plt.title('Random Forest Feature Importances (Fixed Parameters)')

# Add value labels on bars
for i, bar in enumerate(bars):
    width = bar.get_width()
    plt.text(width, bar.get_y() + bar.get_height()/2, 
             f'{width:.3f}', 
             ha='left', va='center', fontsize=8)

plt.tight_layout()
plt.savefig('outputs/figures/random_forest_feature_importance_analysis_fixed_params.png', dpi=300, bbox_inches='tight')
plt.show()

# Step 8: Additional performance metrics
print("\n=== Additional Performance Metrics ===")
print(f"Fixed Parameters Used: {fixed_params}")

# Perform final 5-fold CV on best feature set
print(f"\nFinal 5-fold Cross-Validation on Best Feature Set:")
X_best = playoffStats[best_result['features']]
final_cv_scores = cross_val_score(final_pipeline, X_best, y, cv=5, scoring='r2')
print(f"CV Scores: {[f'{score:.4f}' for score in final_cv_scores]}")
print(f"Mean CV Score: {final_cv_scores.mean():.4f} (+/- {final_cv_scores.std():.4f})")

print("Random Forest program execution completed!")