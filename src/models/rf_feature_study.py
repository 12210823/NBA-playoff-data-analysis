# -*- coding: utf-8 -*-
"""
Complete Random Forest Regression Implementation - Feature Increment Tuning Analysis
"""

# Step 1: Import necessary libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import cross_val_score, train_test_split, RandomizedSearchCV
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

# Step 2: Reduced Random Forest parameter grid for efficiency
param_distributions = {
    'n_estimators': [100, 200, 300],  # Reduced from [200, 500, 1000]
    'max_depth': [4, 6, 8, None],
    'max_features': ['auto', 'sqrt'],
    'min_samples_split': [2, 5],
    'min_samples_leaf': [1, 2]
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
    
    # Create Random Forest model
    rf_model = RandomForestRegressor(random_state=42, n_jobs=-1)
    
    # Create pipeline
    pipeline = make_pipeline(ct, rf_model)
    
    # Use RandomizedSearchCV instead of GridSearchCV for better efficiency
    start_time = time.time()
    
    # Use fewer iterations for computational efficiency
    n_iter = 20  # Number of parameter settings that are sampled
    
    random_search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions={'randomforestregressor__' + k: v for k, v in param_distributions.items()},
        n_iter=n_iter,
        cv=3,  # Reduced CV for computational efficiency
        scoring='r2',
        n_jobs=-1,
        random_state=42,
        verbose=1
    )
    
    try:
        random_search.fit(X, y)
        best_score = random_search.best_score_
        best_params = random_search.best_params_
        
        # Clean up parameter names
        cleaned_params = {}
        for k, v in best_params.items():
            cleaned_params[k.replace('randomforestregressor__', '')] = v
        
    except Exception as e:
        print(f"Randomized search error: {e}")
        # Fallback to simpler parameter search
        best_score = -np.inf
        best_params = {}
        print("Using fallback parameter search...")
        
        # Simple grid for fallback
        simple_params = [
            {'n_estimators': 100, 'max_depth': 6, 'max_features': 'auto'},
            {'n_estimators': 200, 'max_depth': None, 'max_features': 'sqrt'},
            {'n_estimators': 300, 'max_depth': 8, 'max_features': 'auto'}
        ]
        
        for params in simple_params:
            try:
                rf_model = RandomForestRegressor(
                    n_estimators=params['n_estimators'],
                    max_depth=params['max_depth'],
                    max_features=params['max_features'],
                    min_samples_split=2,
                    min_samples_leaf=1,
                    random_state=42,
                    n_jobs=-1
                )
                pipeline = make_pipeline(ct, rf_model)
                score = cross_val_score(pipeline, X, y, cv=3, scoring='r2').mean()
                if score > best_score:
                    best_score = score
                    best_params = params
            except Exception as e2:
                print(f"Fallback parameter combination error: {e2}")
    
    end_time = time.time()
    print(f"Parameter search completed in {end_time - start_time:.2f} seconds")
    
    # Store best results for current feature count
    feature_increment_results.append({
        'num_features': num_features,
        'features': current_features.copy(),
        'best_r2': best_score,
        'best_params': best_params
    })
    
    print(f"Best R²: {best_score:.4f}")
    print(f"Best parameters: {best_params}")

# Step 3: Visualize results
plt.figure(figsize=(14, 7))

# Plot R² vs feature count
r2_scores = [result['best_r2'] for result in feature_increment_results]
feature_counts = [result['num_features'] for result in feature_increment_results]

plt.plot(feature_counts, r2_scores, 'o-', linewidth=2, markersize=8, color='blue')
plt.xlabel('Number of Features')
plt.ylabel('R² Score')
plt.title('Random Forest Regression Performance vs Feature Count')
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
plt.savefig('outputs/figures/random_forest_feature_increment_analysis.png', dpi=300, bbox_inches='tight')
plt.show()

# Step 4: Output detailed results
print("\n=== Random Forest Feature Increment Analysis Results ===")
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
print(f"\n=== Training Final Random Forest Model (using all {len(all_features)} features) ===")
X = playoffStats[all_features]
y = playoffStats['bpm'].astype(np.float32)

# Feature engineering
categorical_features = ['pos'] if 'pos' in all_features else []

ct = make_column_transformer(
    (OneHotEncoder(sparse_output=False, handle_unknown='ignore'), categorical_features),
    remainder='passthrough'
)

# Use best parameters
final_model = RandomForestRegressor(
    n_estimators=best_result['best_params'].get('n_estimators', 200),
    max_depth=best_result['best_params'].get('max_depth', None),
    max_features=best_result['best_params'].get('max_features', 'auto'),
    min_samples_split=best_result['best_params'].get('min_samples_split', 2),
    min_samples_leaf=best_result['best_params'].get('min_samples_leaf', 1),
    random_state=42,
    n_jobs=-1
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
importances = final_pipeline.named_steps['randomforestregressor'].feature_importances_

# Visualize
plt.figure(figsize=(14, 8))
importance_series = pd.Series(importances, index=feature_names)
importance_series.sort_values().plot.barh(color='green')
plt.xlabel('Importance')
plt.title('Random Forest Feature Importances')
plt.tight_layout()
plt.savefig('outputs/figures/random_forest_feature_importance_analysis.png', dpi=300, bbox_inches='tight')
plt.show()

print("Random Forest program execution completed!")