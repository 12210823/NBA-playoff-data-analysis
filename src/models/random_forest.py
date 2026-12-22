# -*- coding: utf-8 -*-
"""
Random Forest Model with Optimized Parameters
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.compose import make_column_transformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import joblib

# Read data
all_features = [
    'pos', 'usg_pct', 'fg_pct', 'fg3_pct', 'ft_pct',
    'ast_pct', 'tov_pct', 'orb_pct', 'drb_pct',
    'blk_pct', 'stl_pct', 'pf_per_g', 'ts_pct'
]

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

# Prepare data
X = playoffStats[all_features]
y = playoffStats['bpm'].astype(np.float32)

# Feature engineering
categorical_features = ['pos']
numeric_features = [f for f in all_features if f != 'pos']

# Create column transformer
ct = make_column_transformer(
    (OneHotEncoder(sparse_output=False, handle_unknown='ignore'), categorical_features),
    remainder='passthrough'
)

# Create Random Forest model with optimized parameters
rf_model = RandomForestRegressor(
    n_estimators=1500,
    max_depth=None,           # No maximum depth (nodes expanded until pure)
    max_features=1.0,      # sqrt(n_features) features considered for split
    min_samples_split=2,      # Minimum samples required to split a node
    min_samples_leaf=1,       # Minimum samples required at a leaf node
    random_state=42,          # For reproducibility
    n_jobs=-1,               # Use all available cores
    bootstrap=True,           # Bootstrap samples when building trees
    oob_score=True           # Calculate out-of-bag score
)

# Create pipeline
pipeline = make_pipeline(ct, rf_model)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("=== Training Random Forest Model ===")
print(f"Training samples: {X_train.shape[0]}")
print(f"Test samples: {X_test.shape[0]}")
print(f"Number of features: {X_train.shape[1]}")

# Train the model
print("\nTraining model...")
pipeline.fit(X_train, y_train)

# Get feature names after transformation
feature_names = pipeline.named_steps['columntransformer'].get_feature_names_out()

# Make predictions
y_pred = pipeline.predict(X_test)

# Calculate metrics
r2 = r2_score(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mse)

# Cross-validation scores
cv_scores = cross_val_score(pipeline, X, y, cv=5, scoring='r2')
mean_cv_score = cv_scores.mean()
std_cv_score = cv_scores.std()

print("\n=== Model Performance ===")
print(f"R² Score: {r2:.4f}")
print(f"MSE: {mse:.4f}")
print(f"RMSE: {rmse:.4f}")
print(f"MAE: {mae:.4f}")
print(f"5-fold CV R²: {mean_cv_score:.4f} (±{std_cv_score:.4f})")

# Get feature importances
importances = pipeline.named_steps['randomforestregressor'].feature_importances_

# Create feature importance DataFrame
feature_importance_df = pd.DataFrame({
    'feature': feature_names,
    'importance': importances
}).sort_values('importance', ascending=False)

print("\n=== Top 10 Feature Importances ===")
print(feature_importance_df.head(10).to_string(index=False))

# Get OOB score if available
try:
    oob_score = pipeline.named_steps['randomforestregressor'].oob_score_
    print(f"\nOut-of-Bag Score: {oob_score:.4f}")
except:
    print("\nOOB score not available")

# Feature Importance Visualization
plt.figure(figsize=(12, 8))
top_features = feature_importance_df.head(15)
plt.barh(range(len(top_features)), top_features['importance'])
plt.yticks(range(len(top_features)), top_features['feature'])
plt.xlabel('Feature Importance')
plt.title('Random Forest Feature Importances')
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig('outputs/figures/random_forest_feature_importance.png', dpi=300, bbox_inches='tight')
plt.show()

# Actual vs Predicted Plot
plt.figure(figsize=(10, 6))
plt.scatter(y_test, y_pred, alpha=0.6)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
plt.xlabel('Actual BPM')
plt.ylabel('Predicted BPM')
plt.title('Actual vs Predicted BPM Values')
plt.text(0.05, 0.95, f'R² = {r2:.3f}', transform=plt.gca().transAxes, 
         fontsize=12, verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
plt.tight_layout()
plt.savefig('outputs/figures/actual_vs_predicted.png', dpi=300, bbox_inches='tight')
plt.show()

# Residual Plot
residuals = y_test - y_pred
plt.figure(figsize=(10, 6))
plt.scatter(y_pred, residuals, alpha=0.6)
plt.axhline(y=0, color='r', linestyle='--')
plt.xlabel('Predicted BPM')
plt.ylabel('Residuals')
plt.title('Residual Plot')
plt.tight_layout()
plt.savefig('outputs/figures/residual_plot.png', dpi=300, bbox_inches='tight')
plt.show()

# Save the model
joblib.dump(pipeline, 'outputs/models/random_forest_model.pkl')
print("\nModel saved as 'outputs/models/random_forest_model.pkl'")

# Model summary
print("\n=== Model Summary ===")
print("Best Parameters:")
print(f"  n_estimators: 1500")
print(f"  max_depth: None (unlimited)")
print(f"  max_features: 'sqrt'")
print(f"  min_samples_split: 2")
print(f"  min_samples_leaf: 1")
print(f"  random_state: 42")

print(f"\nFinal Performance:")
print(f"  Test R²: {r2:.4f}")
print(f"  Test MSE: {mse:.4f}")
print(f"  5-fold CV R²: {mean_cv_score:.4f} ± {std_cv_score:.4f}")
def mean_bias_error(y_true, y_pred):
    return np.mean(y_pred - y_true)  # Positive values indicate overall overestimation, negative values indicate overall underestimation
mbe = mean_bias_error(y_test, y_pred)
print(f"MBE: {mbe:.4f}")
# Load and test the saved model (optional)
print("\n=== Testing Saved Model ===")
loaded_model = joblib.load('outputs/models/random_forest_model.pkl')
y_pred_loaded = loaded_model.predict(X_test)
r2_loaded = r2_score(y_test, y_pred_loaded)
print(f"Loaded model R²: {r2_loaded:.4f}")

print("\n=== Random Forest Model Training Completed ===")