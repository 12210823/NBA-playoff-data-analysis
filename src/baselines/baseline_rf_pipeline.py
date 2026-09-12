import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, cross_validate
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt
import numpy as np

# Load the data
data = pd.read_csv('data/processed/bpm_usg_data.csv')

# Prepare features (X) and target (y)
X = data[['usg_pct']]  # Features
y = data['bpm']        # Target

# Split data into 80% training and 20% testing (holdout set)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    test_size=0.2, 
    random_state=42
)

# Initialize the Random Forest model
rf_model = RandomForestRegressor(
    n_estimators=200,
    max_depth=5,
    max_features=0.8,
    min_samples_leaf=3,
    min_samples_split=2,
    random_state=42
)

# --- Cross-Validation (on the TRAINING set) ---
cv_scores = cross_val_score(
    rf_model, 
    X_train, 
    y_train, 
    cv=5,  # 5-fold CV
    scoring='r2'  # Alternatives: 'neg_mean_squared_error'
)
print(cv_scores)
print(cv_scores.mean())

# --- Final Evaluation (on the TEST set) ---
# Train the model on the full training set
rf_model.fit(X_train, y_train)
y_pred = rf_model.predict(X_test)

# Evaluate
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print("\nHoldout Test Set Performance:")
print(f"- MSE: {mse:.2f}")
print(f"- R²: {r2:.3f}")

# Feature Importance
print("\nFeature Importance:")
print(f"- usg_pct: {rf_model.feature_importances_[0]:.4f}")

# Visualization
plt.scatter(X_test, y_test, color='blue', alpha=0.5, label='Actual')
plt.scatter(X_test, y_pred, color='red', alpha=0.5, label='Predicted')
plt.xlabel('USG%')
plt.ylabel('BPM')
plt.title('Random Forest: Actual vs Predicted BPM')
plt.legend()
plt.show()