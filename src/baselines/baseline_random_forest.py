from sklearn.model_selection import RandomizedSearchCV
from sklearn.ensemble import RandomForestRegressor
from scipy.stats import randint
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt

# Load data
data = pd.read_csv('data/processed/bpm_usg_data.csv')
X = data[['usg_pct']]
y = data['bpm']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Define parameter distributions
param_dist = {
    'n_estimators': randint(100, 300),       # Number of trees in the forest
    'max_depth': [None, 5, 10, 20],           # Maximum depth
    'min_samples_split': randint(2, 10),      # Minimum samples required to split an internal node
    'min_samples_leaf': randint(1, 4),        # Minimum samples in a leaf node
    'max_features': ['sqrt', 'log2', 0.8]     # Maximum number of features selected per tree
}

# Initialize RandomizedSearchCV
random_search = RandomizedSearchCV(
    estimator=RandomForestRegressor(random_state=42),
    param_distributions=param_dist,
    n_iter=30,          # Number of iterations, kept reasonably low
    cv=5,
    n_jobs=-1,
    scoring='r2',
    random_state=42,
    verbose=1
)

# Fit search
random_search.fit(X_train, y_train)

# Use best model
model = random_search.best_estimator_
print("Best parameters:", random_search.best_params_)

# Predict and evaluate
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"Mean Squared Error (MSE): {mse:.2f}")
print(f"R-squared value: {r2:.3f}")
def mean_bias_error(y_true, y_pred):
    return np.mean(y_pred - y_true)  # Positive values indicate overall overestimation, negative values indicate overall underestimation
mbe = mean_bias_error(y, y_pred)
print(f"MBE: {mbe:.4f}")
# Plot results
plt.scatter(X_test, y_test, color='blue', label='Actual')
plt.scatter(X_test, y_pred, color='red', alpha=0.6, label='Predicted')
plt.xlabel('USG%')
plt.ylabel('BPM')
plt.title('USG% vs BPM Prediction (Random Forest Tuned)')
plt.legend()
plt.show()
