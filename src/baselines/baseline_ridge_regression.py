import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt
import numpy as np

# Load data
df = pd.read_csv("data/processed/bpm_usg_data.csv")

# Features and target
X = df[['usg_pct']]
y = df['bpm']

# Split into training and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Parameter range (alpha is the regularization strength)
param_grid = {
    'alpha': np.logspace(-3, 3, 20)  # 20 points from 0.001 to 1000, typically more appropriate on a logarithmic scale
}

# Grid search with cross-validation
grid_search = GridSearchCV(
    Ridge(),
    param_grid,
    cv=5,               # 5-fold cross-validation
    scoring='r2',       # Use R² as the evaluation metric
    n_jobs=-1,          # Parallel computation
    verbose=1
)

# Fit the model
grid_search.fit(X_train, y_train)

# Best model
best_model = grid_search.best_estimator_
print("Best alpha:", grid_search.best_params_['alpha'])

# Predict on the test set
y_pred = best_model.predict(X_test)

# Evaluate
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print(f"MSE: {mse:.2f}")
print(f"R²: {r2:.3f}")

# Visualization
plt.figure(figsize=(8, 6))
plt.scatter(X_test, y_test, color='lightgray', label='True BPM', alpha=0.6)
plt.plot(X_test, y_pred, color='red', linewidth=2, label='Best Ridge Prediction')
plt.xlabel('USG%')
plt.ylabel('BPM')
plt.title(f'Ridge Regression (Best α = {grid_search.best_params_["alpha"]:.4f})')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
