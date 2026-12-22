import pandas as pd
from sklearn.model_selection import KFold
from xgboost import XGBRegressor
from sklearn.metrics import r2_score
import numpy as np
import matplotlib.pyplot as plt

# 1. Load data
data = pd.read_csv('data/raw/playoffStats.csv').dropna(subset=['bpm','usg_pct','fg_pct','fg3_pct','ft_pct','ast_pct','tov_pct','orb_pct','drb_pct','blk_pct','stl_pct','pf_per_g'])


# 2. Select features and target variable
X = data[['usg_pct']]  # Input features
y = data['bpm']               # Target: BPM


# Build the XGBoost regression model
model = XGBRegressor(
    n_estimators=500,
    learning_rate=0.05,
    max_depth=4,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42
)


# 2. Set up 5-fold cross-validation
kf = KFold(n_splits=5, shuffle=True, random_state=42)

r2_list = []

# 3. Loop over each fold
for train_index, test_index in kf.split(X):
    X_train, X_test = X.iloc[train_index], X.iloc[test_index]
    y_train, y_test = y.iloc[train_index], y.iloc[test_index]

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    r2 = r2_score(y_test, y_pred)
    r2_list.append(r2)
    print(f"Fold R² = {r2:.4f},  R = {np.sqrt(r2):.4f}")

# 4. Output the mean correlation
avg_r2 = np.mean(r2_list)
avg_R  = np.sqrt(avg_r2)
def mean_bias_error(y_true, y_pred):
    return np.mean(y_pred - y_true)  # Positive values indicate overall overestimation, negative values indicate overall underestimation
mbe = mean_bias_error(y_test, y_pred)
print(f"MBE: {mbe:.4f}")
print(f"\nAverage 5-Fold R² = {avg_r2:.4f},  Average R = {avg_R:.4f}")

# 7. Plot the scatter plot
plt.figure(figsize=(6,6))
plt.scatter(y_test, y_pred)
plt.xlabel("True BPM")
plt.ylabel("Predicted BPM")
plt.title("GradientBoostingRegressor")
# Draw the diagonal (ideal prediction line)
max_val = max(max(y_test), max(y_pred))
min_val = min(min(y_test), min(y_pred))
plt.plot([min_val, max_val], [min_val, max_val], linestyle='--')
