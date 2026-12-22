import pandas as pd
from sklearn.model_selection import KFold
from sklearn.ensemble import VotingRegressor
from sklearn.linear_model import Ridge, Lasso
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import r2_score, mean_squared_error
import numpy as np
import matplotlib.pyplot as plt

# 1. Load data
data = pd.read_csv('data/raw/playoffStats.csv').dropna(subset=['bpm','usg_pct','fg_pct','fg3_pct','ft_pct','ast_pct','tov_pct','orb_pct','drb_pct','blk_pct','stl_pct','pf_per_g'])

# 2. Select features and target variable
X = data[['usg_pct']]
y = data['bpm']

# Diverse base learners without RF
base_estimators = [
    ('ridge', Ridge(alpha=0.1)),  # Regularized linear model
    ('lasso', Lasso(alpha=0.01)), # Linear model with feature selection
    ('svr_linear', SVR(C=1.0, kernel='linear')),  # Linear-kernel SVR
    ('svr_rbf', SVR(C=1.0, kernel='rbf', gamma='scale')),  # Nonlinear-kernel SVR
    ('knn', KNeighborsRegressor(n_neighbors=8, weights='distance')),  # Distance-weighted KNN
    ('dt', DecisionTreeRegressor(max_depth=6, min_samples_split=15, random_state=42))  # Conservative decision tree
]

# Create the soft voting regressor
voting_regressor = VotingRegressor(estimators=base_estimators)

# 5-fold cross-validation
kf = KFold(n_splits=5, shuffle=True, random_state=42)
r2_list = []
mse_list = []
mbe_list = []

print("Starting soft voting regressor performance test (without RF)...")
print("=" * 60)

for fold, (train_index, test_index) in enumerate(kf.split(X), 1):
    X_train, X_test = X.iloc[train_index], X.iloc[test_index]
    y_train, y_test = y.iloc[train_index], y.iloc[test_index]
    
    voting_regressor.fit(X_train, y_train)
    y_pred = voting_regressor.predict(X_test)
    
    # Calculate the three evaluation metrics
    r2 = r2_score(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    mbe = np.mean(y_pred - y_test)  # MBE
    
    r2_list.append(r2)
    mse_list.append(mse)
    mbe_list.append(mbe)
    
    print(f"Fold {fold}:")
    print(f"  R²  = {r2:.4f}, R = {np.sqrt(max(r2, 0)):.4f}")
    print(f"  MSE = {mse:.4f}, RMSE = {np.sqrt(mse):.4f}")
    print(f"  MBE = {mbe:.4f}")
    print("-" * 40)

# Calculate average performance
avg_r2 = np.mean(r2_list)
avg_mse = np.mean(mse_list)
avg_mbe = np.mean(mbe_list)
avg_rmse = np.sqrt(avg_mse)

print("=" * 60)
print("Soft Voting Regressor - Mean 5-Fold Cross-Validation Performance:")
print("=" * 60)
print(f"Mean R²    = {avg_r2:.4f}")
print(f"Mean R     = {np.sqrt(max(avg_r2, 0)):.4f}")
print(f"Mean MSE   = {avg_mse:.4f}")
print(f"Mean RMSE  = {avg_rmse:.4f}")
print(f"Mean MBE   = {avg_mbe:.4f}")

# Output detailed results for each fold
print("\nDetailed results for each fold:")
print("Fold\tR²\t\tMSE\t\tMBE")
for i, (r2, mse, mbe) in enumerate(zip(r2_list, mse_list, mbe_list), 1):
    print(f"{i}\t{r2:.4f}\t{mse:.4f}\t{mbe:.4f}")

# Plot results (using data from the last fold)
plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_pred, alpha=0.6, s=50)
plt.xlabel("True BPM")
plt.ylabel("Predicted BPM")
plt.title(f"Soft Voting Regressor\nMean R² = {avg_r2:.4f}, Mean RMSE = {avg_rmse:.4f}")

# Draw the diagonal
max_val = max(max(y_test), max(y_pred))
min_val = min(min(y_test), min(y_pred))
plt.plot([min_val, max_val], [min_val, max_val], linestyle='--', color='red', linewidth=2)

# Add evaluation metric text
plt.text(0.05, 0.95, f'R² = {avg_r2:.4f}\nRMSE = {avg_rmse:.4f}\nMBE = {avg_mbe:.4f}', 
         transform=plt.gca().transAxes, fontsize=10,
         verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

plt.tight_layout()
plt.show()

# MBE interpretation
if abs(avg_mbe) < 0.1:
    mbe_interpretation = "The model has minimal bias and predictions are essentially unbiased"
elif avg_mbe > 0:
    mbe_interpretation = f"The model tends to overestimate by an average of {avg_mbe:.3f} units"
else:
    mbe_interpretation = f"The model tends to underestimate by an average of {abs(avg_mbe):.3f} units"

print(f"\nMBE analysis: {mbe_interpretation}")