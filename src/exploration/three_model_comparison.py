import pandas as pd
import numpy as np
from sklearn.model_selection import KFold, cross_val_score
from sklearn.ensemble import RandomForestRegressor, AdaBoostRegressor
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBRegressor
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeRegressor

# Load data
data = pd.read_csv("data/raw/playoffStats.csv")

# Feature sets
features_full = [
     'usg_pct', 'pos', 'fg_per_g','fg3_per_g', 'ft_per_g',
    'ast_pct', 'tov_pct', 'orb_per_g','drb_per_g',
    'blk_per_g', 'stl_pct', 'pf_per_g', 'ts_pct'
]
target = 'bpm'

# Encode pos
le = LabelEncoder()
data['pos'] = le.fit_transform(data['pos'].astype(str))

data = data.dropna(subset=features_full+[target])
X_full = data[features_full]
y = data[target]

kf = KFold(n_splits=5, shuffle=True, random_state=42)

# Models with fixed parameters
rf_best = RandomForestRegressor(
    n_estimators=500, max_depth=6, max_features='sqrt',
    min_samples_split=5, min_samples_leaf=2, random_state=42
)
ada_best = AdaBoostRegressor(
    n_estimators=70, learning_rate=0.7896910002727693,estimator=DecisionTreeRegressor(max_depth=3) , loss='linear', random_state=42
)
xgb_best = XGBRegressor(
    n_estimators=1000, learning_rate=0.02, max_depth=4,
    colsample_bytree=1.0, subsample=0.1,
    objective='reg:squarederror',
    random_state=42, n_jobs=-1
)

# Incrementally add features
results = []
for i in range(1, len(features_full)+1):
    feats = features_full[:i]
    X_sub = X_full[feats]
    
    rf_r2 = np.mean(cross_val_score(rf_best, X_sub, y, cv=kf, scoring='r2'))
    ada_r2 = np.mean(cross_val_score(ada_best, X_sub, y, cv=kf, scoring='r2'))
    xgb_r2 = np.mean(cross_val_score(xgb_best, X_sub, y, cv=kf, scoring='r2'))
    
    results.append((i, feats[-1], rf_r2, ada_r2, xgb_r2))

# Table
results_df = pd.DataFrame(results, columns=['NumFeatures','NewFeature','R2_RF','R2_Ada','R2_XGB'])
print(results_df)

# Plot
plt.figure(figsize=(9,6))
plt.plot(results_df['NumFeatures'], results_df['R2_RF'], marker='o', label='Random Forest')
plt.plot(results_df['NumFeatures'], results_df['R2_Ada'], marker='s', label='AdaBoost')
plt.plot(results_df['NumFeatures'], results_df['R2_XGB'], marker='^', label='XGBoost')
plt.xlabel('Number of Features Included')
plt.ylabel('Cross-validated R²')
plt.title('R² Evolution with Increasing Features')
plt.legend()
plt.grid(True)
plt.show()