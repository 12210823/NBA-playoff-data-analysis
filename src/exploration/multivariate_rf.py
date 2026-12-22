import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.inspection import PartialDependenceDisplay
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

# Load and filter data
playoffStats = pd.read_csv('data/raw/playoffStats.csv')
playoffStats = playoffStats[
    (playoffStats['season'] >= 1980) & 
    (playoffStats['mp_per_g'] > 3) & 
    (playoffStats['g'] > 2)
].copy()
playoffStats = playoffStats.dropna(subset=['ts_pct', 'bpm'])

# Add other potentially relevant features (adjust as needed)
features = ['ts_pct','age','g','gs','usg_pct']
X = playoffStats[features]
y = playoffStats['bpm']

# Train the random forest model
rf = RandomForestRegressor(
    n_estimators=200,
    max_depth=5,
    min_samples_leaf=5,
    random_state=42
)
rf.fit(X, y)

# Get predicted values
y_pred = rf.predict(X)

# ===== Visualize the main effects =====
plt.figure(figsize=(14, 6))

# Left plot: actual and predicted BPM vs TS%
plt.subplot(121)
sns.scatterplot(
    x=X['ts_pct'], y=y,
    hue=playoffStats['season'], palette="viridis", 
    size=playoffStats['mp_per_g'], sizes=(20, 200),
    alpha=0.6, legend=False
)
# Sort by TS% and plot the prediction curve
sorted_idx = np.argsort(X['ts_pct'])
plt.plot(X['ts_pct'].iloc[sorted_idx], y_pred[sorted_idx], 
         'r-', lw=3, label='RF Prediction')
plt.title("TS vs BPM (Random Forest Fit)")
plt.xlabel("True Shooting")
plt.ylabel("Box Plus/Minus (BPM)")

# Right plot: feature importance
plt.subplot(122)
importances = pd.DataFrame({
    'feature': features,
    'importance': rf.feature_importances_
}).sort_values('importance', ascending=False)
sns.barplot(
    data=importances, 
    y='feature', 
    x='importance', 
    color='blue'  # Specify the color directly instead of using a palette
)
plt.title("Feature Importance")
plt.tight_layout()

# ===== Add the legend =====
# Colorbar (season)
plt.subplots_adjust(right=0.85)
cbar_ax = plt.gcf().add_axes([0.88, 0.15, 0.02, 0.7])
norm = Normalize(vmin=playoffStats['season'].min(), vmax=playoffStats['season'].max())
sm = ScalarMappable(norm=norm, cmap="viridis")
sm.set_array([])
plt.colorbar(sm, cax=cbar_ax, label="Season")

# Size legend (mp_per_g)
size_values = [10, 30, 50]
legend_elements = [
    plt.scatter([], [], s=s*4, color='gray', alpha=0.6, label=f'{s} min') 
    for s in size_values
]
plt.legend(
    handles=legend_elements,
    title="MP per Game",
    loc='upper left',
    bbox_to_anchor=(1.02, 1),
    frameon=True
)

plt.savefig("outputs/figures/bpm_rf_analysis.png", dpi=300, bbox_inches="tight")
plt.show()

# ===== Model evaluation =====
print(f"""
Random Forest Performance:
1. R² = {r2_score(y, y_pred):.3f}
2. RMSE = {np.sqrt(mean_squared_error(y, y_pred)):.2f}
3. Mean Absolute Error = {np.mean(np.abs(y - y_pred)):.2f}
""")


# ===== Residual analysis =====
residuals = y - y_pred
plt.figure(figsize=(12,4))
plt.subplot(121)
sns.histplot(residuals, kde=True)
plt.title("Residual Distribution")
plt.subplot(122)
plt.scatter(y_pred, residuals, alpha=0.5)
plt.axhline(0, color='red')
plt.title("Residuals vs Predicted")
plt.tight_layout()
plt.show()