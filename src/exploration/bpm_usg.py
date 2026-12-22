import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import mean_squared_error, r2_score
from scipy import stats
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

# Load and filter data
playoffStats = pd.read_csv('data/raw/playoffStats.csv')
playoffStats = playoffStats[
    (playoffStats['season'] >= 1980) & 
    (playoffStats['mp_per_g'] > 3) & 
    (playoffStats['g'] > 2)
]
playoffStats[["usg_pct","bpm"]].to_csv('data/processed/bpm_usg_data.csv', index=False)
# Set the Seaborn theme
sns.set_theme(style="whitegrid", font="Arial", rc={"axes.titlesize": 14})
plt.figure(figsize=(10, 6))

# ===== Calculate the regression line =====
x = playoffStats['usg_pct']
y = playoffStats['bpm']

# Calculate regression parameters using least squares
slope, intercept, r_value, p_value, std_err = stats.linregress(x, y)
regression_line = intercept + slope * x

# ===== Plot the scatter plot =====
sc = sns.scatterplot(
    data=playoffStats,
    x="usg_pct", y="bpm",
    hue="season", palette="viridis", alpha=0.5,
    size="mp_per_g", sizes=(20, 200),
    legend=False
)

# Add the regression line
plt.plot(x, regression_line, 
         color='red', linewidth=2, 
         label=f'Regression (R²={r_value**2:.2f})')

# Annotate the regression equation
equation_text = f'y = {slope:.2f}x + {intercept:.2f}'
plt.text(0.05, 0.95, equation_text, 
         transform=plt.gca().transAxes,
         ha='left', va='top', 
         bbox=dict(facecolor='white', alpha=0.8))

plt.title("USG% vs. BPM with Regression (1980-Present)", fontsize=14)
plt.xlabel("Usage Percentage (%)")
plt.ylabel("Box Plus/Minus (BPM)")

# ===== Add the legend =====
# 1. Colorbar (season)
plt.subplots_adjust(right=0.8)
cbar_ax = plt.gcf().add_axes([0.82, 0.15, 0.02, 0.7])
norm = Normalize(vmin=playoffStats['season'].min(), vmax=playoffStats['season'].max())
sm = ScalarMappable(norm=norm, cmap="viridis")
sm.set_array([])
plt.colorbar(sm, cax=cbar_ax, label="Season")

# 2. Size legend (mp_per_g) and regression line legend
size_values = [5, 20, 40]
legend_elements = [
    plt.scatter([], [], s=s*5, color='gray', alpha=0.5, label=f'{s} min') 
    for s in size_values
] + [plt.Line2D([0], [0], color='red', lw=2, label=f'Regression (R²={r_value**2:.3f})')]

plt.legend(
    handles=legend_elements,
    title="Legend",
    loc='upper left',
    bbox_to_anchor=(1.02, 1),
    frameon=True
)

plt.savefig("outputs/figures/playoff_bpm_regression.png", dpi=300, bbox_inches="tight")
plt.show()

# Calculate predicted values
y_pred = intercept + slope * x

# Calculate key metrics
r2 = r2_score(y, y_pred)
rmse = mean_squared_error(y, y_pred)
bpm_std = np.std(y)
def mean_bias_error(y_true, y_pred):
    return np.mean(y_pred - y_true)  # Positive values indicate overall overestimation, negative values indicate overall underestimation

mbe = mean_bias_error(y, y_pred)
print(f"MBE: {mbe:.4f}")
print(y)
print(y_pred)

print(f"""
Regression Quality Report:
1. R² = {r2:.3f} (USG% explains {round(r2*100)}% of BPM variance)
2. RMSE = {rmse:.2f} (BPM std dev = {bpm_std:.2f})
3. Slope p-value = {p_value:.4f} {'(significant)' if p_value < 0.05 else '(not significant)'}
""")

# Residual Diagnostics Plot
residuals = y - y_pred
plt.figure(figsize=(12,4))

# Left plot: Residual distribution
plt.subplot(121)
sns.histplot(residuals, kde=True)
plt.title("Residual Distribution")
plt.xlabel("Residuals")
plt.ylabel("Frequency")

# Right plot: Residuals vs Predicted
plt.subplot(122)
plt.scatter(y_pred, residuals, alpha=0.5)
plt.axhline(0, color='red')
plt.title("Residuals vs Predicted Values")
plt.xlabel("Predicted BPM")
plt.ylabel("Residuals")

plt.tight_layout()
plt.show()