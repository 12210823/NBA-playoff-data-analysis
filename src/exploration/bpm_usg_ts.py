import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import statsmodels.api as sm
from sklearn.preprocessing import StandardScaler

# 1. Data preparation
playoffStats = pd.read_csv('data/raw/playoffStats.csv')
data = playoffStats[
    (playoffStats['season'] >= 1980) & 
    (playoffStats['mp_per_g'] > 3) & 
    (playoffStats['g'] > 2)
][['bpm', 'usg_pct', 'ts_pct']].dropna()
data[["usg_pct", "ts_pct", "bpm"]].to_csv('data/processed/bpm_usg_ts_data.csv', index=False)

# 2. Standardize data (optional, improves numerical stability)
scaler = StandardScaler()
data_scaled = pd.DataFrame(scaler.fit_transform(data), columns=data.columns)

# 3. Fit a plane using least squares (multiple linear regression)
X = data[['usg_pct', 'ts_pct']]  # Independent variables
X = sm.add_constant(X)            # Add the intercept term
y = data['bpm']                   # Dependent variable
model = sm.OLS(y, X).fit()        # Ordinary least squares fit

# Print regression results
print(model.summary())

# 4. Generate the prediction grid
usg_grid = np.linspace(data['usg_pct'].min(), data['usg_pct'].max(), 20)
ts_grid = np.linspace(data['ts_pct'].min(), data['ts_pct'].max(), 20)
usg_mesh, ts_mesh = np.meshgrid(usg_grid, ts_grid)
bpm_pred = model.params['const'] + model.params['usg_pct']*usg_mesh + model.params['ts_pct']*ts_mesh

# 5. Plot the 3D figure
fig = plt.figure(figsize=(12, 8))
ax = fig.add_subplot(111, projection='3d')

# Plot the original data points
ax.scatter(
    data['usg_pct'], data['ts_pct'], data['bpm'],
    c='blue', alpha=0.5, label='Actual Data'
)

# Plot the regression plane
ax.plot_surface(
    usg_mesh, ts_mesh, bpm_pred,
    color='red', alpha=0.3, label='Regression Plane'
)

# Annotate
ax.set_xlabel('USG%', fontsize=12)
ax.set_ylabel('TS%', fontsize=12)
ax.set_zlabel('BPM', fontsize=12)
ax.set_title('3D Least Squares Fit: BPM = f(USG%, TS%)', fontsize=14)
ax.legend()

# Adjust the viewing angle
ax.view_init(elev=20, azim=45)  # Elevation 20 degrees, azimuth 45 degrees

plt.tight_layout()
plt.show()