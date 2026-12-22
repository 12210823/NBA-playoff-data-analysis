import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

# Load and filter data
playoffStats = pd.read_csv('data/raw/playoffStats.csv')

name = 'LeBron James'
lebron = playoffStats[
    (playoffStats['player'] == name) & 
    (playoffStats['season'] >= 1980)
].sort_values('season')

# Set up the figure
fig, ax = plt.subplots(figsize=(10, 6))
sns.set_theme(style="whitegrid")

# Plot scatter points (color represents season)
scatter = sns.scatterplot(
    data=lebron,
    x="usg_pct", y="ts_pct",
    hue="season", palette="viridis", 
    s=100, alpha=0.8,
    legend=False,  # Disable the default legend
    ax=ax  # Explicitly specify the axes
)

# Add arrows indicating the direction of time
for i in range(len(lebron)-1):
    ax.annotate(
        "", xy=(lebron.iloc[i+1]['usg_pct'], lebron.iloc[i+1]['ts_pct']),
        xytext=(lebron.iloc[i]['usg_pct'], lebron.iloc[i]['ts_pct']),
        arrowprops=dict(arrowstyle="->", color="gray", lw=1, alpha=0.5)
    )

# Label key years
for _, row in lebron.iterrows():
    ax.text(
        row['usg_pct']+0.5, row['ts_pct'],
        f"{int(row['season'])}", 
        fontsize=8, ha='left'
    )

# Add the colorbar
norm = Normalize(vmin=lebron['season'].min(), vmax=lebron['season'].max())
sm = ScalarMappable(norm=norm, cmap='viridis')
sm.set_array([])

# Explicitly specify the colorbar axes
cbar = fig.colorbar(sm, ax=ax, label='Season')
cbar.set_ticks(range(int(lebron['season'].min()), int(lebron['season'].max())+1, 5))  # One tick every 5 years

ax.set_title(f"{name}: TS% vs. USG% Trend")
ax.set_xlabel("Usage Percentage (USG%)")
ax.set_ylabel("True Shooting Percentage (TS%)")
plt.tight_layout()
plt.grid(True)
plt.savefig(f"outputs/figures/presentation/{name}_usg_ts_trend.png", dpi=300, bbox_inches='tight')
plt.show()