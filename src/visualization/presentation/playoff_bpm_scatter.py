import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Load and filter data
playoffStats = pd.read_csv('data/raw/playoffStats.csv')
playoffStats = playoffStats[
    (playoffStats['season'] >= 1980) & 
    (playoffStats['mp_per_g'] > 3) & 
    (playoffStats['g'] > 2)
]

# Extract LeBron James's data
lebron = playoffStats[playoffStats['player'] == 'LeBron James']

# Set the Seaborn theme
sns.set_theme(style="whitegrid", font="Arial", rc={"axes.titlesize": 14})
plt.figure(figsize=(14, 6))

# ===== Subplot 1: USG% vs. TS% =====
plt.subplot(1, 2, 1)
# Plot scatter points for all players first
sns.scatterplot(
    data=playoffStats,
    x="usg_pct", y="bpm",
    hue="season", palette="viridis", alpha=0.5,
    size="mp_per_g", sizes=(20, 200),
    legend=False
)

plt.title("USG% vs. BPM (1980-Present)", fontsize=14)
plt.xlabel("Usage Percentage (%)")
plt.ylabel("BPM")


# ===== Subplot 2: USG% vs. DBPM =====
plt.subplot(1, 2, 2)
sns.scatterplot(
    data=playoffStats,
    x="usg_pct", y="dbpm",
    hue="season", palette="viridis", alpha=0.5,
    size="mp_per_g", sizes=(20, 200),
    legend=False
)
plt.title("USG% vs. DBPM (1980-Present)", fontsize=14)
plt.xlabel("Usage Percentage (%)")
plt.ylabel("Defensive Box Plus/Minus")

# Use a shared colorbar
plt.tight_layout()
plt.subplots_adjust(right=0.85)  # Leave space for the colorbar
cbar_ax = plt.gcf().add_axes([0.88, 0.15, 0.02, 0.7])  # Colorbar position
norm = plt.Normalize(playoffStats['season'].min(), playoffStats['season'].max())
sm = plt.cm.ScalarMappable(cmap="viridis", norm=norm)
plt.colorbar(sm, cax=cbar_ax, label="Season")

plt.savefig("outputs/figures/presentation/playoff_bpm.png", dpi=300, bbox_inches="tight")
plt.show()



# Data preparation
name = 'Derrick Rose'
player_data = playoffStats[playoffStats['player'] == name]

# Set the Seaborn style
sns.set_theme(style="whitegrid", font="Arial", 
              rc={"axes.titlesize": 14, "axes.labelsize": 12})

# Create the figure
plt.figure(figsize=(14, 6), dpi=100)

# ===== Left plot: USG% trend =====
plt.subplot(1, 2, 1)
sns.lineplot(
    data=player_data,
    x='season', y='usg_pct',
    marker='o', markersize=8, color='#1f77b4',
    linewidth=2, label='USG%'
)
plt.title("USG Percentage Trend by Season", pad=20)
plt.xlabel("Season")
plt.ylabel("Usage Percentage (%)")
plt.grid(True, linestyle='--', alpha=0.6)
plt.legend(frameon=True, facecolor='white')

# ===== Right plot: TS% trend =====
plt.subplot(1, 2, 2)
sns.lineplot(
    data=player_data,
    x='season', y='ts_pct',
    marker='o', markersize=8, color='#ff7f0e',
    linewidth=2, label='TS%'
)
plt.title("TS Trend by Season", pad=20)
plt.xlabel("Season")
plt.ylabel("True Shooting")
plt.grid(True, linestyle='--', alpha=0.6)
plt.legend(frameon=True, facecolor='white')

# Add the overall title
plt.suptitle(
    f"{name}: Offensive Efficiency Analysis\n(Seasons {int(player_data['season'].min())}-{int(player_data['season'].max())})", 
    fontsize=16, 
    y=1.05,
    weight='bold'
)

# Adjust the layout
plt.tight_layout()
plt.savefig(
    f"outputs/figures/presentation/{name}_offensive_stats_seaborn.png", 
    dpi=300, 
    bbox_inches='tight',
    facecolor='white'
)
plt.show()