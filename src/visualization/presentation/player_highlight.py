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
name = "LeBron James"
# Extract LeBron James's data
lebron = playoffStats[playoffStats['player'] == name]

# Set the Seaborn theme
sns.set_theme(style="whitegrid", font="Arial", rc={"axes.titlesize": 14})
plt.figure(figsize=(14, 6))

# ===== Subplot 1: USG% vs. TS% =====
plt.subplot(1, 2, 1)
# Plot scatter points for all players first
sns.scatterplot(
    data=playoffStats,
    x="usg_pct", y="ts_pct",
    hue="season", palette="viridis", alpha=0.5,
    size="mp_per_g", sizes=(20, 200),
    legend=False
)
# Highlight LeBron's data points (red star markers)
sns.scatterplot(
    data=lebron,
    x="usg_pct", y="ts_pct",
    color="red", marker="*", s=400,  # Red star marker, enlarged size
    label=name
)
plt.title(f"USG% vs. TS% (1980-Present)\n{name} Highlighted", fontsize=14)
plt.xlabel("Usage Percentage (%)")
plt.ylabel("True Shooting Percentage (%)")

# Add the legend
handles, labels = plt.gca().get_legend_handles_labels()
plt.legend(handles[-1:], labels[-1:], loc="upper right")  # Show only LeBron's legend entry

# ===== Subplot 2: USG% vs. DBPM =====
plt.subplot(1, 2, 2)
sns.scatterplot(
    data=playoffStats,
    x="usg_pct", y="dbpm",
    hue="season", palette="viridis", alpha=0.5,
    size="mp_per_g", sizes=(20, 200),
    legend=False
)

sns.scatterplot(
    data=lebron,
    x="usg_pct", y="dbpm",
    color="red", marker="*", s=400,
    label=name
)
plt.title(f"USG% vs. DBPM (1980-Present)\n{name} Highlighted", fontsize=14)
plt.xlabel("Usage Percentage (%)")
plt.ylabel("Defensive Box Plus/Minus")

# Use a shared colorbar
plt.tight_layout()
plt.subplots_adjust(right=0.85)  # Leave space for the colorbar
cbar_ax = plt.gcf().add_axes([0.88, 0.15, 0.02, 0.7])  # Colorbar position
norm = plt.Normalize(playoffStats['season'].min(), playoffStats['season'].max())
sm = plt.cm.ScalarMappable(cmap="viridis", norm=norm)
plt.colorbar(sm, cax=cbar_ax, label="Season")

plt.savefig(f"outputs/figures/presentation/playoff_stats_with_{name}.png", dpi=300, bbox_inches="tight")
plt.show()