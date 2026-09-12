import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

# 数据加载和筛选
playoffStats = pd.read_csv('data/raw/playoffStats.csv')

name = 'LeBron James'
lebron = playoffStats[
    (playoffStats['player'] == name) & 
    (playoffStats['season'] >= 1980)
].sort_values('season')

# 设置画布
fig, ax = plt.subplots(figsize=(10, 6))
sns.set_theme(style="whitegrid")

# 绘制散点（颜色表示赛季）
scatter = sns.scatterplot(
    data=lebron,
    x="usg_pct", y="ts_pct",
    hue="season", palette="viridis", 
    s=100, alpha=0.8,
    legend=False,  # 关闭默认图例
    ax=ax  # 明确指定axes
)

# 添加时间流向箭头
for i in range(len(lebron)-1):
    ax.annotate(
        "", xy=(lebron.iloc[i+1]['usg_pct'], lebron.iloc[i+1]['ts_pct']),
        xytext=(lebron.iloc[i]['usg_pct'], lebron.iloc[i]['ts_pct']),
        arrowprops=dict(arrowstyle="->", color="gray", lw=1, alpha=0.5)
    )

# 标注关键年份
for _, row in lebron.iterrows():
    ax.text(
        row['usg_pct']+0.5, row['ts_pct'],
        f"{int(row['season'])}", 
        fontsize=8, ha='left'
    )

# 添加color bar
norm = Normalize(vmin=lebron['season'].min(), vmax=lebron['season'].max())
sm = ScalarMappable(norm=norm, cmap='viridis')
sm.set_array([])

# 明确指定colorbar的axes
cbar = fig.colorbar(sm, ax=ax, label='Season')
cbar.set_ticks(range(int(lebron['season'].min()), int(lebron['season'].max())+1, 5))  # 每5年一个刻度

ax.set_title(f"{name}: TS% vs. USG% Trend")
ax.set_xlabel("Usage Percentage (USG%)")
ax.set_ylabel("True Shooting Percentage (TS%)")
plt.tight_layout()
plt.grid(True)
plt.savefig(f"outputs/figures/presentation/{name}_usg_ts_trend.png", dpi=300, bbox_inches='tight')
plt.show()