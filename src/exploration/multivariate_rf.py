import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.inspection import PartialDependenceDisplay
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

# 数据加载和筛选
playoffStats = pd.read_csv('data/raw/playoffStats.csv')
playoffStats = playoffStats[
    (playoffStats['season'] >= 1980) & 
    (playoffStats['mp_per_g'] > 3) & 
    (playoffStats['g'] > 2)
].copy()
playoffStats = playoffStats.dropna(subset=['ts_pct', 'bpm'])

# 添加可能相关的其他特征（根据实际情况调整）
features = ['ts_pct','age','g','gs','usg_pct']
X = playoffStats[features]
y = playoffStats['bpm']

# 训练随机森林模型
rf = RandomForestRegressor(
    n_estimators=200,
    max_depth=5,
    min_samples_leaf=5,
    random_state=42
)
rf.fit(X, y)

# 获取预测值
y_pred = rf.predict(X)

# ===== 可视化主效果 =====
plt.figure(figsize=(14, 6))

# 左图：ts% vs BPM的实际与预测
plt.subplot(121)
sns.scatterplot(
    x=X['ts_pct'], y=y,
    hue=playoffStats['season'], palette="viridis", 
    size=playoffStats['mp_per_g'], sizes=(20, 200),
    alpha=0.6, legend=False
)
# 按ts%排序后绘制预测曲线
sorted_idx = np.argsort(X['ts_pct'])
plt.plot(X['ts_pct'].iloc[sorted_idx], y_pred[sorted_idx], 
         'r-', lw=3, label='RF Prediction')
plt.title("TS vs BPM (Random Forest Fit)")
plt.xlabel("True Shooting")
plt.ylabel("Box Plus/Minus (BPM)")

# 右图：特征重要性
plt.subplot(122)
importances = pd.DataFrame({
    'feature': features,
    'importance': rf.feature_importances_
}).sort_values('importance', ascending=False)
sns.barplot(
    data=importances, 
    y='feature', 
    x='importance', 
    color='blue'  # 直接指定颜色替代palette
)
plt.title("Feature Importance")
plt.tight_layout()

# ===== 添加图例 =====
# 颜色条(season)
plt.subplots_adjust(right=0.85)
cbar_ax = plt.gcf().add_axes([0.88, 0.15, 0.02, 0.7])
norm = Normalize(vmin=playoffStats['season'].min(), vmax=playoffStats['season'].max())
sm = ScalarMappable(norm=norm, cmap="viridis")
sm.set_array([])
plt.colorbar(sm, cax=cbar_ax, label="Season")

# 大小图例(mp_per_g)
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

# ===== 模型评估 =====
print(f"""
Random Forest Performance:
1. R² = {r2_score(y, y_pred):.3f}
2. RMSE = {np.sqrt(mean_squared_error(y, y_pred)):.2f}
3. Mean Absolute Error = {np.mean(np.abs(y - y_pred)):.2f}
""")


# ===== 残差分析 =====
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