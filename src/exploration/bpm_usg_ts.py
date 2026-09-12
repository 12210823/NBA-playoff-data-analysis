import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import statsmodels.api as sm
from sklearn.preprocessing import StandardScaler

# 1. 数据准备
playoffStats = pd.read_csv('data/raw/playoffStats.csv')
data = playoffStats[
    (playoffStats['season'] >= 1980) & 
    (playoffStats['mp_per_g'] > 3) & 
    (playoffStats['g'] > 2)
][['bpm', 'usg_pct', 'ts_pct']].dropna()
data[["usg_pct", "ts_pct", "bpm"]].to_csv('data/processed/bpm_usg_ts_data.csv', index=False)

# 2. 标准化数据（可选，改善数值稳定性）
scaler = StandardScaler()
data_scaled = pd.DataFrame(scaler.fit_transform(data), columns=data.columns)

# 3. 最小二乘法拟合平面（多元线性回归）
X = data[['usg_pct', 'ts_pct']]  # 自变量
X = sm.add_constant(X)            # 添加截距项
y = data['bpm']                   # 因变量
model = sm.OLS(y, X).fit()        # 普通最小二乘拟合

# 打印回归结果
print(model.summary())

# 4. 生成预测网格
usg_grid = np.linspace(data['usg_pct'].min(), data['usg_pct'].max(), 20)
ts_grid = np.linspace(data['ts_pct'].min(), data['ts_pct'].max(), 20)
usg_mesh, ts_mesh = np.meshgrid(usg_grid, ts_grid)
bpm_pred = model.params['const'] + model.params['usg_pct']*usg_mesh + model.params['ts_pct']*ts_mesh

# 5. 绘制3D图形
fig = plt.figure(figsize=(12, 8))
ax = fig.add_subplot(111, projection='3d')

# 绘制原始数据点
ax.scatter(
    data['usg_pct'], data['ts_pct'], data['bpm'],
    c='blue', alpha=0.5, label='Actual Data'
)

# 绘制回归平面
ax.plot_surface(
    usg_mesh, ts_mesh, bpm_pred,
    color='red', alpha=0.3, label='Regression Plane'
)

# 标注
ax.set_xlabel('USG%', fontsize=12)
ax.set_ylabel('TS%', fontsize=12)
ax.set_zlabel('BPM', fontsize=12)
ax.set_title('3D Least Squares Fit: BPM = f(USG%, TS%)', fontsize=14)
ax.legend()

# 调整视角
ax.view_init(elev=20, azim=45)  # 仰角20度，方位角45度

plt.tight_layout()
plt.show()