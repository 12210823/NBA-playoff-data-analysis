import pandas as pd
from sklearn.model_selection import KFold
from sklearn.ensemble import VotingRegressor
from sklearn.linear_model import Ridge, Lasso
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import r2_score, mean_squared_error
import numpy as np
import matplotlib.pyplot as plt

# 1. 读取数据
data = pd.read_csv('data/raw/playoffStats.csv').dropna(subset=['bpm','usg_pct','fg_pct','fg3_pct','ft_pct','ast_pct','tov_pct','orb_pct','drb_pct','blk_pct','stl_pct','pf_per_g'])

# 2. 选择特征和目标变量
X = data[['usg_pct']]
y = data['bpm']

# 不使用RF的多样化基学习器
base_estimators = [
    ('ridge', Ridge(alpha=0.1)),  # 正则化线性模型
    ('lasso', Lasso(alpha=0.01)), # 特征选择线性模型
    ('svr_linear', SVR(C=1.0, kernel='linear')),  # 线性核SVR
    ('svr_rbf', SVR(C=1.0, kernel='rbf', gamma='scale')),  # 非线性核SVR
    ('knn', KNeighborsRegressor(n_neighbors=8, weights='distance')),  # 距离加权KNN
    ('dt', DecisionTreeRegressor(max_depth=6, min_samples_split=15, random_state=42))  # 保守的决策树
]

# 创建软投票回归器
voting_regressor = VotingRegressor(estimators=base_estimators)

# 5折交叉验证
kf = KFold(n_splits=5, shuffle=True, random_state=42)
r2_list = []
mse_list = []
mbe_list = []

print("开始软投票回归器性能测试（无RF版本）...")
print("=" * 60)

for fold, (train_index, test_index) in enumerate(kf.split(X), 1):
    X_train, X_test = X.iloc[train_index], X.iloc[test_index]
    y_train, y_test = y.iloc[train_index], y.iloc[test_index]
    
    voting_regressor.fit(X_train, y_train)
    y_pred = voting_regressor.predict(X_test)
    
    # 计算三个评估指标
    r2 = r2_score(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    mbe = np.mean(y_pred - y_test)  # MBE
    
    r2_list.append(r2)
    mse_list.append(mse)
    mbe_list.append(mbe)
    
    print(f"Fold {fold}:")
    print(f"  R²  = {r2:.4f}, R = {np.sqrt(max(r2, 0)):.4f}")
    print(f"  MSE = {mse:.4f}, RMSE = {np.sqrt(mse):.4f}")
    print(f"  MBE = {mbe:.4f}")
    print("-" * 40)

# 计算平均性能
avg_r2 = np.mean(r2_list)
avg_mse = np.mean(mse_list)
avg_mbe = np.mean(mbe_list)
avg_rmse = np.sqrt(avg_mse)

print("=" * 60)
print("软投票回归器 - 5折交叉验证平均性能:")
print("=" * 60)
print(f"平均 R²    = {avg_r2:.4f}")
print(f"平均 R     = {np.sqrt(max(avg_r2, 0)):.4f}")
print(f"平均 MSE   = {avg_mse:.4f}")
print(f"平均 RMSE  = {avg_rmse:.4f}")
print(f"平均 MBE   = {avg_mbe:.4f}")

# 输出每个fold的详细结果
print("\n各折详细结果:")
print("Fold\tR²\t\tMSE\t\tMBE")
for i, (r2, mse, mbe) in enumerate(zip(r2_list, mse_list, mbe_list), 1):
    print(f"{i}\t{r2:.4f}\t{mse:.4f}\t{mbe:.4f}")

# 绘制结果图（使用最后一折的数据）
plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_pred, alpha=0.6, s=50)
plt.xlabel("True BPM")
plt.ylabel("Predicted BPM")
plt.title(f"软投票回归器\n平均 R² = {avg_r2:.4f}, 平均 RMSE = {avg_rmse:.4f}")

# 绘制对角线
max_val = max(max(y_test), max(y_pred))
min_val = min(min(y_test), min(y_pred))
plt.plot([min_val, max_val], [min_val, max_val], linestyle='--', color='red', linewidth=2)

# 添加评估指标文本
plt.text(0.05, 0.95, f'R² = {avg_r2:.4f}\nRMSE = {avg_rmse:.4f}\nMBE = {avg_mbe:.4f}', 
         transform=plt.gca().transAxes, fontsize=10,
         verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

plt.tight_layout()
plt.show()

# MBE解释
if abs(avg_mbe) < 0.1:
    mbe_interpretation = "模型偏差很小，预测基本无偏"
elif avg_mbe > 0:
    mbe_interpretation = f"模型有高估倾向，平均高估 {avg_mbe:.3f} 个单位"
else:
    mbe_interpretation = f"模型有低估倾向，平均低估 {abs(avg_mbe):.3f} 个单位"

print(f"\nMBE分析: {mbe_interpretation}")