import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt
import numpy as np

# 读取数据
df = pd.read_csv("data/processed/bpm_usg_data.csv")

# 特征和目标
X = df[['usg_pct']]
y = df['bpm']

# 划分训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 参数范围（alpha 是正则化强度）
param_grid = {
    'alpha': np.logspace(-3, 3, 20)  # 从 0.001 到 1000 共 20 个点，通常对数尺度更合理
}

# 网格搜索交叉验证
grid_search = GridSearchCV(
    Ridge(),
    param_grid,
    cv=5,               # 5折交叉验证
    scoring='r2',       # 评价指标用 R²
    n_jobs=-1,          # 并行计算
    verbose=1
)

# 拟合模型
grid_search.fit(X_train, y_train)

# 最佳模型
best_model = grid_search.best_estimator_
print("Best alpha:", grid_search.best_params_['alpha'])

# 在测试集上预测
y_pred = best_model.predict(X_test)

# 评估
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print(f"MSE: {mse:.2f}")
print(f"R²: {r2:.3f}")

# 可视化
plt.figure(figsize=(8, 6))
plt.scatter(X_test, y_test, color='lightgray', label='True BPM', alpha=0.6)
plt.plot(X_test, y_pred, color='red', linewidth=2, label='Best Ridge Prediction')
plt.xlabel('USG%')
plt.ylabel('BPM')
plt.title(f'Ridge Regression (Best α = {grid_search.best_params_["alpha"]:.4f})')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
