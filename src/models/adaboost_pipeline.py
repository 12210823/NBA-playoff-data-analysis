# -*- coding: utf-8 -*-
"""
完整AdaBoost回归实现 (兼容最新scikit-learn)
"""

# Step 1: 导入必要库
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.compose import make_column_transformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import AdaBoostRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import r2_score
from mpl_toolkits.mplot3d import Axes3D

# Step 1: 读取数据并筛选有效数据
features = [
    'pos', 'usg_pct', 'fg_pct', 'fg3_pct', 'ft_pct',
    'ast_pct', 'tov_pct', 'orb_pct', 'drb_pct',
    'blk_pct', 'stl_pct', 'pf_per_g', 'ts_pct'
]

# 读取数据（使用更高效的内存格式）
dtypes = {col: np.float32 for col in features if col != 'pos'}
dtypes['pos'] = 'category'
playoffStats = pd.read_csv('data/raw/playoffStats.csv', dtype=dtypes)

# 筛选数据
playoffStats = (
    playoffStats[
        (playoffStats['season'] >= 1980) &
        (playoffStats['mp_per_g'] > 3) &
        (playoffStats['g'] > 2)
    ][['bpm'] + features]
    .dropna()
)

# Step 2: 特征与标签划分
X = playoffStats[features]
y = playoffStats['bpm'].astype(np.float32)  # 确保数据类型一致

# Step 3: 特征工程
ct = make_column_transformer(
    (OneHotEncoder(sparse_output=False, handle_unknown='ignore'), ['pos']),
    remainder='passthrough'
)

# Step 4: 参数网格
param_grid = {
    'n_estimators': [50, 100, 150],
    'learning_rate': [0.01, 0.1, 1.0],
    'max_depth': [3, 4]
}

# Step 5: 参数搜索
results = []
for n in param_grid['n_estimators']:
    for lr in param_grid['learning_rate']:
        for depth in param_grid['max_depth']:
            # 创建基学习器
            base_est = DecisionTreeRegressor(
                max_depth=depth,
                random_state=42
            )
            
            # 兼容新旧版本的AdaBoost初始化
            try:
                model = AdaBoostRegressor(
                    estimator=base_est,  # 新版本参数名
                    n_estimators=n,
                    learning_rate=lr,
                    random_state=42
                )
            except TypeError:
                model = AdaBoostRegressor(
                    base_estimator=base_est,  # 旧版本参数名
                    n_estimators=n,
                    learning_rate=lr,
                    random_state=42
                )
            
            pipeline = make_pipeline(ct, model)
            score = cross_val_score(pipeline, X, y, cv=5, scoring='r2').mean()
            results.append((n, lr, depth, score))
            print(f"n_estimators={n}, lr={lr}, depth={depth} | R2={score:.4f}")

# Step 6: 结果分析
results_df = pd.DataFrame(results, columns=['n_estimators', 'learning_rate', 'max_depth', 'r2'])
best_params = results_df.loc[results_df['r2'].idxmax()]

# 可视化
fig = plt.figure(figsize=(12, 8))
ax = fig.add_subplot(111, projection='3d')
sc = ax.scatter(
    results_df['n_estimators'],
    results_df['learning_rate'],
    results_df['r2'],
    c=results_df['max_depth'],
    cmap='viridis',
    s=50
)
ax.set_xlabel('n_estimators')
ax.set_ylabel('learning_rate')
ax.set_zlabel('R² Score')
plt.colorbar(sc, label='Tree Depth')
plt.title('AdaBoost Hyperparameter Tuning')
plt.tight_layout()
plt.show()

# Step 7: 训练最终模型
best_base_est = DecisionTreeRegressor(
    max_depth=int(best_params['max_depth']),
    random_state=42
)

# 兼容性初始化
try:
    final_model = AdaBoostRegressor(
        estimator=best_base_est,
        n_estimators=int(best_params['n_estimators']),
        learning_rate=best_params['learning_rate'],
        random_state=42
    )
except TypeError:
    final_model = AdaBoostRegressor(
        base_estimator=best_base_est,
        n_estimators=int(best_params['n_estimators']),
        learning_rate=best_params['learning_rate'],
        random_state=42
    )

# 创建完整管道
final_pipeline = make_pipeline(ct, final_model)

# 训练验证拆分
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

# 训练模型
final_pipeline.fit(X_train, y_train)

# 评估
val_pred = final_pipeline.predict(X_val)
print(f"\n验证集R2分数: {r2_score(y_val, val_pred):.4f}")

# Step 8: 特征重要性
feature_names = final_pipeline.named_steps['columntransformer'].get_feature_names_out()
importances = final_pipeline.named_steps['adaboostregressor'].feature_importances_

# 可视化
plt.figure(figsize=(10, 6))
pd.Series(importances, index=feature_names).sort_values().plot.barh()
plt.xlabel('Importance')
plt.title('AdaBoost Feature Importances')
plt.tight_layout()
plt.show()

# 输出最佳参数
print("\n最佳参数组合:")
print(f"n_estimators: {best_params['n_estimators']}")
print(f"learning_rate: {best_params['learning_rate']}")
print(f"max_depth: {best_params['max_depth']}")
print(f"交叉验证R2: {best_params['r2']:.4f}")