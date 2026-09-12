# Step 1: 导入必要库
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.compose import make_column_transformer
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBRegressor
from mpl_toolkits.mplot3d import Axes3D
# Step 1: 读取数据并筛选有效数据
features = [
    'pos', 'usg_pct', 'fg_pct', 'fg3_pct', 'ft_pct',
    'ast_pct', 'tov_pct', 'orb_pct', 'drb_pct',
    'blk_pct', 'stl_pct', 'pf_per_g', 'ts_pct'
]
# 读取数据
playoffStats = pd.read_csv('data/raw/playoffStats.csv')
# 筛选季后赛数据：1980 年后，场均出场 > 3 分钟，出战场数 > 2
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
y = playoffStats['bpm']

# Step 3: 创建编码器与 ColumnTransformer，对 pos 进行 OneHot 编码
ohe = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
ct = make_column_transformer(
    (ohe, ['pos']),         # 仅对 'pos' 编码
    remainder='passthrough'  # 其余列保持原样
)

# Step 5: 构建参数网格
n_estimators_list = [1000,1100,1200]
subsample_list = [0.4, 0.6, 0.8, 1.0]

# Step 6: 遍历参数组合并评估
results = []
for n in n_estimators_list:
    for s in subsample_list:
        model = XGBRegressor(
            n_estimators=n,
            max_depth=4,
            learning_rate=0.02,
            subsample=s,
            colsample_bytree=0.8,
            random_state=42,
            verbosity=0
        )
        pipeline = make_pipeline(ct, model)
        score = cross_val_score(pipeline, X, y, cv=5, scoring='r2').mean()
        results.append((n, s, score))

# Step 7: 结果整理为 DataFrame
results_df = pd.DataFrame(results, columns=['n_estimators', 'subsample', 'r2'])

# Step 8: 三维图可视化
fig = plt.figure(figsize=(10, 7))
ax = fig.add_subplot(111, projection='3d')
ax.plot_trisurf(results_df['n_estimators'], results_df['subsample'], results_df['r2'], cmap='viridis', edgecolor='none')
ax.set_xlabel('n_estimators')
ax.set_ylabel('subsample')
ax.set_zlabel('R² Score')
ax.set_title('XGBoost R² Score\nvs. n_estimators & subsample')
plt.tight_layout()
plt.show()

# Step 9: 输出最优参数组合对应的 R²
best_row = results_df.loc[results_df['r2'].idxmax()]
print("最优参数组合：")
print(f"n_estimators = {int(best_row['n_estimators'])}, subsample = {best_row['subsample']}")
print(f"对应的交叉验证 R² 平均值为：{best_row['r2']:.5f}")


# Step 10: 训练最佳模型以获取特征重要性
best_model = XGBRegressor(
    n_estimators=int(best_row['n_estimators']),
    max_depth=4,
    learning_rate=0.02,
    subsample=best_row['subsample'],
    colsample_bytree=0.8,
    random_state=42,
    verbosity=0
)
best_pipeline = make_pipeline(ct, best_model)
best_pipeline.fit(X, y)

# 获取特征名（注意：ColumnTransformer 会展开 OneHot 编码）
feature_names = best_pipeline.named_steps['columntransformer'].get_feature_names_out(features)

# 获取特征重要性
importances = best_pipeline.named_steps['xgbregressor'].feature_importances_

# 整理为 DataFrame
feature_importance_df = pd.DataFrame({
    'Feature': feature_names,
    'Importance': importances
}).sort_values(by='Importance', ascending=False)

print("\nFeature Importances:")
print(feature_importance_df)

# 可视化特征重要性
plt.figure(figsize=(10, 6))
plt.barh(feature_importance_df['Feature'], feature_importance_df['Importance'])
plt.xlabel("Importance")
plt.title("Feature Importances")
plt.gca().invert_yaxis()
plt.tight_layout()
plt.show()
