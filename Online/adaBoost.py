from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt

# 1. 生成二分类数据
X, y = make_classification(n_samples=1000, n_features=10, n_informative=5,
                           n_redundant=0, n_clusters_per_class=1, random_state=42)

# 2. 拆分训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. 创建 AdaBoost 模型，使用浅层决策树作为基学习器
base_estimator = DecisionTreeClassifier(max_depth=1)  # 决策树桩
adaboost = AdaBoostClassifier(estimator=base_estimator,
                              n_estimators=50,  # 弱分类器个数
                              learning_rate=1.0,
                              random_state=42)

# 4. 模型训练
adaboost.fit(X_train, y_train)

# 5. 模型预测与评估
y_pred = adaboost.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

# 6. 可视化特征重要性
importances = adaboost.feature_importances_
plt.bar(range(len(importances)), importances)
plt.xlabel("Feature Index")
plt.ylabel("Importance")
plt.title("Feature Importances in AdaBoost")
plt.show()
