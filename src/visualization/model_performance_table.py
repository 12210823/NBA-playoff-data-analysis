import pandas as pd
from tabulate import tabulate
import matplotlib.pyplot as plt

# Data obtained from the Excel spreadsheet
data = {
    'Number of Features': list(range(1, 14)),
    'XGBoost': [-0.0031, 0.0725, 0.4561, 0.5189, 0.5311, 0.6217, 0.6785, 0.6937, 0.7092, 0.735, 0.8024, 0.809, 0.9],
    'Random Forest': [-0.0044, 0.0728, 0.4325, 0.4828, 0.5007, 0.5789, 0.6203, 0.627, 0.6361, 0.6467, 0.6945, 0.7024, 0.7622],
    'AdaBoost': [-0.043, 0.0696, 0.435, 0.4854, 0.4936, 0.5573, 0.6006, 0.6147, 0.6364, 0.6435, 0.6848, 0.6895, 0.7512]
}

# Create the DataFrame
df = pd.DataFrame(data)

# Print the table vertically
print("=== Model Performance with Incremental Features ===")
print(tabulate(df, headers='keys', tablefmt='grid', showindex=False, floatfmt=".4f"))

# Styled version - add formatting
print("\n" + "="*60)
print("MODEL PERFORMANCE COMPARISON (R² SCORES)")
print("="*60)

print("\nNumber of Features |   XGBoost   | Random Forest |   AdaBoost  ")
print("------------------|-------------|---------------|-------------")

for i in range(13):
    features = df['Number of Features'][i]
    xgb = df['XGBoost'][i]
    rf = df['Random Forest'][i]
    ada = df['AdaBoost'][i]
    
    print(f"{features:^17} | {xgb:^10.4f} | {rf:^13.4f} | {ada:^10.4f}")

print("\n" + "="*60)

# Find the best model for each feature count
print("\n=== Best Model for Each Feature Count ===")
best_models = []
for i in range(13):
    features = df['Number of Features'][i]
    scores = {
        'XGBoost': df['XGBoost'][i],
        'Random Forest': df['Random Forest'][i],
        'AdaBoost': df['AdaBoost'][i]
    }
    best_model = max(scores.items(), key=lambda x: x[1])
    best_models.append((features, best_model[0], best_model[1]))

print("Features | Best Model      | R² Score")
print("---------|-----------------|----------")
for features, model, score in best_models:
    print(f"{features:^8} | {model:<15} | {score:.4f}")

# Analyze performance improvements
print("\n=== Performance Improvement Analysis ===")
print("From 1 to 13 features:")
for model in ['XGBoost', 'Random Forest', 'AdaBoost']:
    improvement = df[model].iloc[-1] - df[model].iloc[0]
    print(f"{model}: {improvement:+.4f} improvement")

# Create a Markdown table (suitable for copying into a document)
print("\n=== Markdown Format Table ===")
print("| Number of Features | XGBoost | Random Forest | AdaBoost |")
print("|-------------------|---------|---------------|----------|")
for i in range(13):
    features = df['Number of Features'][i]
    xgb = df['XGBoost'][i]
    rf = df['Random Forest'][i]
    ada = df['AdaBoost'][i]
    print(f"| {features:^18} | {xgb:^7.4f} | {rf:^13.4f} | {ada:^8.4f} |")

# ==============================
# Save the DataFrame as a PNG image
# ==============================
fig, ax = plt.subplots(figsize=(6, 12))
ax.axis('off')  # Remove the axes

table = ax.table(
    cellText=df.values,
    colLabels=df.columns,
    cellLoc='center',
    loc='center'
)

# Style the table
table.auto_set_font_size(False)
table.set_fontsize(10)
table.scale(1.2, 2)

plt.savefig("outputs/figures/model_performance.png", bbox_inches='tight', dpi=300)
plt.close()

print("\n✅ Table saved as outputs/figures/model_performance.png")
