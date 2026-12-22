import matplotlib.pyplot as plt
import numpy as np

# Data
features = ['pos', 'usg_pct', 'fg_per_g', 'fg3_per_g', 'ft_per_g', 
           'ast_pct', 'tov_pct', 'orb_per_g', 'drb_per_g', 'blk_per_g', 
           'stl_pct', 'pf_per_g', 'ts_pct']

rf_scores = [-0.0037, -0.1743, 0.3753, 0.4527, 0.4702, 0.5727, 0.6235, 0.6379, 0.6584, 0.6728, 0.7234, 0.7217, 0.7874]

adaboost_scores = [-0.043,	0.0696,	0.435,	0.4854,	0.4936,	0.5573,	0.6006,	0.6147,	0.6364,	0.6435,	0.6848,	0.6895,	0.7512
]

xgboost_scores = [-0.0031,	0.0725,	0.4561,	0.5189,	0.5311,	0.6217,	0.6785,	0.6937,	0.7092,	0.735,	0.8024,	0.809,	0.9
]

# Create the chart
plt.figure(figsize=(14, 8))

# Plot the three lines
plt.plot(range(len(features)), rf_scores, 'o-', linewidth=3, markersize=8, 
         label='Random Forest', color='blue', alpha=0.8)

plt.plot(range(len(features)), adaboost_scores, 's-', linewidth=3, markersize=8, 
         label='AdaBoost', color='green', alpha=0.8)

plt.plot(range(len(features)), xgboost_scores, '^-', linewidth=3, markersize=8, 
         label='XGBoost', color='red', alpha=0.8)

# Set the chart title and labels
plt.title('Model Performance (R²) with Incremental Features', fontsize=16, fontweight='bold', pad=20)
plt.xlabel('Number of Features', fontsize=12)
plt.ylabel('R² Score', fontsize=12)

# Set the x-axis ticks
plt.xticks(range(len(features)), features, rotation=45, ha='right')

# Add the grid
plt.grid(True, alpha=0.3, linestyle='--')

# Add the legend
plt.legend(loc='lower right', fontsize=12)

# Add value labels (key points only)
for i, (rf, ada, xgb) in enumerate(zip(rf_scores, adaboost_scores, xgboost_scores)):
    if i in [0, 6, 12]:  # Label the first, middle, and last points
        plt.annotate(f'{rf:.3f}', (i, rf), textcoords="offset points", 
                    xytext=(0,10), ha='center', fontsize=8, color='blue')
        plt.annotate(f'{ada:.3f}', (i, ada), textcoords="offset points", 
                    xytext=(0,-15), ha='center', fontsize=8, color='green')
        plt.annotate(f'{xgb:.3f}', (i, xgb), textcoords="offset points", 
                    xytext=(0,10), ha='center', fontsize=8, color='red')

# Add the horizontal reference line
plt.axhline(y=0, color='black', linestyle='-', alpha=0.3, linewidth=1)

# Adjust the layout
plt.tight_layout()

# Save the image
plt.savefig('outputs/figures/model_comparison_line_chart.png', dpi=300, bbox_inches='tight')
plt.savefig('outputs/figures/model_comparison_line_chart.pdf', bbox_inches='tight')

# Display the chart
plt.show()

# Additional chart: compare performance improvements
plt.figure(figsize=(12, 6))

# Calculate performance improvement relative to the first feature
rf_improvement = [score - rf_scores[0] for score in rf_scores]
ada_improvement = [score - adaboost_scores[0] for score in adaboost_scores]
xgb_improvement = [score - xgboost_scores[0] for score in xgboost_scores]

plt.plot(range(len(features)), rf_improvement, 'o-', linewidth=2, label='Random Forest Improvement', color='blue')
plt.plot(range(len(features)), ada_improvement, 's-', linewidth=2, label='AdaBoost Improvement', color='green')
plt.plot(range(len(features)), xgb_improvement, '^-', linewidth=2, label='XGBoost Improvement', color='red')

plt.title('Performance Improvement from Baseline (First Feature)', fontsize=14, fontweight='bold')
plt.xlabel('Number of Features')
plt.ylabel('R² Improvement')
plt.xticks(range(len(features)), features, rotation=45, ha='right')
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig('outputs/figures/performance_improvement.png', dpi=300, bbox_inches='tight')
plt.show()

# Output the best performance
print("=== Best Performance Summary ===")
print(f"Random Forest - Best R²: {max(rf_scores):.4f} (with {features[rf_scores.index(max(rf_scores))]})")
print(f"AdaBoost - Best R²: {max(adaboost_scores):.4f} (with {features[adaboost_scores.index(max(adaboost_scores))]})")
print(f"XGBoost - Best R²: {max(xgboost_scores):.4f} (with {features[xgboost_scores.index(max(xgboost_scores))]})")

print(f"\n=== Final Performance with All Features ===")
print(f"Random Forest: {rf_scores[-1]:.4f}")
print(f"AdaBoost: {adaboost_scores[-1]:.4f}")
print(f"XGBoost: {xgboost_scores[-1]:.4f}")