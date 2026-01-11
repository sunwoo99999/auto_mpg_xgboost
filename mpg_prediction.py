"""
Title: XGBoost-based Machine Learning for Vehicle Fuel Efficiency Prediction
Description:
XGBoost Gradient Boosting model for Vehicle Fuel Efficiency
Predicts vehicle MPG based on technical specifications using XGBoost
Author: Seonwoo Kang
Date: 2026-01-11
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import xgboost as xgb

# Set visualization style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)

# 1. Data Loading and Cleaning
print("1. DATA LOADING AND CLEANING")

# Load dataset
df = pd.read_csv('auto-mpg.csv')
print(f"\nDataset shape: {df.shape}")
print(f"\nFirst few rows:")
print(df.head())

# Check for missing values
print(f"\nMissing values per column:")
print(df.isnull().sum())

# Check data types
print(f"\nData types:")
print(df.dtypes)

# Handle missing values in horsepower (marked as '?')
# First, replace '?' with NaN
df['horsepower'] = pd.to_numeric(df['horsepower'], errors='coerce')

# Fill missing horsepower values with median
horsepower_median = df['horsepower'].median()
df['horsepower'].fillna(horsepower_median, inplace=True)
print(f"\nFilled {df['horsepower'].isnull().sum()} missing horsepower values with median: {horsepower_median}")

# Basic statistics
print(f"\nBasic statistics:")
print(df.describe())

# 2. Data Preparation
print("\n2. DATA PREPARATION")

# Select features for regression (excluding car_name and origin)
feature_columns = ['cylinders', 'displacement', 'horsepower', 'weight', 'acceleration', 'model year']
target_column = 'mpg'

# Prepare X (features) and y (target)
X = df[feature_columns]
y = df[target_column]

print(f"\nFeatures (X) shape: {X.shape}")
print(f"Target (y) shape: {y.shape}")

# Split data into training and testing sets (80-20 split)
# First split: 80% train+val, 20% test
X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
# Second split: 80% train, 20% validation from the temp set
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.2, random_state=42
)

print(f"\nTraining set size: {X_train.shape[0]} samples")
print(f"Validation set size: {X_val.shape[0]} samples")
print(f"Testing set size: {X_test.shape[0]} samples")

# Feature Scaling (Standardization) - XGBoost doesn't strictly require scaling but it can help
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)

print(f"\nFeature scaling completed using StandardScaler")

# 3. Model Training
print("\n3. MODEL TRAINING")

# Configure XGBoost hyperparameters
xgb_params = {
    'n_estimators': 1000,
    'learning_rate': 0.05,
    'max_depth': 5,
    'min_child_weight': 1,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'gamma': 0,
    'reg_alpha': 0,
    'reg_lambda': 1,
    'random_state': 42,
    'objective': 'reg:squarederror',
    'n_jobs': -1,
    'early_stopping_rounds': 50
}

# Train XGBoost Regression model with early stopping
model = xgb.XGBRegressor(**xgb_params)

# Fit with early stopping
model.fit(
    X_train_scaled, y_train,
    eval_set=[(X_train_scaled, y_train), (X_val_scaled, y_val)],
    verbose=False
)

# Get best iteration
best_iteration = model.best_iteration if hasattr(model, 'best_iteration') and model.best_iteration is not None else model.n_estimators
print(f"\nXGBoost model trained successfully!")
print(f"Best iteration: {best_iteration}")
print(f"Total trees built: {model.n_estimators}")
print(f"Early stopping triggered: {'Yes' if best_iteration < model.n_estimators else 'No'}")

# Get feature importance
feature_importance = model.feature_importances_
print(f"\nFeature Importance (XGBoost):")
for feature, importance in zip(feature_columns, feature_importance):
    print(f"  {feature:20s}: {importance:10.4f}")

# 4. Model Evaluation
print("\n4. MODEL EVALUATION")

# Make predictions
y_train_pred = model.predict(X_train_scaled)
y_val_pred = model.predict(X_val_scaled)
y_test_pred = model.predict(X_test_scaled)

# Calculate R-squared
r2_train = r2_score(y_train, y_train_pred)
r2_val = r2_score(y_val, y_val_pred)
r2_test = r2_score(y_test, y_test_pred)

# Calculate RMSE
rmse_train = np.sqrt(mean_squared_error(y_train, y_train_pred))
rmse_val = np.sqrt(mean_squared_error(y_val, y_val_pred))
rmse_test = np.sqrt(mean_squared_error(y_test, y_test_pred))

# Calculate MAE (Mean Absolute Error)
mae_train = mean_absolute_error(y_train, y_train_pred)
mae_val = mean_absolute_error(y_val, y_val_pred)
mae_test = mean_absolute_error(y_test, y_test_pred)

# Calculate MAPE (Mean Absolute Percentage Error)
mape_train = np.mean(np.abs((y_train - y_train_pred) / y_train)) * 100
mape_val = np.mean(np.abs((y_val - y_val_pred) / y_val)) * 100
mape_test = np.mean(np.abs((y_test - y_test_pred) / y_test)) * 100

# Calculate Accuracy (percentage of predictions within ±10% of actual value)
tolerance_percent = 10
accuracy_train = np.mean(np.abs((y_train - y_train_pred) / y_train) <= tolerance_percent/100) * 100
accuracy_val = np.mean(np.abs((y_val - y_val_pred) / y_val) <= tolerance_percent/100) * 100
accuracy_test = np.mean(np.abs((y_test - y_test_pred) / y_test) <= tolerance_percent/100) * 100

# Alternative: Accuracy within ±2 mpg
tolerance_mpg = 2.0
accuracy_train_mpg = np.mean(np.abs(y_train - y_train_pred) <= tolerance_mpg) * 100
accuracy_val_mpg = np.mean(np.abs(y_val - y_val_pred) <= tolerance_mpg) * 100
accuracy_test_mpg = np.mean(np.abs(y_test - y_test_pred) <= tolerance_mpg) * 100

print(f"\nTraining Set Performance:")
print(f"  R-squared: {r2_train:.4f} ({r2_train*100:.2f}% of variance explained)")
print(f"  RMSE: {rmse_train:.4f} mpg")
print(f"  MAE: {mae_train:.4f} mpg")
print(f"  MAPE: {mape_train:.2f}%")
print(f"  Accuracy (±{tolerance_percent}%): {accuracy_train:.2f}%")
print(f"  Accuracy (±{tolerance_mpg} mpg): {accuracy_train_mpg:.2f}%")

print(f"\nValidation Set Performance:")
print(f"  R-squared: {r2_val:.4f} ({r2_val*100:.2f}% of variance explained)")
print(f"  RMSE: {rmse_val:.4f} mpg")
print(f"  MAE: {mae_val:.4f} mpg")
print(f"  MAPE: {mape_val:.2f}%")
print(f"  Accuracy (±{tolerance_percent}%): {accuracy_val:.2f}%")
print(f"  Accuracy (±{tolerance_mpg} mpg): {accuracy_val_mpg:.2f}%")

print(f"\nTesting Set Performance:")
print(f"  R-squared: {r2_test:.4f} ({r2_test*100:.2f}% of variance explained)")
print(f"  RMSE: {rmse_test:.4f} mpg")
print(f"  MAE: {mae_test:.4f} mpg")
print(f"  MAPE: {mape_test:.2f}%")
print(f"  Accuracy (±{tolerance_percent}%): {accuracy_test:.2f}%")
print(f"  Accuracy (±{tolerance_mpg} mpg): {accuracy_test_mpg:.2f}%")

# 5. Visualization
print("\n5. VISUALIZATIONS")

# Create visualizations
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# 1. Actual vs Predicted (Test Set)
axes[0, 0].scatter(y_test, y_test_pred, alpha=0.6, edgecolors='k', linewidth=0.5)
axes[0, 0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 
                'r--', lw=2, label='Perfect Prediction')
axes[0, 0].set_xlabel('Actual MPG', fontsize=11)
axes[0, 0].set_ylabel('Predicted MPG', fontsize=11)
axes[0, 0].set_title(f'Actual vs Predicted MPG (Test Set)\nR² = {r2_test:.4f}, RMSE = {rmse_test:.4f}, Acc(±10%) = {accuracy_test:.1f}%', 
                     fontsize=12, fontweight='bold')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

# 2. Residuals Plot
residuals = y_test - y_test_pred
axes[0, 1].scatter(y_test_pred, residuals, alpha=0.6, edgecolors='k', linewidth=0.5)
axes[0, 1].axhline(y=0, color='r', linestyle='--', lw=2)
axes[0, 1].set_xlabel('Predicted MPG', fontsize=11)
axes[0, 1].set_ylabel('Residuals', fontsize=11)
axes[0, 1].set_title('Residual Plot', fontsize=12, fontweight='bold')
axes[0, 1].grid(True, alpha=0.3)

# 3. Feature Importance (XGBoost)
importance_df = pd.DataFrame({
    'Feature': feature_columns,
    'Importance': model.feature_importances_
}).sort_values('Importance', ascending=False)

colors = plt.cm.viridis(np.linspace(0, 1, len(importance_df)))
axes[1, 0].barh(importance_df['Feature'], importance_df['Importance'], color=colors, alpha=0.7, edgecolor='black')
axes[1, 0].set_xlabel('Importance Score', fontsize=11)
axes[1, 0].set_title('Feature Importance (XGBoost)', 
                     fontsize=12, fontweight='bold')
axes[1, 0].grid(True, alpha=0.3, axis='x')
axes[1, 0].invert_yaxis()

# 4. Distribution of Residuals
axes[1, 1].hist(residuals, bins=30, edgecolor='black', alpha=0.7, color='skyblue')
axes[1, 1].axvline(x=0, color='r', linestyle='--', lw=2, label=f'Mean: {residuals.mean():.4f}')
axes[1, 1].set_xlabel('Residuals', fontsize=11)
axes[1, 1].set_ylabel('Frequency', fontsize=11)
axes[1, 1].set_title('Distribution of Residuals', fontsize=12, fontweight='bold')
axes[1, 1].legend()
axes[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('mpg_prediction_results.png', dpi=300, bbox_inches='tight')
print(f"\nVisualizations saved as 'mpg_prediction_results.png'")

# Correlation heatmap
plt.figure(figsize=(10, 8))
correlation_matrix = df[feature_columns + [target_column]].corr()
sns.heatmap(correlation_matrix, annot=True, fmt='.2f', cmap='coolwarm', 
            center=0, square=True, linewidths=1, cbar_kws={"shrink": 0.8})
plt.title('Correlation Matrix: Features vs MPG', fontsize=14, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig('correlation_heatmap.png', dpi=300, bbox_inches='tight')
print(f"Correlation heatmap saved as 'correlation_heatmap.png'")

# 6. Summary Report
print("\n6. SUMMARY REPORT")

print(f"""
XGBoost Vehicle Fuel Efficiency Prediction Model Summary

Model Configuration:
   - Algorithm: XGBoost Gradient Boosting
   - Best Iteration: {best_iteration}
   - Learning Rate: {xgb_params['learning_rate']}
   - Max Depth: {xgb_params['max_depth']}
   - Number of Trees: {model.n_estimators}

Model Performance:
   - R-squared Test: {r2_test:.4f} - The model explains {r2_test*100:.1f}% of MPG variance
   - RMSE Test: {rmse_test:.4f} mpg - Root Mean Squared Error
   - MAE Test: {mae_test:.4f} mpg - Mean Absolute Error
   - MAPE Test: {mape_test:.2f}% - Mean Absolute Percentage Error
   - Accuracy ±10%: {accuracy_test:.2f}% - Predictions within ±10% of actual
   - Accuracy ±2 mpg: {accuracy_test_mpg:.2f}% - Predictions within ±2 mpg
   
Key Findings:
   - Most influential features by importance score:
""")

for idx, row in importance_df.head(3).iterrows():
    print(f"     {idx+1}. {row['Feature']:20s}: Importance = {row['Importance']:.4f}")

print(f"""
Dataset Information:
   - Total samples: {len(df)}
   - Training samples: {len(X_train)}
   - Validation samples: {len(X_val)}
   - Testing samples: {len(X_test)}
   - Features used: {len(feature_columns)}

Project completed successfully!
""")

plt.show()
