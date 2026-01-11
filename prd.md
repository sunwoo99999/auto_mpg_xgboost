## PRD: Fuel Efficiency (mpg) Prediction Model

### 1. Overview

- Project Name: XGBoost-based Machine Learning for Vehicle Fuel Efficiency Prediction.
- Objective: To build a gradient boosting model that predicts a vehicle's fuel efficiency (mpg) based on its technical specifications using XGBoost algorithm.
- Target User: Automotive engineers, data analysts, or consumers looking for car efficiency insights.

### 2. Data Strategy

- Dataset: UCI Machine Learning Repository - Auto MPG dataset.
- Input Features (X):
- cylinders, displacement, horsepower, weight, acceleration, model_year.

- Target Variable (y):
- mpg (Miles Per Gallon).

### 3. Functional Requirements

- Data Cleaning:
- Identify and handle missing values (especially in the horsepower column).
- Filter out non-numeric columns (like car_name) for the regression calculation.

- Data Processing:
- Perform Feature Scaling (Standardization) to ensure all variables (like weight vs. cylinders) are on the same scale.
- Handle missing values appropriately for XGBoost compatibility.

- Model Training:
- Apply XGBoost Regression using the XGBoost library.
- Split the data into Training (80%) and Testing (20%) sets.
- Configure hyperparameters (learning_rate, max_depth, n_estimators, etc.)
- Use early stopping to prevent overfitting.

- Feature Importance:
- Analyze feature importance scores provided by XGBoost.
- Visualize the contribution of each feature to the model.

- Evaluation:
- Calculate R-squared to measure explanatory power.
- Calculate RMSE (Root Mean Squared Error) to measure prediction accuracy.
- Calculate MAE (Mean Absolute Error) and MAPE (Mean Absolute Percentage Error).
- Evaluate accuracy metrics (within ±10% and ±2 mpg tolerance).

### 4. Technical Stack

- Language: Python 3.x
- Libraries:
- Pandas (Data manipulation)
- Seaborn and Matplotlib (Visualization)
- Scikit-learn (Data preprocessing and evaluation metrics)
- XGBoost (Gradient Boosting Machine Learning)

---

### Metric Definition

- R-squared: This represents the scorecard of the model. It shows how well the model explains the changes in fuel efficiency.
- RMSE: This represents the margin of error. It is the average difference between the predicted mpg and the actual mpg.
- MAE: Mean Absolute Error - average absolute difference between predicted and actual values.
- MAPE: Mean Absolute Percentage Error - average percentage difference between predicted and actual values.
- Feature Importance: XGBoost's built-in metric showing which features contribute most to predictions. Higher importance scores indicate features that have more impact on the model's decisions.
- Early Stopping: Training technique that stops model training when validation performance stops improving, preventing overfitting.
