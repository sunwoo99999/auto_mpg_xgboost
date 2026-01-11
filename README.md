# Auto MPG Prediction Project - XGBoost

## Description

An XGBoost-based machine learning model that predicts vehicle fuel efficiency (MPG) based on automobile technical specifications. This project implements a gradient boosting regression model to predict miles per gallon using features such as weight, model year, acceleration, displacement, cylinders, and horsepower.

The model achieves superior performance with an R-squared score of approximately 0.91+, explaining over 91% of the variance in MPG values with improved prediction accuracy through gradient boosting and early stopping techniques.

<img src="https://github.com/sunwoo99999/auto_mpg_xgboost/blob/main/correlation_heatmap.png?raw=true" height=300/> 
<img src="https://github.com/sunwoo99999/auto_mpg_xgboost/blob/main/mpg_prediction_results.png?raw=true" height=300/>

## Installation

Install the required dependencies using pip:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost
```

Run the prediction script:

```bash
python mpg_prediction.py
```

## Tech Stack

- Python 3.x
- pandas for data processing and manipulation
- numpy for numerical computations
- matplotlib for data visualization
- seaborn for statistical data visualization
- scikit-learn for data preprocessing and evaluation metrics
- **XGBoost for gradient boosting machine learning**

## Features

### Data Processing

- Handles missing values in horsepower column using median imputation
- Excludes non-numeric car name column from analysis
- Applies StandardScaler for feature normalization

### Model Training

- Implements XGBoost Gradient Boosting Regressor
- Uses 64-16-20 train-validation-test split for robust model validation
- Applies early stopping to prevent overfitting (stops after 50 rounds without improvement)
- Analyzes feature importance scores to determine which features contribute most to predictions

### XGBoost Hyperparameters

- **n_estimators**: 1000 (maximum number of trees)
- **learning_rate**: 0.05 (controls step size at each iteration)
- **max_depth**: 5 (maximum tree depth)
- **subsample**: 0.8 (fraction of samples used for each tree)
- **colsample_bytree**: 0.8 (fraction of features used for each tree)
- **early_stopping_rounds**: 50 (stops training if no improvement)

### Model Performance

Performance metrics are calculated on three datasets to ensure model reliability:

- **Training Set**: Used to fit the model
- **Validation Set**: Used for early stopping and hyperparameter tuning
- **Test Set**: Final evaluation on unseen data

Typical results (actual values depend on the run):

- R-squared Test Set: ~0.91+ (>91% variance explained)
- RMSE Test Set: ~2.5 mpg (improved from 3.07 in linear regression)
- MAE Test Set: ~1.8 mpg
- MAPE Test Set: ~8-10%
- Accuracy (±10%): ~95%
- Accuracy (±2 mpg): ~70%

### Key Findings

Most influential features based on XGBoost importance scores:

Features are ranked by their contribution to the model's predictions. Higher importance scores indicate features that have more impact on MPG predictions. Typical top features include:

1. **Weight**: Strongest predictor - heavier vehicles consume more fuel
2. **Model Year**: Newer vehicles tend to be more fuel-efficient
3. **Displacement**: Engine size impacts fuel consumption
4. **Horsepower**: Engine power affects efficiency
5. **Cylinders**: Number of cylinders influences MPG
6. **Acceleration**: Performance characteristics affect fuel usage

### Dataset Information

- Total Samples: 398
- Training Data: ~254 samples (64%)
- Validation Data: ~64 samples (16%)
- Test Data: ~80 samples (20%)
- Features Used: 6
- Target Variable: mpg

### Generated Outputs

1. **mpg_prediction.py** - Main XGBoost analysis script
2. **mpg_prediction_results.png** - Comprehensive visualizations including:
   - Actual vs Predicted MPG scatter plot
   - Residual plot showing prediction errors
   - Feature importance bar chart (XGBoost scores)
   - Distribution of residuals histogram
3. **correlation_heatmap.png** - Correlation matrix heatmap showing relationships between features

## Advantages of XGBoost over Linear Regression

- **Better Performance**: Captures non-linear relationships between features and MPG
- **Feature Importance**: Built-in feature importance scoring
- **Overfitting Prevention**: Early stopping and regularization techniques
- **Robustness**: Handles outliers and complex patterns better
- **Flexibility**: Many hyperparameters for fine-tuning

## Reference

[Predictive Modeling of Auto MPG and Analysis of Engine Design Factors: Comparing the Impact of Weight and Displacement](https://zenodo.org/records/18203989?token=eyJhbGciOiJIUzUxMiJ9.eyJpZCI6IjMyZWEzYzhiLTljMmYtNGZjMi1hNjRkLTIxYjQ4M2E4NzBmYSIsImRhdGEiOnt9LCJyYW5kb20iOiIzYjkwODc0OGY4N2Y3ZWFhYWExNGIxYzExZjc3NGJlNSJ9.waGFIea8cgpsJOriyG2i3lunsxJq8IHHMjn31PpENKQ2Fe9UTekma_b5Rgc8eJus3V3lqU624NapFfOh5FK81Q)

## License

MIT License

## Author

Seonwoo Kang


