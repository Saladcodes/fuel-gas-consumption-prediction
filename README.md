git remote add origin YOUR_URL# 🔥 Fuel Gas (FG) Prediction using LSSVR

---

## 1. Understanding Business Objective

### Problem Definition

We need to predict the Total fuel gas consumption based on their related parameters which are:

* Feed rate
* Feed temperature
* Feed viscosity
* Recycle gas flow rate
* Reactor Inlet Temperature (RIT)
* Reactor Outlet Temperature (ROT)

### Model Application

The Least Squares Support Vector Regression (LSSVR) model is a variant of the standard Support Vector Regression (SVR) used in machine learning for regression tasks.

It was developed to address some of the computational challenges associated with traditional SVR, especially when dealing with large datasets.

The robust LSSVR Model will be used to predict the Total Flue Gas Consumption with the best accuracy possible.

---

## 2. Data Collection

* Dataset gathered for regression analysis
* Format: CSV file

---

## 3. Data Analysis

### Data Familiarization

* Dataset inspected for structure and features

### Data Types Identification

* Majority of features are `float64`
* Timestamp column is `datetime64`

### Missing Value Check

* No missing values found

### Unique Values

* All features contain unique values
* Highest uniqueness: Total Recycle gas flow rate

### Duplicate Check

* No duplicate rows found

---

## Statistical Summary

* Wide variation observed across features
* Some columns show near-constant behavior
* Others show high variance (important for modeling)

---

## 4. Data Integrity Check

* **Rows and Columns**: 1947 rows and 47 columns
* **Missing Values**: None
* **Data Types**: Appropriate numerical types
* **Duplicate Rows**: None
* **Variance**: Significant variation in some features
* **Unique Values**: High uniqueness across dataset

---

## 5. Data Preprocessing

### Data Cleaning

* Verified no missing values

### Data Formatting

* Converted `Timestamp` to datetime format

### Feature Engineering

The required features engineered:

1. HEADER/SUM OF FH FG FLOW
2. FG MW
3. FG LHV
4. HEADER/SUM OF SH FG FLOW
5. FT-690201 Fuel Consumption (F4)
6. FT-690202 Fuel Consumption (F5)
7. FT-690203 Fuel Consumption (F6)
8. FT-690204 Fuel Consumption (F7)
9. FT-690621 Fuel Consumption (F8)
10. FT-690601 Fuel Consumption (F9)
11. FT-690602 Fuel Consumption (F10)
12. Total fuel gas consumption (Target)

---

## Timestamp Feature Extraction

Extracted:

* Day
* Month
* Year

---

## Categorical Data Handling

* No categorical variables present

---

## 6. Outlier Detection and Handling

### Variable Distribution

Distribution analyzed using skewness:

* If -0.5 < Skewness < 0.5 → Approximately normal
* If Skewness < -0.5 → Left-skewed
* If Skewness > 0.5 → Right-skewed

#### Interpretation

* Left-skewed → tail on left, bulk on right
* Right-skewed → tail on right, bulk on left

---

### Outlier Detection Method

Used **Modified Z-Score**

#### Why Modified Z-Score?

1. Less sensitive to skewness
2. Uses median instead of mean
3. Uses Median Absolute Deviation (MAD)

---

### Outlier Treatment

* Outliers are retained for initial modeling

---

## 7. Data Visualization

### Correlation Analysis

* Correlation heatmap used to analyze relationships

### Data Distribution

* Distribution plots analyzed for skewness

---

## 9. Data Preparation

### Feature Selection

* PCA used instead of manual selection

### Dataset Splitting

* Features (X) and Target (y) separated

### Feature Scaling

* StandardScaler applied

---

## 11. Dimensionality Reduction (PCA)

* Reduced dataset to 15 principal components

### Observations

* First component captures ~24% variance
* Second component captures ~18% variance
* Sufficient dimensionality reduction achieved

---

## Why Target Variable is NOT Standardized

1. Preserves real-world meaning
2. Improves interpretability
3. Keeps evaluation metrics meaningful
4. Avoids inverse transformation
5. Matches standard ML practices

### Benefits

* Direct interpretability
* Simplified evaluation
* No re-scaling needed
* Easier communication

---

## 12. Model Building — LSSVR

Implemented:

Least Squares Support Vector Regression

### Key Concepts

* Regularization parameter (C)
* Kernel functions (linear, rbf, poly, sigmoid)
* Support vectors
* Kernel matrix computation

---

## Model Insights

* Handles nonlinear relationships
* Robust against high-dimensional data
* Integrates with sklearn pipelines

---

## 13. Model Evaluation - LSSVR

### Testing Predictions

Predictions were generated on both training and testing datasets.

---

### Performance Metrics

Metrics used:

* Mean Squared Error (MSE)
* Root Mean Squared Error (RMSE)
* Mean Absolute Error (MAE)
* R² Score
* Explained Variance Score

---

## Accuracy Assessment (Training Data)

The scatter plot comparing actual vs predicted values shows:

1. Strong linear correlation
2. High predictive accuracy
3. Wide data range handled effectively
4. Presence of some outliers
5. Concentration in mid-range values
6. Homoscedastic behavior
7. Possible overfitting (training data)
8. No strong bias observed
9. Slight issues at extremes

---

## Accuracy Assessment (Test Data)

1. Good generalization
2. Consistent performance with training data
3. Strong linear relationship
4. Some outliers present
5. Stable variance across values
6. No systematic bias
7. Slight spread at higher values

---

## 14. Error Analysis

### Residual Analysis (Training Data)

* Residuals mostly centered around zero
* Slight heteroscedasticity observed
* Some outliers present
* Possible non-linearity detected
* Slight “V-shape” pattern

---

### Residual Analysis (Test Data)

* Residuals show reasonable randomness
* Slight variance increase at higher values
* Some outliers present
* No major bias observed
* Model generalizes well

---

## 15. Model Tuning - LSSVR

### Hyperparameter Optimization

GridSearchCV was used to optimize:

* C
* gamma
* kernel

---

## 16. Model Interpretability

Used LIME (Local Interpretable Model-agnostic Explanations)

### Key Insights from LIME

1. Positive contributions (green) increase prediction
2. Negative contributions (red) decrease prediction
3. PCA components influence prediction differently
4. PCA_Component_5, 3, 10 are dominant
5. PCA_Component_1 and 9 negatively influence output

---

## 17. Final Model

### Optimized Model Parameters

* C = 100
* gamma = 0.01
* kernel = rbf

---

## Model Performance Comparison

| Metric | Base Train | Optimized Train | Base Test | Optimized Test |
| ------ | ---------- | --------------- | --------- | -------------- |
| MSE    | 1525.79    | 194.30          | 1390.30   | 262.71         |
| RMSE   | 39.06      | 13.94           | 37.28     | 16.20          |
| MAE    | 26.80      | 9.92            | 25.86     | 11.54          |
| R²     | 0.974      | 0.996           | 0.976     | 0.995          |

---

## Detailed Interpretation

### Base Model

* Good performance
* Strong generalization
* Moderate error levels

### Optimized Model

* Significant improvement
* Lower error metrics
* Excellent R² scores
* Strong generalization

---

## Final Conclusion

* Optimized model outperforms base model
* High accuracy and reliability
* Suitable for deployment
* Minimal overfitting observed


---

## ▶️ How to Run

```bash
python main.py
```

---

## 🔐 Note

Dataset is not included due to confidentiality.
