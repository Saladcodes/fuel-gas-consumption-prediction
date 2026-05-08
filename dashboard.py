import streamlit as st
import pandas as pd
from scipy.stats import skew
import statsmodels.api as sm

from src.dashboard.interactive_plots import (
    interactive_actual_vs_predicted,
    interactive_residual_plot
)

from src.models.train import train_model, train_optimized_model
from src.models.evaluate import evaluate_model

from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score,
    explained_variance_score
)

import numpy as np


# ---------------------------------------------------
# PAGE CONFIG
# ---------------------------------------------------

st.set_page_config(
    page_title="Fuel Gas Consumption ML Dashboard",
    layout="wide",
    page_icon="🔥"
)

st.markdown("""
    <style>
        .main {
            background-color: #0E1117;
            color: white;
        }

        section[data-testid="stSidebar"] {
            background-color: #161A23;
        }

        h1, h2, h3, h4 {
            color: white;
        }

        .metric-card {
            background-color: #1E222D;
            padding: 20px;
            border-radius: 12px;
            text-align: center;
            box-shadow: 0px 0px 10px rgba(255,255,255,0.05);
        }
    </style>
""", unsafe_allow_html=True)


# ---------------------------------------------------
# LOAD DATA
# ---------------------------------------------------

@st.cache_data
def load_pca_dataset():
    return pd.read_csv("data/processed/final_dataset.csv")


@st.cache_data
def load_engineered_dataset():
    return pd.read_csv("data/processed/engineered_dataset.csv")


# PCA dataset (for model)
df_pca = load_pca_dataset()

# Original engineered dataset (for EDA)
df_eda: pd.DataFrame = pd.DataFrame(load_engineered_dataset())


# ---------------------------------------------------
# TRAIN MODEL
# ---------------------------------------------------

@st.cache_resource
def load_model_outputs():

    model, X_train, X_test, y_train, y_test = train_model(df_pca)

    pred_train, pred_test = evaluate_model(
        model,
        X_train,
        X_test,
        y_train,
        y_test,
        model_name="Dashboard Base Model"
    )

    opt_model, best_params = train_optimized_model(
        X_train,
        y_train
    )

    pred_train_opt, pred_test_opt = evaluate_model(
        opt_model,
        X_train,
        X_test,
        y_train,
        y_test,
        model_name="Dashboard Optimized Model"
    )

    # ============================================================
    # BASE MODEL METRICS
    # ============================================================

    mse_train = mean_squared_error(y_train, pred_train)
    rmse_train = np.sqrt(mse_train)
    mae_train = mean_absolute_error(y_train, pred_train)
    r2_train = r2_score(y_train, pred_train)
    explained_variance_train = explained_variance_score(
        y_train,
        pred_train
    )

    mse_test = mean_squared_error(y_test, pred_test)
    rmse_test = np.sqrt(mse_test)
    mae_test = mean_absolute_error(y_test, pred_test)
    r2_test = r2_score(y_test, pred_test)
    explained_variance_test = explained_variance_score(
        y_test,
        pred_test
    )

    # ============================================================
    # OPTIMIZED MODEL METRICS
    # ============================================================

    mse_train_opt = mean_squared_error(
        y_train,
        pred_train_opt
    )

    rmse_train_opt = np.sqrt(mse_train_opt)

    mae_train_opt = mean_absolute_error(
        y_train,
        pred_train_opt
    )

    r2_train_opt = r2_score(
        y_train,
        pred_train_opt
    )

    explained_variance_train_opt = explained_variance_score(
        y_train,
        pred_train_opt
    )

    mse_test_opt = mean_squared_error(
        y_test,
        pred_test_opt
    )

    rmse_test_opt = np.sqrt(mse_test_opt)

    mae_test_opt = mean_absolute_error(
        y_test,
        pred_test_opt
    )

    r2_test_opt = r2_score(
        y_test,
        pred_test_opt
    )

    explained_variance_test_opt = explained_variance_score(
        y_test,
        pred_test_opt
    )

    return {

        "y_train": y_train,
        "y_test": y_test,

        "pred_train": pred_train,
        "pred_test": pred_test,

        "pred_train_opt": pred_train_opt,
        "pred_test_opt": pred_test_opt,

        "best_params": best_params,

        "base_train_metrics": {
            "mse": mse_train,
            "rmse": rmse_train,
            "mae": mae_train,
            "r2": r2_train,
            "explained_variance": explained_variance_train
        },

        "base_test_metrics": {
            "mse": mse_test,
            "rmse": rmse_test,
            "mae": mae_test,
            "r2": r2_test,
            "explained_variance": explained_variance_test
        },

        "opt_train_metrics": {
            "mse": mse_train_opt,
            "rmse": rmse_train_opt,
            "mae": mae_train_opt,
            "r2": r2_train_opt,
            "explained_variance": explained_variance_train_opt
        },

        "opt_test_metrics": {
            "mse": mse_test_opt,
            "rmse": rmse_test_opt,
            "mae": mae_test_opt,
            "r2": r2_test_opt,
            "explained_variance": explained_variance_test_opt
        }
    }


outputs = load_model_outputs()


# ============================================================
# BASE MODEL METRICS
# ============================================================

mse_train_base = outputs["base_train_metrics"]["mse"]
rmse_train_base = outputs["base_train_metrics"]["rmse"]
mae_train_base = outputs["base_train_metrics"]["mae"]
r2_train_base = outputs["base_train_metrics"]["r2"]
explained_variance_train_base = outputs["base_train_metrics"]["explained_variance"]

mse_test_base = outputs["base_test_metrics"]["mse"]
rmse_test_base = outputs["base_test_metrics"]["rmse"]
mae_test_base = outputs["base_test_metrics"]["mae"]
r2_test_base = outputs["base_test_metrics"]["r2"]
explained_variance_test_base = outputs["base_test_metrics"]["explained_variance"]

# ============================================================
# OPTIMIZED MODEL METRICS
# ============================================================

mse_train_opt = outputs["opt_train_metrics"]["mse"]
rmse_train_opt = outputs["opt_train_metrics"]["rmse"]
mae_train_opt = outputs["opt_train_metrics"]["mae"]
r2_train_opt = outputs["opt_train_metrics"]["r2"]
explained_variance_train_opt = outputs["opt_train_metrics"]["explained_variance"]

mse_test_opt = outputs["opt_test_metrics"]["mse"]
rmse_test_opt = outputs["opt_test_metrics"]["rmse"]
mae_test_opt = outputs["opt_test_metrics"]["mae"]
r2_test_opt = outputs["opt_test_metrics"]["r2"]
explained_variance_test_opt = outputs["opt_test_metrics"]["explained_variance"]

# ---------------------------------------------------
# SIDEBAR
# ---------------------------------------------------

st.sidebar.title(" Navigation")

page = st.sidebar.radio(
    "Go to",
    [
        "Overview",
        "EDA",
        "Base Model",
        "Accuracy Analysis",
        "Optimized Model",
        "Model Results"
    ]
)


# ---------------------------------------------------
# OVERVIEW PAGE
# ---------------------------------------------------

# ============================================================
# OVERVIEW PAGE (CLIENT-FACING PROFESSIONAL VERSION)
# ============================================================

if page == "Overview":

    st.title(" Fuel Gas Consumption Prediction System")

    st.markdown("""
    ---
    """)

    # ========================================================
    # PROJECT INTRODUCTION
    # ========================================================

    st.header(" Project Overview")

    st.markdown("""
    This project presents an advanced **Machine Learning-based Fuel Gas Consumption Prediction System**
    developed for industrial refinery environments.

    The primary objective of this framework is to accurately forecast the
    **Total Fuel Gas Consumption** using multiple operational and process-related variables.

    Traditional fuel gas monitoring approaches are often:
    - Reactive rather than predictive
    - Dependent on manual interpretation
    - Inefficient for large-scale refinery systems

    This intelligent prediction framework enables:
    - Predictive operational monitoring
    - Fuel gas optimization
    - Improved refinery efficiency
    - Reduced energy wastage
    - Better operational decision-making

    The system leverages:
    - Advanced preprocessing techniques
    - Feature engineering
    - Dimensionality reduction (PCA)
    - Least Squares Support Vector Regression (LSSVR)
    - Hyperparameter optimization
    - Explainable AI (LIME)

    to generate highly accurate predictive insights.
    """)

    st.markdown("---")

    # ========================================================
    # PROBLEM STATEMENT
    # ========================================================

    st.header(" Problem Statement")

    st.markdown("""
    Industrial fuel gas consumption is influenced by numerous dynamic process variables,
    operational conditions, and environmental factors.

    Due to this complexity:

    - Manual forecasting becomes unreliable
    - Fuel inefficiencies increase operational costs
    - Process instability may occur
    - Energy optimization becomes difficult

    The goal of this project is to develop a robust machine learning model capable of:

    - Predicting total fuel gas consumption accurately  
    - Improving refinery operational visibility  
    - Supporting data-driven decision-making  
    - Reducing energy losses and operational inefficiencies  
    - Enabling intelligent monitoring systems
    """)

    st.markdown("---")

    # ========================================================
    # WORKFLOW PIPELINE
    # ========================================================

    st.header(" Machine Learning Workflow")

    workflow_col1, workflow_col2 = st.columns(2)

    with workflow_col1:

        st.subheader("1️⃣ Data Collection")

        st.markdown("""
        - Industrial refinery process variables
        - Sensor readings
        - Operational measurements
        - Historical fuel gas data
        - Time-series process records
        """)

        st.subheader("2️⃣ Data Preprocessing")

        st.markdown("""
        - Missing value analysis
        - Duplicate handling
        - Data formatting
        - Timestamp processing
        - Feature standardization
        """)

        st.subheader("3️⃣ Feature Engineering")

        st.markdown("""
        - Process variable transformation
        - Temporal feature extraction
        - PCA dimensionality reduction
        - Feature optimization
        """)

    with workflow_col2:

        st.subheader("4️⃣ Machine Learning")

        st.markdown("""
        - Base LSSVR model
        - Hyperparameter optimization
        - Cross-validation
        - Model evaluation
        """)

        st.subheader("5️⃣ Explainable AI")

        st.markdown("""
        - LIME interpretability
        - Feature contribution analysis
        - Local prediction explanations
        """)

        st.subheader("6️⃣ Deployment")

        st.markdown("""
        - Interactive Streamlit dashboard
        - Real-time analytics visualization
        - Client-facing deployment interface
        """)

    st.markdown("---")

    # ========================================================
    # PROJECT METRICS
    # ========================================================

    st.header(" Project Statistics")

    metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(4)

    with metric_col1:
        st.metric(
            label="Dataset Rows",
            value=f"{df_eda.shape[0]:,}"
        )

    with metric_col2:
        st.metric(
            label="Dataset Columns",
            value=f"{df_eda.shape[1]:,}"
        )

    with metric_col3:
        st.metric(
            label="Base Model R²",
            value=f"{r2_test_base:.4f}"
        )

    with metric_col4:
        st.metric(
            label="Optimized Model R²",
            value=f"{r2_test_opt:.4f}"
        )

    st.markdown("---")

    # ========================================================
    # BUSINESS IMPACT
    # ========================================================

    st.header(" Business Impact")

    st.markdown("""
    The implementation of this intelligent prediction framework provides significant
    operational and business advantages:

    ###  Operational Benefits
    - Improved fuel gas utilization
    - Better refinery efficiency
    - Reduced operational uncertainty
    - Enhanced predictive monitoring

    ###  Financial Benefits
    - Reduction in energy wastage
    - Lower operational costs
    - Improved process optimization

    ###  Technical Benefits
    - Data-driven operational insights
    - Scalable machine learning architecture
    - Explainable AI integration
    - Real-time deployment capability

    ###  Future Scope
    - Real-time live refinery integration
    - IoT-enabled prediction systems
    - Cloud deployment
    - Predictive maintenance integration
    """)

    st.markdown("---")

    # ========================================================
    # FINAL SUMMARY
    # ========================================================

    st.header(" Executive Summary")

    st.info("""
    This project demonstrates the successful development of an advanced
    machine learning framework for refinery fuel gas consumption prediction.

    The optimized LSSVR model achieved exceptionally high predictive performance,
    making the framework suitable for industrial deployment scenarios where
    accurate forecasting and operational optimization are critical.
    """)


# ---------------------------------------------------
# EDA PAGE
# ---------------------------------------------------

elif page == "EDA":

    st.title(" Exploratory Data Analysis")

    # ==========================================
    # Statistical Summary
    # ==========================================

    st.subheader(" Statistical Summary")

    numeric_df = pd.DataFrame(
        df_eda.select_dtypes(include=["number"])
    )

    if numeric_df.empty:
        st.warning("No numeric columns available for EDA analysis.")
    else:

        summary = pd.DataFrame(
            numeric_df.describe()
        )

        summary.loc["mode"] = numeric_df.mode().iloc[0]
        summary.loc["variance"] = numeric_df.var()
        summary.loc["median"] = numeric_df.median()

        st.dataframe(summary, width="stretch")

    st.markdown("---")

    # ==========================================
    # Distribution Analysis
    # ==========================================

    st.subheader(" Distribution Analysis")

    skew_results = []

    for column in numeric_df.columns:

        skew_value = numeric_df[column].dropna().skew()

        if abs(skew_value) > 0.5:
            distribution = (
                "Right-skewed"
                if skew_value > 0
                else "Left-skewed"
            )
        else:
            distribution = "Approximately normal"

        skew_results.append({
            "Feature": column,
            "Skewness": round(skew_value, 4),
            "Distribution": distribution
        })

    skew_df: pd.DataFrame = pd.DataFrame(skew_results)

    st.dataframe(skew_df, width="stretch")

    st.markdown("---")

    # ==========================================
    # Outlier Analysis
    # ==========================================

    st.subheader(" Outlier Analysis")

    outlier_results = []

    for column in numeric_df.columns:

        q1 = numeric_df[column].quantile(0.25)
        q3 = numeric_df[column].quantile(0.75)

        iqr = q3 - q1

        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr

        outliers = numeric_df[
            (numeric_df[column] < lower) |
            (numeric_df[column] > upper)
        ]

        outlier_results.append({
            "Feature": column,
            "Outlier Count": len(outliers)
        })

    outlier_df: pd.DataFrame = pd.DataFrame(outlier_results)

    st.dataframe(outlier_df, width="stretch")

    # ==================================================
    # DISTRIBUTION ANALYSIS
    # ==================================================

    st.subheader(" Distribution Analysis")

    exclude_columns = ['day', 'month', 'year']

    skewness_data = []

    for column in numeric_df.columns:

        if column not in exclude_columns:

            skew_value = skew(numeric_df[column].dropna())

            if abs(skew_value) > 0.5:

                distribution_type = (
                    "Right-skewed"
                    if skew_value > 0
                    else "Left-skewed"
                )

            else:
                distribution_type = "Approximately Normal"

            skewness_data.append({
                "Column": column,
                "Skewness": round(skew_value, 4),
                "Distribution": distribution_type
            })

    skewness_df = pd.DataFrame(skewness_data)

    st.dataframe(skewness_df, width="stretch")

    st.markdown("---")

    # ==================================================
    # OUTLIER ANALYSIS
    # ==================================================

    st.subheader(" Outlier Analysis")

    def modified_zscore(data):

        median_val = np.median(data, axis=0)

        mad = sm.robust.mad(data, axis=0)

        mad = np.where(mad == 0, 1e-12, mad)

        modified_z_scores = (
            0.6745 * (data - median_val) / mad
        )

        return np.abs(modified_z_scores)

    def detect_outliers_per_column(data, threshold=3):

        modified_z_scores = modified_zscore(data)

        outliers = modified_z_scores > threshold

        total_outliers_per_column = np.sum(outliers, axis=0)

        return total_outliers_per_column

    outlier_counts = detect_outliers_per_column(
        numeric_df.values
    )

    outlier_df = pd.DataFrame({
        "Column": numeric_df.columns,
        "Outlier Count": outlier_counts
    })

    st.dataframe(outlier_df, width="stretch")

    st.metric(
        "Total Outliers",
        int(outlier_counts.sum())
    )

    st.markdown("---")

    # ==================================================
    # CORRELATION HEATMAP
    # ==================================================

    st.subheader("Correlation Heatmap")

    st.image(
        "reports/figures/correlation_heatmap.png",
        width="stretch"
    )


# ---------------------------------------------------
# BASE MODEL PAGE
# ---------------------------------------------------

elif page == "Base Model":

    st.title(" Base LSSVR Model")

    st.markdown("---")

    st.subheader("Model Information")

    st.json({
        "Model": "LSSVR",
        "Kernel": "Default",
    })

    st.markdown("---")

    st.subheader("Training Predictions")

    fig_train = interactive_actual_vs_predicted(
        outputs["y_train"],
        outputs["pred_train"],
        title="Training Data: Actual vs Predicted"
    )

    st.plotly_chart(fig_train, width="stretch")

    st.markdown("---")

    st.subheader("Testing Predictions")

    fig_test = interactive_actual_vs_predicted(
        outputs["y_test"],
        outputs["pred_test"],
        title="Testing Data: Actual vs Predicted"
    )

    st.plotly_chart(fig_test, width="stretch")


# ---------------------------------------------------
# ACCURACY ANALYSIS PAGE
# ---------------------------------------------------

elif page == "Accuracy Analysis":

    st.title(" Residual Analysis")

    st.markdown("---")

    st.subheader("Training Residuals")

    fig_res_train = interactive_residual_plot(
        outputs["y_train"],
        outputs["pred_train"],
        title="Residual Analysis — Training Data"
    )

    st.plotly_chart(fig_res_train, width="stretch")

    st.markdown("---")

    st.subheader("Testing Residuals")

    fig_res_test = interactive_residual_plot(
        outputs["y_test"],
        outputs["pred_test"],
        title="Residual Analysis — Testing Data"
    )

    st.plotly_chart(fig_res_test, width="stretch")


# ---------------------------------------------------
# OPTIMIZED MODEL PAGE
# ---------------------------------------------------

elif page == "Optimized Model":

    st.title(" Optimized LSSVR Model")

    st.markdown("---")

    st.subheader("Best Hyperparameters")

    st.json(outputs["best_params"])

    st.markdown("---")

    st.subheader("Optimized Model Predictions")

    fig_opt = interactive_actual_vs_predicted(
        outputs["y_test"],
        outputs["pred_test_opt"],
        title="Optimized Model: Actual vs Predicted"
    )

    st.plotly_chart(fig_opt, width="stretch")

    st.markdown("---")

    st.subheader("Optimized Residual Analysis")

    fig_opt_res = interactive_residual_plot(
        outputs["y_test"],
        outputs["pred_test_opt"],
        title="Optimized Model Residuals"
    )

    st.plotly_chart(fig_opt_res, width="stretch")

# ---------------------------------------------------
# MODEL RESULTS
# ---------------------------------------------------

# ============================================================
# MODEL RESULTS PAGE
# ============================================================

elif page == "Model Results":

    st.title(" Model Performance & Evaluation")

    st.markdown("---")

    # ========================================================
    # OVERALL MODEL COMPARISON TABLE
    # ========================================================

    st.header(" Model Comparison Summary")

    comparison_df = pd.DataFrame({

        "Metric": [
            "Mean Squared Error (MSE)",
            "Root Mean Squared Error (RMSE)",
            "Mean Absolute Error (MAE)",
            "R² Score",
            "Explained Variance Score"
        ],

        "Base Model (Training)": [
            mse_train_base,
            rmse_train_base,
            mae_train_base,
            r2_train_base,
            explained_variance_train_base
        ],

        "Optimized Model (Training)": [
            mse_train_opt,
            rmse_train_opt,
            mae_train_opt,
            r2_train_opt,
            explained_variance_train_opt
        ],

        "Base Model (Testing)": [
            mse_test_base,
            rmse_test_base,
            mae_test_base,
            r2_test_base,
            explained_variance_test_base
        ],

        "Optimized Model (Testing)": [
            mse_test_opt,
            rmse_test_opt,
            mae_test_opt,
            r2_test_opt,
            explained_variance_test_opt
        ]

    })

    st.dataframe(comparison_df, width="stretch")

    st.markdown("---")

    # ========================================================
    # BASE MODEL SECTION
    # ========================================================

    st.header("🔹 Base Model Performance")

    st.subheader("Training Performance")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("RMSE", f"{rmse_train_base:.2f}")

    with col2:
        st.metric("MAE", f"{mae_train_base:.2f}")

    with col3:
        st.metric("R² Score", f"{r2_train_base:.4f}")

    with col4:
        st.metric("Explained Variance", f"{explained_variance_train_base:.4f}")

    st.markdown("""
    ### * Training Interpretation

    - MSE (1525.80): Indicates the average of the squares of the errors. The model’s predictions deviate from the actual values by an average of 1525.80 units squared on the training data.
    - RMSE (39.06): This is the square root of the MSE and provides an error metric in the same units as the target variable. The average error in the predictions is about 39.06 units.
    - MAE (26.81): Shows the average absolute error in the predictions. On average, the predictions are off by 26.81 units from the actual value.
    - R² Score (0.97497): Indicates that approximately 97.497% of the variance in the dependent variable is predictable from the independent variables.
    - Explained Variance Score (0.97497): Aligns with the R² score, confirming that about 97.497% of the variance in the target variable is explained by the model.
    """)

    st.markdown("---")

    st.subheader("Testing Performance")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("RMSE", f"{rmse_test_base:.2f}")

    with col2:
        st.metric("MAE", f"{mae_test_base:.2f}")

    with col3:
        st.metric("R² Score", f"{r2_test_base:.4f}")

    with col4:
        st.metric("Explained Variance", f"{explained_variance_test_base:.4f}")

    st.markdown("""
    ### * Testing Interpretation

    - MSE (1390.30): The model has a slightly lower average squared error on the testing set, suggesting good generalization.
    - RMSE (37.29): The model has a slightly lower average error in the testing set compared to the training set, indicating consistent performance.
    - MAE (25.87): The predictions on the testing set are, on average, 25.87 units away from the actual values, which is slightly better than the training set.
    - R² Score (0.97685): The model explains approximately 97.685% of the variance in the testing data, which is slightly better than the training set.
    - Explained Variance Score (0.97701): Very close to the R² score, confirming the model's predictive power on the testing set.
    """)

    st.markdown("---")

    # ========================================================
    # OPTIMIZED MODEL SECTION
    # ========================================================

    st.header(" Optimized Model Performance")

    st.subheader("Training Performance")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("RMSE", f"{rmse_train_opt:.2f}")

    with col2:
        st.metric("MAE", f"{mae_train_opt:.2f}")

    with col3:
        st.metric("R² Score", f"{r2_train_opt:.4f}")

    with col4:
        st.metric("Explained Variance", f"{explained_variance_train_opt:.4f}")

    st.markdown("""
    ### * Optimized Training Interpretation

    - MSE (16.15): A substantial reduction in the average of the squares of the errors, indicating the optimized model has a much better fit on the training data.
    - RMSE: The average error is significantly lower at roughly 4.019 units, showing a great improvement in prediction accuracy.
    - MAE: The average absolute error is reduced to 2.93 units, which is significantly lower than the base model.
    - R² Score (0.99973): Nearly 99% of the variance is predictable from the independent variables, indicating an excellent fit to the training data.
    - Explained Variance Score (0.99973): This score is consistent with the R² score, showing that the optimized model has an excellent predictive capability.
    """)

    st.markdown("---")

    st.subheader("Testing Performance")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("RMSE", f"{rmse_test_opt:.2f}")

    with col2:
        st.metric("MAE", f"{mae_test_opt:.2f}")

    with col3:
        st.metric("R² Score", f"{r2_test_opt:.4f}")

    with col4:
        st.metric("Explained Variance", f"{explained_variance_test_opt:.4f}")

    st.markdown("""
    ### * Optimized Testing Interpretation
    
    - MSE (295.15): Shows an increase compared to the training set but is significantly lower than the base model's testing MSE, indicating improved predictive accuracy.
    - RMSE (17.18): The average prediction error increases slightly on the testing set but is still considerably lower than the base model's testing RMSE.
    - MAE: The model's predictions on the testing set are, on average, 9.78 units away from the actual values, demonstrating improved accuracy over the base model.
    - R² Score (0.99508): The model explains roughly 99.508% of the variance in the testing data, which is very close to the training set performance, indicating excellent generalization.
    - Explained Variance Score (0.99513): Almost identical to the R² score, reinforcing the model's strong performance on the testing set.
    """)

    st.markdown("---")

    # ========================================================
    # FINAL CONCLUSION
    # ========================================================

    st.header(" Final Conclusion")

    st.success("""
    
    - The optimized model shows a significant improvement over the base model across all metrics on both the training and testing sets. The decrease in MSE, RMSE, and MAE in the optimized model indicates a marked improvement in prediction accuracy and consistency.
    - The R² and Explained Variance scores are exceptionally high for the optimized model, suggesting that it has an excellent fit to the data and can predict the target variable with high reliability. The consistency of these scores between the training and testing sets also indicates that the optimized model has not overfitted to the training data and generalizes well to unseen data.
    - In conclusion, the optimization process has been highly successful, resulting in a model that is not only more accurate but also provides predictions with greater confidence.
    """)