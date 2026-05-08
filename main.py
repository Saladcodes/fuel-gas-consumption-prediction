from src.data.load_data import load_data
from src.features.data_preparation import save_final_dataset

# EDA
from src.data.eda import (
    basic_data_info,
    list_features,
    data_types_info,
    missing_values_check,
    unique_values_check,
    duplicate_check,
    preview_data,
    statistical_summary
)

# Preprocessing
from src.data.preprocess import clean_data, format_data

# Feature Engineering
from src.features.feature_engineering import (
    process_timestamp,
    create_features
)

# Outlier Analysis
from src.features.outlier_detection import (
    detect_distribution,
    print_outlier_summary
)

# Visualization
from src.visualization.plots import (
    correlation_heatmap,
    plot_actual_vs_predicted,
    plot_residuals
)

# Data prep
from src.features.data_preparation import (
    split_features_target,
    scale_features,
    apply_pca,
    combine_with_target
)

# Modeling
from src.models.train import train_model, train_optimized_model
from src.models.evaluate import evaluate_model
from src.models.interpret import explain_model
from src.models.save_model import save_pipeline


def main():

    # -------------------------------
    # LOAD DATA
    # -------------------------------
    df = load_data("data/raw/FG prediction Database (synthetic).csv")

    # -------------------------------
    # EDA
    # -------------------------------
    basic_data_info(df)
    list_features(df)
    data_types_info(df)
    missing_values_check(df)
    unique_values_check(df)
    duplicate_check(df)
    preview_data(df)
    statistical_summary(df)

    # -------------------------------
    # PREPROCESSING
    # -------------------------------
    df = clean_data(df)
    df = format_data(df)

    # -------------------------------
    # FEATURE ENGINEERING
    # -------------------------------
    df = create_features(df)
    df = process_timestamp(df)

    # Save engineered dataset for dashboard EDA
    df.to_csv(
        "data/processed/engineered_dataset.csv",
        index=False
    )

    print("Saved engineered dataset.")

    # -------------------------------
    # OUTLIER ANALYSIS
    # -------------------------------
    detect_distribution(df, exclude_columns=['day', 'month', 'year'])
    print_outlier_summary(df)

    # -------------------------------
    # VISUALIZATION
    # -------------------------------
    correlation_heatmap(
        df
    )

    # -------------------------------
    # DATA PREP
    # -------------------------------
    X, y = split_features_target(df)
    X_scaled, scaler = scale_features(X)

    df_pca, pca = apply_pca(X_scaled)
    df_final = combine_with_target(df_pca, y)

    save_final_dataset(df_final)

    print("\nFinal dataset ready:", df_final.shape)
    print("\nData pipeline completed successfully!")

    print("\nFINAL DF COLUMNS:")
    print(df_final.columns.tolist())

    print("\nTARGET CHECK:")
    print(y.head())

    # -------------------------------
    # BASE MODEL
    # -------------------------------
    model, X_train, X_test, y_train, y_test = train_model(df_final)

    # Evaluate Base Model
    pred_train, pred_test = evaluate_model(
        model,
        X_train,
        X_test,
        y_train,
        y_test,
        model_name="Base Model"
    )

    # Step 11: Plots
    plot_actual_vs_predicted(
        y_train,
        pred_train,
        "train_actual_vs_pred.png",
        title="Training Data: Actual vs Predicted"
    )

    plot_actual_vs_predicted(
        y_test,
        pred_test,
        "test_actual_vs_pred.png",
        title="Testing Data: Actual vs Predicted"
    )

    plot_residuals(
        y_train,
        pred_train,
        "train_residuals.png",
        title="Residual Analysis — Training Data"
    )

    plot_residuals(
        y_test,
        pred_test,
        "test_residuals.png",
        title="Residual Analysis — Testing Data"
    )

    # -------------------------------
    # OPTIMIZED MODEL
    # -------------------------------
    opt_model, best_params = train_optimized_model(X_train, y_train)

    print("\nBest Parameters Used:", best_params)

    pred_train_opt, pred_test_opt = evaluate_model(
        opt_model, X_train, X_test, y_train, y_test, model_name="Optimized Model"
    )

    # -------------------------------
    # OPTIMIZED MODEL PLOTS
    # -------------------------------
    plot_actual_vs_predicted(y_train, pred_train_opt, "opt_train_actual_vs_pred.png")
    plot_actual_vs_predicted(y_test, pred_test_opt, "opt_test_actual_vs_pred.png")

    plot_residuals(y_train, pred_train_opt, "opt_train_residuals.png")
    plot_residuals(y_test, pred_test_opt, "opt_test_residuals.png")

    # -------------------------------
    # INTERPRETABILITY
    # -------------------------------
    explain_model(opt_model, X_train)

    # -------------------------------
    # SAVE PIPELINE
    # -------------------------------
    save_pipeline(opt_model, scaler, pca)

    print("\nModel ran successfully!")


if __name__ == "__main__":
    main()