import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, explained_variance_score


def evaluate_model(model, X_train, X_test, y_train, y_test, model_name="Model"):
    """
    Generating predictions and evaluate model performance.
    """

    # Predictions
    pred_train = model.predict(X_train)
    pred_test = model.predict(X_test)

    # Training metrics
    mse_train = mean_squared_error(y_train, pred_train)
    rmse_train = np.sqrt(mse_train)
    mae_train = mean_absolute_error(y_train, pred_train)
    r2_train = r2_score(y_train, pred_train)
    ev_train = explained_variance_score(y_train, pred_train)

    # Testing metrics
    mse_test = mean_squared_error(y_test, pred_test)
    rmse_test = np.sqrt(mse_test)
    mae_test = mean_absolute_error(y_test, pred_test)
    r2_test = r2_score(y_test, pred_test)
    ev_test = explained_variance_score(y_test, pred_test)

    print(f"\n{'='*50}")
    print(f"{model_name} Performance")
    print(f"{'='*50}")

    print("\nTraining Metrics:")
    print(f"MSE: {mse_train}")
    print(f"RMSE: {rmse_train}")
    print(f"MAE: {mae_train}")
    print(f"R2: {r2_train}")
    print(f"Explained Variance: {ev_train}")

    print("\nTesting Metrics:")
    print(f"MSE: {mse_test}")
    print(f"RMSE: {rmse_test}")
    print(f"MAE: {mae_test}")
    print(f"R2: {r2_test}")
    print(f"Explained Variance: {ev_test}")

    return pred_train, pred_test