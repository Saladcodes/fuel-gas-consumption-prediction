from sklearn.model_selection import train_test_split
from src.models.lssvr import LSSVR
from src.models.model_tuning import tune_model
import os
import json


def train_model(df):
    """
    Splits data, initializes model, and trains base model.
    """

    target = "Total fuel gas consumption (Target)"
    assert target in df.columns, "Target column missing!"

    X = df.drop(columns=[target])
    y = df[target]

    print("TARGET COLUMN:", y.name)
    print("TARGET SAMPLE:")
    print(y.head())

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=1
    )

    model = LSSVR()
    model.fit(X_train, y_train)

    return model, X_train, X_test, y_train, y_test


# -------------------------------
# SMART PARAM HANDLING (NO HARDCODE)
# -------------------------------

import os
import json
from src.models.model_tuning import tune_model

def get_best_params(X_train, y_train):
    path = "reports/metrics/best_params.json"

    # Try loading existing file
    if os.path.exists(path):
        try:
            print("⚡ Loading saved best params...")
            with open(path, "r") as f:
                return json.load(f)
        except Exception:
            print("⚠️ Corrupted file detected. Retuning...")

    # If file missing OR broken → run tuning
    print("🔁 Running hyperparameter tuning...")
    best_params = tune_model(X_train, y_train)

    # Save clean JSON
    os.makedirs("reports/metrics", exist_ok=True)
    with open(path, "w") as f:
        json.dump(best_params, f, indent=4)

    return best_params


def train_optimized_model(X_train, y_train):
    """
    Train optimized LSSVR model using best hyperparameters.
    """

    best_params = get_best_params(X_train, y_train)

    model = LSSVR(**best_params)
    model.fit(X_train, y_train)

    return model, best_params