import joblib
import os

def save_pipeline(model, scaler, pca, path="models/"):
    os.makedirs(path, exist_ok=True)

    joblib.dump(model, path + "model.pkl")
    joblib.dump(scaler, path + "scaler.pkl")
    joblib.dump(pca, path + "pca.pkl")

    print("Model, scaler, PCA saved successfully")