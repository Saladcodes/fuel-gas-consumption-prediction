import joblib

def load_pipeline(path="models/"):
    model = joblib.load(path + "model.pkl")
    scaler = joblib.load(path + "scaler.pkl")
    pca = joblib.load(path + "pca.pkl")

    return model, scaler, pca