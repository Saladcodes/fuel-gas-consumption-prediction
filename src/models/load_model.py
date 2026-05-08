import joblib

def load_model(path="models/lssvr_model.pkl"):
    model = joblib.load(path)
    return model