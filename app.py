from fastapi import FastAPI
from pydantic import BaseModel
from typing import List
import numpy as np

from src.models.load_model import load_model

app = FastAPI()

model = load_model()


# Defining proper JSON schema
class InputData(BaseModel):
    data: List[float]


@app.get("/")
def home():
    return {"message": "Fuel Gas Prediction API is running"}


# Fixed Endpoint
@app.post("/predict")
def predict(input_data: InputData):
    X = np.array(input_data.data).reshape(1, -1)
    prediction = model.predict(X)

    return {
        "prediction": float(prediction[0])
    }

