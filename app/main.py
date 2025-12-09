# app/main.py

from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np
import os
import time

app = FastAPI(
    title="Iris Classifier API",
    description="A simple ML model served via FastAPI",
    version="1.0.0",
)

# ---- Monitoring counters (very simple) ----
REQUEST_COUNT = 0
LAST_LATENCY = 0.0

# ---- Load model at startup ----
MODEL_PATH = os.path.join("models", "iris_model.pkl")
iris_model = joblib.load(MODEL_PATH)

class IrisFeatures(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float

@app.get("/")
def root():
    return {"message": "Iris Classifier API is running"}

@app.post("/predict")
def predict(features: IrisFeatures):
    """
    Make a prediction for iris species.
    """
    global REQUEST_COUNT, LAST_LATENCY
    start_time = time.time()

    data = np.array([
        [
            features.sepal_length,
            features.sepal_width,
            features.petal_length,
            features.petal_width,
        ]
    ])

    pred = iris_model.predict(data)[0]

    # Simple manual mapping (same as sklearn iris.target_names)
    species_map = {0: "setosa", 1: "versicolor", 2: "virginica"}
    species = species_map.get(int(pred), "unknown")

    duration = time.time() - start_time
    REQUEST_COUNT += 1
    LAST_LATENCY = duration

    return {
        "prediction": int(pred),
        "species": species,
        "latency_seconds": duration,
        "request_number": REQUEST_COUNT,
    }

@app.get("/metrics")
def metrics():
    """
    Very basic API metrics.
    In real MLOps, you'd export to Prometheus/Azure Monitor/etc.
    """
    return {
        "total_requests": REQUEST_COUNT,
        "last_latency_seconds": LAST_LATENCY,
    }
