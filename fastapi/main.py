import pickle
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel
from typing import Literal

# --- Load Model ---
with open('model.pkl', 'rb') as f:
    model = pickle.load(f)

# --- FastAPI App ---
app = FastAPI(
    title="Transaction Status Predictor",
    description="Predicts transaction status: failed, pending, or success",
    version="1.0.0"
)

# --- Input Schema ---
class TransactionFeatures(BaseModel):
    customer_name  : int
    amount         : float
    hour           : float
    day_of_week    : float
    day_of_month   : float
    is_weekend     : int
    cat_clothing   : int
    cat_electronics: int
    cat_food       : int
    cat_groceries  : int
    cat_healthcare : int
    cat_transport  : int
    is_high_value  : int

# --- Label Map ---
LABEL_MAP = {0: 'failed', 1: 'pending', 2: 'success'}

# --- Routes ---
@app.get("/")
def root():
    return {
        "message": "Transaction Status Predictor API",
        "version": "1.0.0",
        "endpoints": {
            "health" : "/health",
            "predict": "/predict",
            "docs"   : "/docs"
        }
    }

@app.get("/health")
def health():
    return {
        "status" : "healthy",
        "model"  : "RandomForestClassifier",
        "classes": list(LABEL_MAP.values())
    }

@app.post("/predict")
def predict(features: TransactionFeatures):

    # Convert input to numpy array in correct feature order
    input_data = np.array([[
        features.customer_name,
        features.amount,
        features.hour,
        features.day_of_week,
        features.day_of_month,
        features.is_weekend,
        features.cat_clothing,
        features.cat_electronics,
        features.cat_food,
        features.cat_groceries,
        features.cat_healthcare,
        features.cat_transport,
        features.is_high_value
    ]])

    # Get prediction and probability
    prediction    = model.predict(input_data)[0]
    probabilities = model.predict_proba(input_data)[0]

    # Build probability dict for all classes
    proba_dict = {
        LABEL_MAP[i]: round(float(p), 4)
        for i, p in enumerate(probabilities)
    }

    return {
        "prediction"   : LABEL_MAP[prediction],
        "confidence"   : round(float(max(probabilities)), 4),
        "probabilities": proba_dict
    }