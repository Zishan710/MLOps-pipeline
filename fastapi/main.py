import os
import pickle
import mlflow
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel
from dotenv import load_dotenv

load_dotenv('../.env')

# ================================================
# CONFIGURATION
# ================================================
MLFLOW_URI  = 'http://localhost:5000'
EXPERIMENT  = 'transaction_status_prediction'
MODEL_PATH  = 'model.pkl'

# ================================================
# MLFLOW SETUP
# ================================================
mlflow.set_tracking_uri(MLFLOW_URI)
mlflow.set_experiment(EXPERIMENT)

# ================================================
# LOAD MODEL
# ================================================
with open(MODEL_PATH, 'rb') as f:
    model = pickle.load(f)

print(f"Model loaded: {type(model).__name__}")

# ================================================
# FASTAPI APP
# ================================================
app = FastAPI(
    title="Transaction Status Predictor",
    description="Predicts transaction status and logs predictions to MLflow",
    version="2.0.0"
)

# ================================================
# INPUT SCHEMA
# ================================================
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

# ================================================
# LABEL MAP
# ================================================
LABEL_MAP = {0: 'failed', 1: 'pending', 2: 'success'}

# ================================================
# ROUTES
# ================================================
@app.get("/")
def root():
    return {
        "message"  : "Transaction Status Predictor API v2",
        "model"    : type(model).__name__,
        "mlflow_ui": MLFLOW_URI,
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
        "model"  : type(model).__name__,
        "classes": list(LABEL_MAP.values()),
        "mlflow" : MLFLOW_URI
    }

@app.post("/predict")
def predict(features: TransactionFeatures):

    # --- Build Input Array ---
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

    # --- Predict ---
    prediction    = model.predict(input_data)[0]
    probabilities = model.predict_proba(input_data)[0]
    predicted_label = LABEL_MAP[prediction]
    confidence      = round(float(max(probabilities)), 4)

    # --- Build Probability Dict ---
    proba_dict = {
        LABEL_MAP[i]: round(float(p), 4)
        for i, p in enumerate(probabilities)
    }

    # --- Log Prediction to MLflow ---
    with mlflow.start_run(run_name='prediction'):

        # Log input features
        mlflow.log_params({
            'customer_name'  : features.customer_name,
            'amount'         : features.amount,
            'hour'           : features.hour,
            'day_of_week'    : features.day_of_week,
            'day_of_month'   : features.day_of_month,
            'is_weekend'     : features.is_weekend,
            'cat_clothing'   : features.cat_clothing,
            'cat_electronics': features.cat_electronics,
            'cat_food'       : features.cat_food,
            'cat_groceries'  : features.cat_groceries,
            'cat_healthcare' : features.cat_healthcare,
            'cat_transport'  : features.cat_transport,
            'is_high_value'  : features.is_high_value
        })

        # Log prediction results
        mlflow.log_param('predicted_label', predicted_label)
        mlflow.log_metric('confidence',     confidence)
        mlflow.log_metric('prob_failed',    proba_dict['failed'])
        mlflow.log_metric('prob_pending',   proba_dict['pending'])
        mlflow.log_metric('prob_success',   proba_dict['success'])

    # --- Return Response ---
    return {
        "prediction"   : predicted_label,
        "confidence"   : confidence,
        "probabilities": proba_dict,
        "model_used"   : type(model).__name__
    }