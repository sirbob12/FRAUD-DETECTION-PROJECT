from fastapi import FastAPI
import joblib
import pandas as pd
import os

from src.feature_engineering import create_features

app = FastAPI(title="Fraud Detection API", version="1.0")


# -----------------------------
# LOAD MODEL
# -----------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "fraud_model.pkl")

model = joblib.load(MODEL_PATH)


# -----------------------------
# HEALTH CHECK
# -----------------------------
@app.get("/")
def home():
    return {"message": "Fraud Detection API is running"}


# -----------------------------
# PREDICTION ENDPOINT
# -----------------------------
@app.post("/predict")
def predict_fraud(transaction: dict):

    # Convert input to DataFrame
    df = pd.DataFrame([transaction])

    # Feature engineering (same as training)
    df = create_features(df)

    # Feature list (must match training)
    features = [
        "amount",
        "transaction_hour",
        "location_change",
        "device_id",
        "user_txn_count",
        "user_avg_amount",
        "amount_deviation",
        "balance_diff",
        "is_high_value",
        "is_anomalous_amount",
        "is_night_transaction",
        "high_activity_user",
        "risk_score"
    ]

    # Fill missing columns safely (important for real systems)
    for col in features:
        if col not in df.columns:
            df[col] = 0

    X = df[features]

    # Prediction
    prob = model.predict_proba(X)[0][1]
    pred = model.predict(X)[0]

    # Risk logic
    if prob > 0.7:
        risk = "HIGH"
    elif prob > 0.4:
        risk = "MEDIUM"
    else:
        risk = "LOW"

    return {
        "fraud_prediction": int(pred),
        "fraud_probability": float(round(prob, 4)),
        "risk_level": risk
    }