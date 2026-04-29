import pandas as pd
import os
import joblib
from sklearn.metrics import classification_report

from feature_engineering import create_features

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(BASE_DIR, "data", "raw", "transactions.csv")
MODEL_PATH = os.path.join(BASE_DIR, "models", "fraud_model.pkl")

df = pd.read_csv(DATA_PATH)
df = create_features(df)

model = joblib.load(MODEL_PATH)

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

X = df[features]
y = df["is_fraud"]

preds = model.predict(X)

print(classification_report(y, preds))