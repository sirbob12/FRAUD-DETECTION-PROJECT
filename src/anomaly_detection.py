import pandas as pd
import os
import joblib
from sklearn.ensemble import IsolationForest

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "raw", "transactions.csv")
MODEL_DIR = os.path.join(BASE_DIR, "models")

df = pd.read_csv(DATA_PATH)

features = ["amount", "transaction_hour", "location_change"]

X = df[features]

model = IsolationForest(contamination=0.05, random_state=42)
model.fit(X)

joblib.dump(model, os.path.join(MODEL_DIR, "anomaly_model.pkl"))

print("Anomaly model saved.")