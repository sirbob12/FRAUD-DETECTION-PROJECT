import streamlit as st
import pandas as pd
import joblib
import os
import matplotlib.pyplot as plt

from src.feature_engineering import create_features


# -----------------------------
# PAGE CONFIG
# -----------------------------
st.set_page_config(page_title="Fraud Monitoring Dashboard", layout="wide")

st.title("🏦 Real-Time Fraud Monitoring System")


# -----------------------------
# LOAD DATA + MODEL
# -----------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(BASE_DIR, "data", "raw", "transactions.csv")
MODEL_PATH = os.path.join(BASE_DIR, "models", "fraud_model.pkl")

df = pd.read_csv(DATA_PATH)
model = joblib.load(MODEL_PATH)


# -----------------------------
# FEATURE ENGINEERING
# -----------------------------
df = create_features(df)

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

# -----------------------------
# MODEL PREDICTIONS
# -----------------------------
df["fraud_probability"] = model.predict_proba(X)[:, 1]
df["fraud_prediction"] = model.predict(X)


# -----------------------------
# KPI METRICS
# -----------------------------
col1, col2, col3 = st.columns(3)

col1.metric("Total Transactions", len(df))
col2.metric("Fraud Cases Detected", int(df["fraud_prediction"].sum()))
col3.metric("Avg Fraud Probability", round(df["fraud_probability"].mean(), 3))


# -----------------------------
# FRAUD DISTRIBUTION
# -----------------------------
st.subheader("Fraud vs Normal Transactions")

fig1, ax1 = plt.subplots()
df["fraud_prediction"].value_counts().plot(kind="bar", ax=ax1)
ax1.set_title("Fraud Distribution")
st.pyplot(fig1)


# -----------------------------
# FRAUD PROBABILITY DISTRIBUTION
# -----------------------------
st.subheader("Fraud Probability Distribution")

fig2, ax2 = plt.subplots()
ax2.hist(df["fraud_probability"], bins=40)
ax2.set_title("Probability Spread")
st.pyplot(fig2)


# -----------------------------
# TOP HIGH RISK TRANSACTIONS
# -----------------------------
st.subheader("Top High Risk Transactions")

high_risk = df.sort_values("fraud_probability", ascending=False).head(20)
st.dataframe(high_risk)


# -----------------------------
# FILTER SYSTEM
# -----------------------------
st.subheader("Risk Filter")

threshold = st.slider("Fraud Probability Threshold", 0.0, 1.0, 0.7)

filtered = df[df["fraud_probability"] >= threshold]

st.write(f"Transactions above {threshold}")
st.dataframe(filtered)