# 🏦 Fraud Detection System (End-to-End ML + API + Dashboard)

## 🚀 Overview

This project is a **production-style machine learning system** designed to detect fraudulent financial transactions in real time.

It simulates a real-world fintech fraud detection pipeline similar to systems used in large-scale payment platforms such as Moniepoint Inc.

The system combines:

* Machine Learning (Fraud Classification)
* Anomaly Detection
* Feature Engineering Pipeline
* REST API for real-time scoring
* Monitoring Dashboard for analytics

---

## 🎯 Business Problem

Fraud in digital transactions leads to:

* Financial loss
* Customer distrust
* Regulatory risk
* Operational inefficiency

### Goal:

Build a system that can:

* Detect fraud in real time
* Assign risk scores to transactions
* Support business decision-making

---

## 🧠 System Architecture

```text
                    ┌────────────────────┐
                    │ Data Generation     │
                    │ (Synthetic Dataset) │
                    └─────────┬──────────┘
                              ▼
                    ┌────────────────────┐
                    │ Feature Engineering │
                    │ (Risk Signals)      │
                    └─────────┬──────────┘
                              ▼
        ┌─────────────────────┴─────────────────────┐
        ▼                                           ▼
┌────────────────────┐                   ┌────────────────────┐
│ Fraud Classifier   │                   │ Anomaly Detection  │
│ (XGBoost Model)    │                   │ (Isolation Forest) │
└─────────┬──────────┘                   └─────────┬──────────┘
          ▼                                           ▼
                    ┌────────────────────┐
                    │ Model Artifacts     │
                    └─────────┬──────────┘
                              ▼
                    ┌────────────────────┐
                    │ FastAPI Service     │
                    │ Real-time Scoring   │
                    └─────────┬──────────┘
                              ▼
                    ┌────────────────────┐
                    │ Streamlit Dashboard │
                    │ Fraud Monitoring UI │
                    └────────────────────┘
```

---

## ⚙️ Tech Stack

### Programming

* Python

### Data & ML

* Pandas
* NumPy
* Scikit-learn
* XGBoost

### Backend

* FastAPI
* Uvicorn

### Visualization

* Streamlit
* Matplotlib

### Dev Tools

* Git & GitHub
* Virtual Environment (venv)

---

## 📁 Project Structure

```text
fraud-detection-system/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── src/
│   ├── data_generation.py
│   ├── feature_engineering.py
│   ├── model_training.py
│   ├── anomaly_detection.py
│   ├── evaluate_models.py
│   └── utils.py
│
├── api/
│   └── app.py
│
├── dashboard/
│   └── app.py
│
├── models/
│   ├── fraud_model.pkl
│   └── anomaly_model.pkl
│
├── notebooks/
│   └── fraud_exploration.ipynb
│
├── requirements.txt
├── README.md
└── .gitignore
```

---

## 🧪 Key Features

### 🔹 1. Synthetic Data Generation

* Simulates real fintech transactions
* Includes users, merchants, devices, and balances

### 🔹 2. Feature Engineering

* Transaction behavior features
* Risk scoring system
* Time-based anomaly indicators

### 🔹 3. Machine Learning Model

* XGBoost classifier for fraud detection
* Outputs probability of fraud

### 🔹 4. Anomaly Detection

* Isolation Forest model
* Detects unusual transaction patterns

### 🔹 5. Real-Time API

* Built with FastAPI
* `/predict` endpoint
* Returns fraud probability and risk level

### 🔹 6. Monitoring Dashboard

* Built with Streamlit
* Fraud distribution analytics
* Risk filtering system

---

## 📡 API Usage

### Endpoint

```text
POST /predict
```

### Sample Request

```json
{
  "amount": 50000,
  "transaction_hour": 2,
  "location_change": 1,
  "device_id": 234,
  "user_txn_count": 40,
  "user_avg_amount": 5000,
  "old_balance": 120000,
  "new_balance": 70000
}
```

### Response

```json
{
  "fraud_prediction": 1,
  "fraud_probability": 0.87,
  "risk_level": "HIGH"
}
```

---

## 📊 Dashboard Features

* Fraud vs Normal transaction distribution
* Fraud probability histogram
* High-risk transaction table
* Adjustable risk threshold filter

---

## 🚀 How to Run Locally

### 1. Clone repository

```bash
git clone https://github.com/your-username/fraud-detection-system.git
cd fraud-detection-system
```

### 2. Create virtual environment

```bash
python -m venv venv
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Generate dataset

```bash
python src/data_generation.py
```

### 5. Train model

```bash
python src/model_training.py
```

### 6. Start API

```bash
uvicorn api.app:app --reload
```

### 7. Run dashboard

```bash
streamlit run dashboard/app.py
```

---

## 📈 Business Insights

* High transaction amounts strongly correlate with fraud
* Night-time transactions show higher risk
* Location changes significantly increase fraud probability
* Behavioral deviation is a key fraud signal

---

## 🔮 Future Improvements

* Real-time streaming with Kafka
* MLflow experiment tracking
* Cloud deployment (AWS / GCP)
* Model drift detection
* Feature store integration
* Docker containerization

---

## 🧠 What This Project Demonstrates

This project shows the ability to:

* Design end-to-end ML systems
* Build production-ready APIs
* Engineer fraud detection features
* Deploy monitoring dashboards
* Think like a Machine Learning Engineer

---

## 📌 Author

Built as part of a Machine Learning Engineering portfolio focused on fintech fraud detection systems.
