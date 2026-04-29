import pandas as pd
import numpy as np
import os

np.random.seed(42)


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DATA_DIR = os.path.join(BASE_DIR, "data", "raw")


def generate_data(n_transactions=10000, n_users=500, n_merchants=200):
    user_ids = np.random.randint(1, n_users + 1, n_transactions)
    merchant_ids = np.random.randint(1, n_merchants + 1, n_transactions)

    df = pd.DataFrame({
        "transaction_id": range(1, n_transactions + 1),
        "user_id": user_ids,
        "merchant_id": merchant_ids
    })

    small_txn = np.random.exponential(scale=2000, size=n_transactions)
    large_txn = np.random.lognormal(mean=10, sigma=0.5, size=n_transactions)

    txn_mix = np.random.choice([0, 1], size=n_transactions, p=[0.85, 0.15])
    df["amount"] = np.where(txn_mix == 0, small_txn, large_txn).round(2)

    df["transaction_hour"] = np.random.randint(0, 24, n_transactions)

    df["device_id"] = np.random.randint(1, 3000, n_transactions)
    df["ip_address_id"] = np.random.randint(1, 5000, n_transactions)
    df["location_change"] = np.random.binomial(1, 0.10, n_transactions)

    df["old_balance"] = np.random.randint(5000, 200000, n_transactions)
    df["new_balance"] = (df["old_balance"] - df["amount"]).round(2)

    df = df.sort_values("user_id").reset_index(drop=True)

    df["user_txn_count"] = df.groupby("user_id").cumcount() + 1
    df["user_avg_amount"] = df.groupby("user_id")["amount"].transform("mean").round(2)
    df["amount_deviation"] = (df["amount"] - df["user_avg_amount"]).round(2)

    df["is_fraud"] = (
        (df["amount"] > df["user_avg_amount"] * 5) |
        ((df["location_change"] == 1) & (df["amount"] > 15000)) |
        (df["transaction_hour"].isin([0, 1, 2, 3, 4])) |
        (df["amount_deviation"] > 20000)
    ).astype(int)

    return df


if __name__ == "__main__":
    os.makedirs(RAW_DATA_DIR, exist_ok=True)

    transactions = generate_data()
    save_path = os.path.join(RAW_DATA_DIR, "transactions.csv")
    transactions.to_csv(save_path, index=False)

    print(f"✅ Dataset generated and saved to: {save_path}")