import pandas as pd


def create_features(df):

    df["balance_diff"] = df["old_balance"] - df["new_balance"]

    df["is_high_value"] = (df["amount"] > df["user_avg_amount"] * 3).astype(int)

    df["is_anomalous_amount"] = (
        df["amount_deviation"] > df["user_avg_amount"] * 2
    ).astype(int)

    df["is_night_transaction"] = df["transaction_hour"].apply(
        lambda x: 1 if x in [0,1,2,3,4] else 0
    )

    df["high_activity_user"] = (df["user_txn_count"] > 20).astype(int)

    df["risk_score"] = (
        df["is_high_value"] +
        df["location_change"] +
        df["is_night_transaction"] +
        df["is_anomalous_amount"]
    )

    return df