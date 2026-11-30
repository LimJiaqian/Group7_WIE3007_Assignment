"""Preprocessing for the BNPL late-payment dataset.

Usage:
    from src.preprocessing import load_and_split
    X_train, X_test, y_train, y_test = load_and_split()
"""

from pathlib import Path

import pandas as pd

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "processed" / "bnpl_with_text_features.csv"
TARGET = "late_payment"
DROP_COLS = ["customer_id", "customer_note"]

RISK_ORDER = {"Low": 0, "Medium": 1, "High": 2}
CATEGORICAL_COLS = ["gender", "employment_status", "bnpl_provider", "merchant_category", "payment_method"]


def load_data(path=DATA_PATH):
    """Load the dataset, check it, and drop the ID and raw text columns."""
    df = pd.read_csv(path)

    missing = df.isna().sum()
    if missing.any():
        raise ValueError(f"Missing values found:\n{missing[missing > 0]}")
    if df["customer_id"].duplicated().any():
        raise ValueError("Duplicate customer_id values found")

    return df.drop(columns=DROP_COLS)


def encode_features(df):
    """Ordinal-encode risk_category and one-hot encode the other categoricals."""
    df = df.copy()

    unknown = set(df["risk_category"]) - set(RISK_ORDER)
    if unknown:
        raise ValueError(f"Unknown risk_category values: {unknown}")
    df["risk_category"] = df["risk_category"].map(RISK_ORDER)

    # drop_first avoids the dummy-variable trap for Logistic Regression
    df = pd.get_dummies(df, columns=CATEGORICAL_COLS, drop_first=True, dtype=int)

    # Clean names, e.g. "bnpl_provider_Grab PayLater" -> "bnpl_provider_grab_paylater"
    df.columns = df.columns.str.lower().str.replace(r"[ \-]+", "_", regex=True)
    return df


if __name__ == "__main__":
    df = encode_features(load_data())
    print(df.shape)
    print(df.columns.tolist())
    print(df.dtypes.value_counts())
