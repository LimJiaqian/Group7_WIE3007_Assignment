"""Preprocessing for the BNPL late-payment dataset.

Usage:
    from src.preprocessing import load_and_split
    X_train, X_test, y_train, y_test = load_and_split()
"""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "processed" / "bnpl_with_text_features.csv"
TARGET = "late_payment"
DROP_COLS = ["customer_id", "customer_note"]

RISK_ORDER = {"Low": 0, "Medium": 1, "High": 2}
CATEGORICAL_COLS = ["gender", "employment_status", "bnpl_provider", "merchant_category", "payment_method"]

# Continuous/count columns to scale. Binary and one-hot columns stay 0/1.
NUMERIC_COLS = [
    "age", "monthly_income", "account_age_months", "prior_orders",
    "prior_late_payments", "active_bnpl_loans", "order_value", "num_instalments",
    "instalment_amount", "app_usage_per_week", "debt_to_income", "sentiment_score",
]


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


def load_and_split(path=DATA_PATH, test_size=0.2, random_state=42):
    """Return X_train, X_test, y_train, y_test ready for modelling.

    Stratified 80/20 split on late_payment. StandardScaler is fitted on the
    training set only, then applied to the test set (no data leakage).
    """
    df = encode_features(load_data(path))
    X = df.drop(columns=TARGET)
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )

    scaler = StandardScaler()
    X_train = X_train.copy()
    X_test = X_test.copy()
    X_train[NUMERIC_COLS] = scaler.fit_transform(X_train[NUMERIC_COLS])
    X_test[NUMERIC_COLS] = scaler.transform(X_test[NUMERIC_COLS])

    return X_train, X_test, y_train, y_test


if __name__ == "__main__":
    X_train, X_test, y_train, y_test = load_and_split()
    print("X_train:", X_train.shape, " X_test:", X_test.shape)
    print(f"Late-payment rate  train: {y_train.mean():.3f}  test: {y_test.mean():.3f}")
    print("Scaled train means (should be ~0):")
    print(X_train[NUMERIC_COLS].mean().round(3).to_string())
