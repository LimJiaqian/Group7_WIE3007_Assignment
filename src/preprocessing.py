"""Preprocessing for the BNPL late-payment dataset.

Usage:
    from src.preprocessing import load_and_split
    X_train, X_test, y_train, y_test = load_and_split()
"""

from pathlib import Path

import numpy as np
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
    "late_ratio",
]

# Strongly right-skewed in EDA -> log1p before scaling.
# debt_to_income is not included: its values are below 1, so log1p barely
# changes it (skew 2.03 -> 1.68). monthly_income is only mildly skewed (0.73).
SKEWED_COLS = ["order_value", "instalment_amount"]

# Highly correlated in EDA: instalment_amount ~ order_value (0.90),
# financial_stress ~ risk_category. Drop one of each pair for Logistic Regression.
CORRELATED_DROP = ["instalment_amount", "financial_stress"]


def load_data(path=DATA_PATH):
    """Load the dataset, check it, and drop the ID and raw text columns."""
    df = pd.read_csv(path)

    missing = df.isna().sum()
    if missing.any():
        raise ValueError(f"Missing values found:\n{missing[missing > 0]}")
    if df["customer_id"].duplicated().any():
        raise ValueError("Duplicate customer_id values found")

    return df.drop(columns=DROP_COLS)


def add_features(df):
    """Add engineered features.

    late_ratio: share of the customer's earlier BNPL orders that were paid late
    (prior_late_payments / prior_orders), a standard credit-risk ratio. It is
    computed row by row (nothing is learned), so it is safe before the split.
    Note: the data simulation uses this ratio when generating late_payment.
    """
    df = df.copy()
    df["late_ratio"] = df["prior_late_payments"] / df["prior_orders"].clip(lower=1)
    return df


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


def load_and_split(path=DATA_PATH, log_skewed=True, drop_correlated=False,
                   test_size=0.2, random_state=42):
    """Return X_train, X_test, y_train, y_test ready for modelling.

    Stratified 80/20 split on late_payment. StandardScaler is fitted on the
    training set only, then applied to the test set (no data leakage).

    log_skewed:      apply log1p to SKEWED_COLS before scaling (default True).
    drop_correlated: drop CORRELATED_DROP; use True for Logistic Regression.
    """
    df = encode_features(add_features(load_data(path)))

    if log_skewed:
        # Row-by-row transform, nothing is learned, so safe before the split
        df[SKEWED_COLS] = np.log1p(df[SKEWED_COLS])

    X = df.drop(columns=TARGET)
    y = df[TARGET]

    numeric_cols = NUMERIC_COLS
    if drop_correlated:
        X = X.drop(columns=CORRELATED_DROP)
        numeric_cols = [c for c in NUMERIC_COLS if c not in CORRELATED_DROP]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )

    scaler = StandardScaler()
    X_train = X_train.copy()
    X_test = X_test.copy()
    X_train[numeric_cols] = scaler.fit_transform(X_train[numeric_cols])
    X_test[numeric_cols] = scaler.transform(X_test[numeric_cols])

    return X_train, X_test, y_train, y_test


if __name__ == "__main__":
    X_train, X_test, y_train, y_test = load_and_split()
    print("X_train:", X_train.shape, " X_test:", X_test.shape)
    print(f"Late-payment rate  train: {y_train.mean():.3f}  test: {y_test.mean():.3f}")
    print("Scaled train means (should be ~0):")
    print(X_train[NUMERIC_COLS].mean().round(3).to_string())

    raw = load_data()
    print("\nSkewness before -> after log1p:")
    for c in SKEWED_COLS:
        print(f"  {c:18s} {raw[c].skew():6.2f} -> {np.log1p(raw[c]).skew():6.2f}")

    X_train_lr, X_test_lr, _, _ = load_and_split(drop_correlated=True)
    print("\ndrop_correlated=True ->", X_train_lr.shape, X_test_lr.shape)
