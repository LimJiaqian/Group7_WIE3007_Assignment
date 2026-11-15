"""Simulate the numeric part of the BNPL late-payment dataset.

Usage (from the repo root):
    python src/simulate_data.py

Output:
    data/raw/bnpl_simulated.csv  (1,200 rows by default)

Reference / inspiration
-----------------------
No real data is copied. The column design (demographics + credit limit +
repayment history + binary default target) is modelled on:

    Yeh, I. C., & Lien, C. H. (2009). The comparisons of data mining
    techniques for the predictive accuracy of probability of default of
    credit card clients. Expert Systems with Applications, 36(2), 2473-2480.
    Dataset: UCI "Default of Credit Card Clients"
    https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients

The BNPL-specific fields (provider, instalments, order value, app usage,
merchant category) and the generating rules below are our own assumptions, written
with GenAI assistance (see the AI usage disclosure in the report). The
target late-payment rate (~22%) is a modelling choice so that F1 and
ROC-AUC are meaningful on an imbalanced target; it is not an official
statistic.

Target logic
------------
late_payment is drawn from a logistic model of the features plus noise, so
models have a real but imperfect signal to learn. The intercept is
calibrated automatically to hit TARGET_RATE.
"""

from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
N_ROWS = 1200
TARGET_RATE = 0.22
OUT_PATH = Path(__file__).resolve().parents[1] / "data" / "raw" / "bnpl_simulated.csv"


# Malaysian BNPL providers: (instalment options, probabilities). Shares and plan
# mixes are our own assumptions, not market data: Atome is mainly pay-in-3,
# Grab PayLater mainly pay-in-4, SPayLater also offers longer monthly plans.
PROVIDERS = {
    "SPayLater": ([3, 6, 12], [0.45, 0.35, 0.20]),
    "Atome": ([3, 6, 12], [0.80, 0.15, 0.05]),
    "Grab PayLater": ([4, 6, 12], [0.85, 0.10, 0.05]),
    "Others": ([3, 4, 6, 9, 12], [0.25, 0.30, 0.25, 0.12, 0.08]),
}
PROVIDER_SHARE = [0.40, 0.25, 0.20, 0.15]

# Employment mix by age band, so students are mostly young.
EMPLOYMENT = ["Full-time", "Part-time", "Self-employed", "Student", "Unemployed"]
EMPLOYMENT_BY_AGE = [
    (24, [0.25, 0.18, 0.04, 0.48, 0.05]),   # 18-24
    (29, [0.62, 0.12, 0.12, 0.08, 0.06]),   # 25-29
    (200, [0.64, 0.10, 0.20, 0.01, 0.05]),  # 30+
]


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def simulate_employment(age, rng):
    """Draw employment status from an age-dependent mix."""
    employment = np.empty(len(age), dtype=object)
    lower = 0
    for upper, probs in EMPLOYMENT_BY_AGE:
        mask = (age > lower) & (age <= upper)
        employment[mask] = rng.choice(EMPLOYMENT, mask.sum(), p=probs)
        lower = upper
    return employment


def simulate_features(n, rng):
    age = np.clip(rng.normal(32, 9, n), 18, 65).round().astype(int)
    gender = rng.choice(["Male", "Female"], n, p=[0.48, 0.52])
    employment = simulate_employment(age, rng)

    # Monthly income (RM), depends on employment; log-normal for a right skew.
    base_income = {
        "Full-time": 4800,
        "Part-time": 2200,
        "Self-employed": 4000,
        "Student": 1200,
        "Unemployed": 800,
    }
    income = np.array([base_income[e] for e in employment]) * rng.lognormal(0, 0.35, n)
    income = income.round(-1).clip(500, 25000)

    account_age_months = rng.integers(1, 61, n)
    prior_orders = rng.poisson(6, n) + (account_age_months // 12)
    # Late history can only come from prior orders.
    late_prob = np.clip(rng.beta(1.2, 6, n), 0, 1)
    prior_late = rng.binomial(prior_orders, late_prob)
    active_loans = np.clip(rng.poisson(1.4, n), 0, 6)

    merchant = rng.choice(
        ["Fashion", "Electronics", "Groceries", "Travel", "Beauty", "Home"],
        n,
        p=[0.30, 0.20, 0.12, 0.10, 0.16, 0.12],
    )
    cat_scale = {
        "Fashion": 180, "Electronics": 900, "Groceries": 120,
        "Travel": 1100, "Beauty": 150, "Home": 600,
    }
    order_value = np.array([cat_scale[m] for m in merchant]) * rng.lognormal(0, 0.5, n)
    order_value = order_value.round(0).clip(30, 6000)

    # Providers approve orders only up to a spending limit tied to income.
    order_value = np.minimum(order_value, (1.5 * income).round(0))

    provider = rng.choice(list(PROVIDERS), n, p=PROVIDER_SHARE)
    instalments = np.empty(n, dtype=int)
    for name, (options, probs) in PROVIDERS.items():
        mask = provider == name
        instalments[mask] = rng.choice(options, mask.sum(), p=probs)
    instalment_amount = (order_value / instalments).round(2)

    payment_method = rng.choice(
        ["Debit card", "Bank transfer", "E-wallet", "Credit card"],
        n,
        p=[0.35, 0.20, 0.30, 0.15],
    )
    app_usage_per_week = np.clip(rng.gamma(2.0, 2.0, n), 0, 30).round(1)

    # Existing monthly BNPL obligations vs income.
    # Capped at half of income, so with the spending limit above the ratio stays <= 1.
    existing_payment = np.minimum(active_loans * rng.uniform(80, 250, n), 0.5 * income)
    debt_to_income = ((existing_payment + instalment_amount) / income).round(3)

    return pd.DataFrame(
        {
            "age": age,
            "gender": gender,
            "employment_status": employment,
            "monthly_income": income,
            "account_age_months": account_age_months,
            "prior_orders": prior_orders,
            "prior_late_payments": prior_late,
            "active_bnpl_loans": active_loans,
            "bnpl_provider": provider,
            "merchant_category": merchant,
            "order_value": order_value,
            "num_instalments": instalments,
            "instalment_amount": instalment_amount,
            "payment_method": payment_method,
            "app_usage_per_week": app_usage_per_week,
            "debt_to_income": debt_to_income,
        }
    )


def risk_score(df, rng):
    """Linear risk score; higher means more likely to pay late."""
    late_ratio = df["prior_late_payments"] / df["prior_orders"].clip(lower=1)
    unemployed = df["employment_status"].isin(["Unemployed", "Student"]).astype(float)
    score = (
        4.0 * late_ratio
        + 0.15 * df["prior_late_payments"]
        + 3.0 * df["debt_to_income"]
        + 0.25 * df["active_bnpl_loans"]
        + 0.08 * df["num_instalments"]
        + 0.6 * unemployed
        - 0.00008 * df["monthly_income"]
        - 0.012 * df["account_age_months"]
        - 0.015 * (df["age"] - 30)
        - 0.5 * (df["payment_method"] == "Credit card").astype(float)
        - 0.03 * df["app_usage_per_week"]
    )
    # Unobserved factors: the model should not be able to reach 100%.
    return score + rng.normal(0, 0.8, len(df))


def calibrate_intercept(score, target_rate):
    lo, hi = -20.0, 20.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if sigmoid(score + mid).mean() > target_rate:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


def main():
    rng = np.random.default_rng(SEED)
    df = simulate_features(N_ROWS, rng)
    score = risk_score(df, rng)
    intercept = calibrate_intercept(score.to_numpy(), TARGET_RATE)
    prob = sigmoid(score + intercept)
    df["late_payment"] = (rng.random(len(df)) < prob).astype(int)

    df.insert(0, "customer_id", [f"C{i:05d}" for i in range(1, len(df) + 1)])

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_PATH, index=False)
    print(f"Saved {len(df)} rows to {OUT_PATH}")
    print(f"Late-payment rate: {df['late_payment'].mean():.3f}")


if __name__ == "__main__":
    main()
