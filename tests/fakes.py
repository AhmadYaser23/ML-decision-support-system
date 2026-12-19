"""Small fake datasets shared by the tests."""
import numpy as np
import pandas as pd

from src.preprocessing import MONTH_FEATURE, NUMERIC_FEATURES, SELLER_FEATURE, SKEWED_FEATURES


def fake_orders(n=400, seed=0):
    """Random order features with the real column names (and some gaps)."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({c: rng.lognormal(3, 1, n) for c in SKEWED_FEATURES})
    for c in NUMERIC_FEATURES + [MONTH_FEATURE]:
        X[c] = rng.integers(1, 12, n).astype(float)
    X["customer_state"] = rng.choice(["SP", "RJ", "MG", "AL"], n, p=[0.6, 0.3, 0.098, 0.002])
    X["seller_state"] = rng.choice(["SP", "PR"], n)
    X["category"] = rng.choice(["toys", "auto", "perfumery"], n)
    X["payment_type"] = rng.choice(["credit_card", "boleto"], n)
    X[SELLER_FEATURE] = rng.choice([f"s{i}" for i in range(20)], n)
    X["order_id"] = [f"o{i}" for i in range(n)]  # ignored by the pipeline
    X.loc[:10, "distance_km"] = np.nan
    X.loc[:5, "category"] = np.nan
    y = pd.Series((rng.random(n) < 0.1).astype(int))
    return X, y
