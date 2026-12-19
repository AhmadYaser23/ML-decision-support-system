"""Perturbed copies of orders for the robustness tests (Step 11, experiment 5).

Every function returns a changed copy; the orders passed in are never
modified. Random changes use their own seeded generator, so each copy can be
reproduced exactly.

    with_missing             blank out a share of the values of some columns
    with_numeric_noise       add random noise to measured amounts
    with_swapped_categories  replace a share of category values by random ones
    time_windows             train-before / test-after splits by purchase date
"""
import numpy as np
import pandas as pd

from src.preprocessing import SKEWED_FEATURES

# Measured amounts that can carry measurement or entry errors. Counts of items
# and sellers, the 0/1 same-state flag and the purchase time are left out:
# they are read from the order itself, not measured.
NOISE_FEATURES = [*SKEWED_FEATURES, "promised_days", "handling_days",
                  "product_photos_qty", "payment_installments"]


def with_missing(X: pd.DataFrame, columns, fraction: float, *, random_state: int) -> pd.DataFrame:
    """Copy of X with a random share of each column's values set to missing.

    Each column gets its own random rows, so with several columns an order
    can lose some of them and keep others.
    """
    rng = np.random.default_rng(random_state)
    out = X.copy()
    for column in columns:
        blank = rng.random(len(out)) < fraction
        if pd.api.types.is_numeric_dtype(out[column]):
            out[column] = out[column].astype(float)
        out[column] = out[column].mask(blank)
    return out


def with_numeric_noise(X: pd.DataFrame, columns, strength: float, *, reference: pd.DataFrame,
                       random_state: int) -> pd.DataFrame:
    """Copy of X with Gaussian noise added to numeric columns.

    The noise for a column has a standard deviation of `strength` times the
    column's spread in `reference` (the training data). Skewed amounts get
    the noise on the log scale, so it is relative to the amount. All columns
    are kept at or above 0.
    """
    rng = np.random.default_rng(random_state)
    out = X.copy()
    for column in columns:
        values = out[column].astype(float)
        if column in SKEWED_FEATURES:
            spread = np.log1p(reference[column]).std()
            noisy = np.expm1(np.log1p(values) + rng.normal(0, strength * spread, len(out)))
            out[column] = noisy.clip(lower=0)  # log1p(x) + noise < 0 would give a small negative
        else:
            spread = reference[column].std()
            out[column] = (values + rng.normal(0, strength * spread, len(out))).clip(lower=0)
    return out


def with_swapped_categories(X: pd.DataFrame, columns, fraction: float, *, reference: pd.DataFrame,
                            random_state: int) -> pd.DataFrame:
    """Copy of X with a random share of each column's values replaced.

    Replacements are drawn from the column's values in `reference` (the
    training data), so frequent values are drawn more often, as in real
    entry errors. A replacement can equal the original value.
    """
    rng = np.random.default_rng(random_state)
    out = X.copy()
    for column in columns:
        swap = rng.random(len(out)) < fraction
        pool = reference[column].dropna().to_numpy()
        out[column] = out[column].astype(object)
        out.loc[swap, column] = rng.choice(pool, swap.sum())
    return out


def time_windows(timestamps: pd.Series, cutoffs, months: int = 3) -> list[dict]:
    """Train on everything before each cut-off date, test on the next months.

    Returns one dict per cut-off with boolean masks `train` and `test` over
    `timestamps`. Windows whose test period holds no orders are left out.
    """
    windows = []
    for cutoff in pd.to_datetime(cutoffs):
        end = cutoff + pd.DateOffset(months=months)
        train = (timestamps < cutoff).to_numpy()
        test = ((timestamps >= cutoff) & (timestamps < end)).to_numpy()
        if test.any():
            windows.append({"cutoff": cutoff, "end": end, "train": train, "test": test})
    return windows
