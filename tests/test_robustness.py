"""Tests for the perturbed copies used in the robustness tests."""
import numpy as np
import pandas as pd

from src.robustness import (NOISE_FEATURES, time_windows, with_missing, with_numeric_noise,
                            with_swapped_categories)
from tests.fakes import fake_orders


def test_missing_blanks_about_the_requested_share_and_keeps_the_original():
    X, _ = fake_orders(n=4000)
    before = X.copy()
    out = with_missing(X, ["distance_km", "promised_days", "customer_state"], 0.25, random_state=0)
    pd.testing.assert_frame_equal(X, before)
    for column in ["distance_km", "promised_days", "customer_state"]:
        added = out[column].isna().mean() - X[column].isna().mean()
        assert abs(added - 0.25 * (1 - X[column].isna().mean())) < 0.03
    assert out["price_total"].equals(X["price_total"])


def test_missing_with_all_or_nothing():
    X, _ = fake_orders()
    assert with_missing(X, ["promised_days"], 1.0, random_state=0)["promised_days"].isna().all()
    unchanged = with_missing(X, ["promised_days"], 0.0, random_state=0)
    assert np.allclose(unchanged["promised_days"], X["promised_days"])


def test_missing_is_reproducible():
    X, _ = fake_orders()
    a = with_missing(X, ["seller_id"], 0.3, random_state=7)
    b = with_missing(X, ["seller_id"], 0.3, random_state=7)
    pd.testing.assert_frame_equal(a, b)


def test_noise_of_zero_changes_nothing_and_amounts_stay_non_negative():
    X, _ = fake_orders(n=3000)
    columns = [c for c in NOISE_FEATURES if c in X.columns]
    same = with_numeric_noise(X, columns, 0.0, reference=X, random_state=0)
    for column in columns:
        np.testing.assert_allclose(same[column], X[column].astype(float))
    noisy = with_numeric_noise(X, columns, 2.0, reference=X, random_state=0)
    assert (noisy[columns].dropna() >= 0).all().all()
    assert not np.allclose(noisy["promised_days"], X["promised_days"])


def test_noise_grows_with_strength():
    X, _ = fake_orders(n=3000)
    change = [
        (with_numeric_noise(X, ["promised_days"], s, reference=X, random_state=0)["promised_days"]
         - X["promised_days"]).abs().mean()
        for s in (0.1, 0.5, 1.0)
    ]
    assert change[0] < change[1] < change[2]


def test_swapped_categories_come_from_the_reference():
    X, _ = fake_orders(n=3000)
    out = with_swapped_categories(X, ["customer_state"], 1.0, reference=X, random_state=0)
    assert set(out["customer_state"]) <= set(X["customer_state"])
    assert (out["customer_state"] != X["customer_state"]).mean() > 0.3
    kept = with_swapped_categories(X, ["customer_state"], 0.0, reference=X, random_state=0)
    assert (kept["customer_state"] == X["customer_state"]).all()


def test_time_windows_train_before_and_test_after_each_cutoff():
    stamps = pd.Series(pd.date_range("2017-01-01", "2018-08-31", freq="D"))
    windows = time_windows(stamps, ["2017-07-01", "2018-07-01", "2019-01-01"], months=3)
    assert len(windows) == 2  # nothing after 2019-01-01
    for window in windows:
        assert stamps[window["train"]].max() < window["cutoff"] <= stamps[window["test"]].min()
        assert stamps[window["test"]].max() < window["end"]
        assert not (window["train"] & window["test"]).any()
