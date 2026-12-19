"""Tests for the preprocessing pipeline and the data loaders."""
import numpy as np
import pandas as pd
import pytest

from src.dataset import load_test
from src.preprocessing import (CATEGORICAL_FEATURES, MONTH_FEATURE, NUMERIC_FEATURES,
                               SELLER_FEATURE, SKEWED_FEATURES, FrequencyEncoder,
                               build_preprocessor)
from tests.fakes import fake_orders


def test_output_has_no_missing_values_and_unique_names():
    X, y = fake_orders()
    pre = build_preprocessor()
    Z = pre.fit_transform(X, y)
    names = pre.get_feature_names_out()
    assert Z.shape[0] == len(X)
    assert not np.isnan(Z).any()
    assert len(names) == len(set(names)) == Z.shape[1]
    assert "order_id" not in names


def test_unseen_categories_and_sellers_do_not_break_prediction():
    X, y = fake_orders()
    pre = build_preprocessor().fit(X, y)
    new = X.head(3).copy()
    new["customer_state"] = "XX"
    new["category"] = "brand_new_category"
    new[SELLER_FEATURE] = "never_seen_seller"
    Z = pre.transform(new)
    assert not np.isnan(Z).any()
    names = list(pre.get_feature_names_out())
    assert (Z[:, names.index("seller_order_count")] == Z[0, names.index("seller_order_count")]).all()


def test_missing_seller_is_scored_like_an_unseen_seller():
    X, y = fake_orders()
    pre = build_preprocessor().fit(X, y)
    missing, unseen = X.head(3).copy(), X.head(3).copy()
    missing[SELLER_FEATURE] = np.nan
    unseen[SELLER_FEATURE] = "never_seen_seller"
    np.testing.assert_allclose(pre.transform(missing), pre.transform(unseen))


def test_negative_amounts_are_treated_as_zero():
    X, y = fake_orders()
    pre = build_preprocessor().fit(X, y)
    negative, zero = X.head(3).copy(), X.head(3).copy()
    negative[SKEWED_FEATURES] = -5.0
    zero[SKEWED_FEATURES] = 0.0
    Z = pre.transform(negative)
    assert np.isfinite(Z).all()
    np.testing.assert_allclose(Z, pre.transform(zero))


def test_rare_categories_are_grouped():
    X, y = fake_orders()
    names = build_preprocessor(min_category_share=0.01).fit(X, y).get_feature_names_out()
    assert "customer_state_AL" not in names  # 0.2% of rows
    assert "customer_state_infrequent_sklearn" in names


def test_without_scaling_values_stay_in_original_units():
    X, y = fake_orders()
    pre = build_preprocessor(scale=False, log_transform=False).fit(X, y)
    Z = pd.DataFrame(pre.transform(X), columns=pre.get_feature_names_out())
    assert Z["promised_days"].equals(X["promised_days"])


def test_scaled_numeric_features_are_standardised():
    X, y = fake_orders()
    pre = build_preprocessor().fit(X, y)
    Z = pd.DataFrame(pre.transform(X), columns=pre.get_feature_names_out())
    assert Z["promised_days"].mean() == pytest.approx(0, abs=1e-9)
    assert Z["promised_days"].std(ddof=0) == pytest.approx(1)


def test_seller_late_rate_is_scaled_only_when_scaling():
    X, y = fake_orders()
    scaled = build_preprocessor()
    Z = pd.DataFrame(scaled.fit_transform(X, y), columns=scaled.get_feature_names_out())
    assert Z["seller_late_rate"].std(ddof=0) == pytest.approx(1)
    raw = build_preprocessor(scale=False)
    Z = pd.DataFrame(raw.fit_transform(X, y), columns=raw.get_feature_names_out())
    assert Z["seller_late_rate"].between(0, 1).all()


def test_month_can_be_left_out():
    X, y = fake_orders()
    names = build_preprocessor(include_month=False).fit(X, y).get_feature_names_out()
    assert MONTH_FEATURE not in names


def test_excluded_features_are_left_out():
    X, y = fake_orders()
    pre = build_preprocessor(exclude=("distance_km", "customer_state", SELLER_FEATURE))
    names = list(pre.fit(X, y).get_feature_names_out())
    assert "distance_km" not in names
    assert not any(n.startswith("customer_state") for n in names)
    assert "seller_late_rate" not in names and "seller_order_count" not in names
    assert "price_total" in names and "seller_state_SP" in names


def test_excluding_a_whole_block_still_works():
    X, y = fake_orders()
    Z = build_preprocessor(exclude=tuple(CATEGORICAL_FEATURES)).fit_transform(X, y)
    assert Z.shape[1] == len(SKEWED_FEATURES) + len(NUMERIC_FEATURES) + 1 + 2


def test_unknown_excluded_feature_is_an_error():
    with pytest.raises(ValueError, match="Unknown features"):
        build_preprocessor(exclude=("not_a_feature",))


def test_seller_late_rate_is_cross_fitted_during_training():
    # With cross-fitting, the training rows' encoded values come from other
    # folds, so they differ from re-encoding the same rows after fitting.
    X, y = fake_orders()
    pre = build_preprocessor()
    names = list(pre.fit(X, y).get_feature_names_out())
    col = names.index("seller_late_rate")
    during_fit = build_preprocessor().fit_transform(X, y)[:, col]
    after_fit = pre.transform(X)[:, col]
    assert not np.allclose(during_fit, after_fit)


def test_frequency_encoder_counts_training_values():
    enc = FrequencyEncoder("n").fit(pd.DataFrame({"s": ["a", "a", "b"]}))
    out = enc.transform(pd.DataFrame({"s": ["a", "b", "c"]})).ravel()
    assert list(out) == [2.0, 1.0, 0.0]


def test_test_set_is_guarded():
    with pytest.raises(RuntimeError, match="final evaluation"):
        load_test()
