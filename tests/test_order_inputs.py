"""Tests for turning app inputs into checked model rows, and for the explanations."""
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from src.explain import average_log_odds, contributions, effect_in_points, input_of, logit
from src.order_inputs import (INPUTS, build_reference, describe_input, estimate_distance, load_reference,
                              make_order, order_notes, order_problems, range_warnings, save_reference)
from src.pipeline import build_pipeline
from tests.fakes import fake_orders


@pytest.fixture(scope="module")
def fitted():
    X, y = fake_orders(n=600)
    X["order_purchase_timestamp"] = pd.date_range("2017-01-01", periods=len(X), freq="h")
    model = build_pipeline(LogisticRegression(max_iter=2000)).fit(X, y)
    return X, y, model, build_reference(X, y, model)


def test_reference_round_trips_and_matches_the_model(fitted, tmp_path):
    X, y, model, reference = fitted
    save_reference(reference, directory=tmp_path)
    loaded = load_reference(directory=tmp_path)
    assert loaded["orders"] == len(X)
    assert loaded["model_columns"] == list(model[:-1].get_feature_names_out())
    assert len(loaded["column_means"]) == len(loaded["model_columns"])
    assert set(loaded["sellers"]) == set(X["seller_id"])


def test_make_order_derives_inputs_and_fills_defaults(fitted):
    *_, model, reference = fitted
    order = make_order({"customer_state": "RJ", "seller_state": "SP", "promised_days": 10,
                        "price_total": 100.0, "freight_total": 25.0,
                        "purchased_at": "2018-03-07 14:30"}, reference)
    row = order.iloc[0]
    assert set(INPUTS) <= set(order.columns)
    assert row["same_state"] == 0 and row["freight_ratio"] == pytest.approx(0.25)
    assert row["purchase_weekday"] == 2 and row["purchase_hour"] == 14  # a Wednesday
    assert row["distance_km"] == estimate_distance("SP", "RJ", reference)
    assert row["handling_days"] == reference["ranges"]["handling_days"]["median"]
    assert pd.isna(row["seller_id"])
    assert 0 <= model.predict_proba(order)[0, 1] <= 1


def test_known_seller_sets_the_seller_state(fitted):
    *_, reference = fitted
    seller = next(iter(reference["sellers"]))
    row = make_order({"customer_state": "SP", "seller_id": seller, "seller_state": "AC", "promised_days": 20},
                     reference).iloc[0]
    assert row["seller_state"] == reference["sellers"][seller]["state"]
    assert row["same_state"] == int(row["seller_state"] == "SP")
    assert "orders in the training data" in order_notes(row, reference)[0]


def test_a_given_distance_is_kept(fitted):
    *_, reference = fitted
    row = make_order({"customer_state": "SP", "seller_state": "SP", "promised_days": 20, "distance_km": 12.5},
                     reference).iloc[0]
    assert row["distance_km"] == 12.5


def test_problems_block_scoring(fitted):
    X, *_ , reference = fitted
    orders = X[INPUTS].head(5).astype(object).copy()
    orders.loc[0, "customer_state"] = np.nan
    orders.loc[1, "distance_km"] = "far"
    orders.loc[2, "price_total"] = -3
    orders.loc[3, "seller_state"] = "XX"
    problems = order_problems(orders)
    assert "Customer state is required" in problems[0]
    assert "Distance is not a number" in problems[1]
    assert "Price is negative" in problems[2]
    assert "not a Brazilian state code" in problems[3]
    assert problems[4] == ""


def test_out_of_range_values_only_warn(fitted):
    X, *_ , reference = fitted
    orders = X[INPUTS].head(2).copy()
    orders.loc[0, "promised_days"] = reference["ranges"]["promised_days"]["max"] + 100
    assert order_problems(orders)[0] == ""
    warnings = range_warnings(orders, reference)
    assert "Promised delivery days is outside the training range" in warnings[0]
    assert warnings[1] == ""


def test_notes_for_new_seller_rare_state_and_new_category(fitted):
    *_, reference = fitted
    row = make_order({"customer_state": "AL", "seller_state": "SP", "promised_days": 20,
                      "seller_id": "never seen", "category": "brand_new"}, reference).iloc[0]
    notes = " ".join(order_notes(row, reference))
    assert "New or unknown seller" in notes
    assert "Alagoas (AL)" in notes  # 0.2% of the fake orders
    assert "category is new" in notes


def test_every_input_can_be_described(fitted):
    *_, reference = fitted
    row = make_order({"customer_state": "RJ", "seller_state": "SP", "promised_days": 10,
                      "category": "toys", "payment_type": "boleto"}, reference).iloc[0]
    for column in INPUTS:
        text = describe_input(column, row, reference)
        assert isinstance(text, str) and text and "nan" not in text.lower()


def test_contributions_add_up_to_the_score(fitted):
    X, _, model, reference = fitted
    C = contributions(model, X, reference["column_means"])
    assert set(C.columns) <= set(INPUTS)
    assert "customer_state" in C.columns and "seller_id" in C.columns
    scores = model.predict_proba(X)[:, 1]
    rebuilt = average_log_odds(model, reference["column_means"]) + C.sum(axis=1)
    np.testing.assert_allclose(rebuilt, logit(scores), atol=1e-9)


def test_effect_in_points_has_the_sign_of_the_contribution():
    effects = effect_in_points([0.3, 0.3, 0.3], [0.5, 0.0, -0.5])
    assert effects[0] > 0 and effects[1] == pytest.approx(0) and effects[2] < 0


def test_model_columns_map_to_inputs():
    assert input_of("customer_state_SP") == "customer_state"
    assert input_of("seller_late_rate") == input_of("seller_order_count") == "seller_id"
    assert input_of("distance_km") == "distance_km"
