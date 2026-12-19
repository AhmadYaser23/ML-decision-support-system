"""Tests for the target definition in src/data.py."""
import pandas as pd

from src.data import TARGET, add_target


def make_orders(rows):
    df = pd.DataFrame(
        rows,
        columns=["order_id", "order_status", "order_delivered_customer_date",
                 "order_estimated_delivery_date"],
    )
    for col in ["order_delivered_customer_date", "order_estimated_delivery_date"]:
        df[col] = pd.to_datetime(df[col])
    return df


def label_of(result, order_id):
    return result.set_index("order_id").loc[order_id, TARGET]


def test_delivered_later_on_the_promised_day_is_on_time():
    orders = make_orders([("a", "delivered", "2018-03-10 15:30", "2018-03-10")])
    assert label_of(add_target(orders), "a") == 0


def test_delivered_the_day_after_the_promise_is_late():
    orders = make_orders([("a", "delivered", "2018-03-11 00:05", "2018-03-10")])
    assert label_of(add_target(orders), "a") == 1


def test_delivered_early_is_on_time():
    orders = make_orders([("a", "delivered", "2018-03-02 09:00", "2018-03-10")])
    assert label_of(add_target(orders), "a") == 0


def test_orders_with_unknown_outcome_are_excluded():
    orders = make_orders([
        ("delivered", "delivered", "2018-03-02 09:00", "2018-03-10"),
        ("cancelled", "canceled", None, "2018-03-10"),
        ("no_date", "delivered", None, "2018-03-10"),
        ("shipped", "shipped", None, "2018-03-10"),
    ])
    assert list(add_target(orders)["order_id"]) == ["delivered"]
