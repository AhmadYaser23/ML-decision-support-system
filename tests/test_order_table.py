"""End-to-end test of build_order_table on a tiny hand-made dataset."""
import numpy as np
import pandas as pd
import pytest

from src.data import TARGET
from src.features import MAX_HANDLING_DAYS, build_order_table

ts = pd.Timestamp


@pytest.fixture
def tables():
    orders = pd.DataFrame({
        "order_id": ["o1", "o2", "o3"],
        "customer_id": ["c1", "c2", "c3"],
        "order_status": ["delivered", "delivered", "canceled"],
        "order_purchase_timestamp": [ts("2018-03-05 10:00"), ts("2018-03-06 22:00"), ts("2018-03-07 09:00")],
        "order_approved_at": [ts("2018-03-05 10:30")] * 3,
        "order_delivered_carrier_date": [ts("2018-03-07")] * 3,
        "order_delivered_customer_date": [ts("2018-03-20 14:00"), ts("2018-04-02 09:00"), pd.NaT],
        "order_estimated_delivery_date": [ts("2018-03-20"), ts("2018-03-30"), ts("2018-03-30")],
    })
    items = pd.DataFrame({
        "order_id": ["o1", "o1", "o2", "o3"],
        "order_item_id": [1, 2, 1, 1],
        "product_id": ["p1", "p2", "p1", "p1"],
        "seller_id": ["s1", "s2", "s1", "s1"],
        # o2's deadline is 400 days away: a data error to be clipped
        "shipping_limit_date": [ts("2018-03-08"), ts("2018-03-09"), ts("2019-04-10"), ts("2018-03-10")],
        "price": [100.0, 50.0, 100.0, 100.0],
        "freight_value": [10.0, 5.0, 20.0, 10.0],
    })
    products = pd.DataFrame({
        "product_id": ["p1", "p2"],
        "product_category_name": ["perfumaria", None],
        "product_name_lenght": [40, None],
        "product_description_lenght": [500, None],
        "product_photos_qty": [3, None],
        "product_weight_g": [300.0, 0.0],  # 0 g is a data error
        "product_length_cm": [10.0, 20.0],
        "product_height_cm": [10.0, 5.0],
        "product_width_cm": [10.0, 10.0],
    })
    customers = pd.DataFrame({
        "customer_id": ["c1", "c2", "c3"],
        "customer_unique_id": ["u1", "u2", "u3"],
        "customer_zip_code_prefix": ["01000", "20000", "01000"],
        "customer_city": ["sao paulo", "rio de janeiro", "sao paulo"],
        "customer_state": ["SP", "RJ", "SP"],
    })
    sellers = pd.DataFrame({
        "seller_id": ["s1", "s2"],
        "seller_zip_code_prefix": ["01000", "99999"],  # 99999 has no coordinates
        "seller_city": ["sao paulo", "nowhere"],
        "seller_state": ["SP", "SP"],
    })
    payments = pd.DataFrame({
        "order_id": ["o1", "o2", "o2"],
        "payment_sequential": [1, 1, 2],
        "payment_type": ["credit_card", "not_defined", "voucher"],
        "payment_installments": [3, 0, 1],  # 0 instalments is a data error
        "payment_value": [165.0, 100.0, 20.0],
    })
    geolocation = pd.DataFrame({
        "geolocation_zip_code_prefix": ["01000", "01000", "20000", "20000"],
        "geolocation_lat": [-23.55, -23.55, -22.91, 40.0],  # 40.0 is outside Brazil
        "geolocation_lng": [-46.63, -46.63, -43.17, -3.0],
        "geolocation_city": ["sao paulo", "sao paulo", "rio de janeiro", "madrid"],
        "geolocation_state": ["SP", "SP", "RJ", "RJ"],
    })
    translation = pd.DataFrame({"product_category_name": ["perfumaria"],
                                "product_category_name_english": ["perfumery"]})
    return {"orders": orders, "order_items": items, "customers": customers, "sellers": sellers,
            "products": products, "payments": payments, "reviews": pd.DataFrame(),
            "geolocation": geolocation, "category_translation": translation}


@pytest.fixture
def table(tables):
    return build_order_table(tables).set_index("order_id")


def test_only_orders_with_known_outcome(table):
    assert list(table.index) == ["o1", "o2"]


def test_target(table):
    assert table.loc["o1", TARGET] == 0  # delivered later on the promised day
    assert table.loc["o2", TARGET] == 1  # delivered 3 days after the promise


def test_basket_totals(table):
    o1 = table.loc["o1"]
    assert (o1["n_items"], o1["n_products"], o1["n_sellers"]) == (2, 2, 2)
    assert o1["price_total"] == 150.0 and o1["freight_total"] == 15.0
    assert o1["freight_ratio"] == pytest.approx(0.1)
    assert o1["volume_total_cm3"] == 1000.0 + 1000.0


def test_zero_weight_is_missing_and_makes_the_total_missing(table):
    assert np.isnan(table.loc["o1", "weight_total_g"])  # p2 weighs "0 g"
    assert table.loc["o2", "weight_total_g"] == 300.0


def test_main_item_is_the_most_expensive(table):
    o1 = table.loc["o1"]
    assert o1["category"] == "perfumery" and o1["seller_id"] == "s1"


def test_promise_and_handling_days(table):
    assert table.loc["o1", "promised_days"] == 15
    assert table.loc["o1", "handling_days"] == pytest.approx(4 - 10 / 24)  # latest deadline: 9 Mar
    assert table.loc["o2", "handling_days"] == MAX_HANDLING_DAYS  # 400 days, clipped


def test_payment_fixes(table):
    assert table.loc["o1", "payment_type"] == "credit_card"
    assert table.loc["o2", "payment_installments"] == 1  # 0 instalments fixed
    assert pd.isna(table.loc["o2", "payment_type"])  # largest payment was 'not_defined'


def test_geography(table):
    assert table.loc["o1", "same_state"] == 1
    assert table.loc["o1", "distance_km"] == pytest.approx(0, abs=0.01)
    # Rio's only valid point is used; the point "in Madrid" is discarded
    assert table.loc["o2", "distance_km"] == pytest.approx(360, abs=10)
    assert table.loc["o2", "same_state"] == 0
