"""Loading the Olist tables and defining the prediction target.

Dataset: Brazilian E-Commerce Public Dataset by Olist (Kaggle, CC BY-NC-SA 4.0).
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import DATA_PROCESSED, DATA_RAW, RANDOM_STATE, TEST_SIZE

# File for each table, and the columns we expect in it.
RAW_FILES = {
    "orders": "olist_orders_dataset.csv",
    "order_items": "olist_order_items_dataset.csv",
    "customers": "olist_customers_dataset.csv",
    "sellers": "olist_sellers_dataset.csv",
    "products": "olist_products_dataset.csv",
    "payments": "olist_order_payments_dataset.csv",
    "reviews": "olist_order_reviews_dataset.csv",
    "geolocation": "olist_geolocation_dataset.csv",
    "category_translation": "product_category_name_translation.csv",
}

EXPECTED_COLUMNS = {
    "orders": [
        "order_id", "customer_id", "order_status", "order_purchase_timestamp",
        "order_approved_at", "order_delivered_carrier_date",
        "order_delivered_customer_date", "order_estimated_delivery_date",
    ],
    "order_items": [
        "order_id", "order_item_id", "product_id", "seller_id",
        "shipping_limit_date", "price", "freight_value",
    ],
    "customers": [
        "customer_id", "customer_unique_id", "customer_zip_code_prefix",
        "customer_city", "customer_state",
    ],
    "sellers": ["seller_id", "seller_zip_code_prefix", "seller_city", "seller_state"],
    "products": [
        # "lenght" is misspelled in the original dataset.
        "product_id", "product_category_name", "product_name_lenght",
        "product_description_lenght", "product_photos_qty", "product_weight_g",
        "product_length_cm", "product_height_cm", "product_width_cm",
    ],
    "payments": [
        "order_id", "payment_sequential", "payment_type",
        "payment_installments", "payment_value",
    ],
    "reviews": [
        "review_id", "order_id", "review_score", "review_comment_title",
        "review_comment_message", "review_creation_date", "review_answer_timestamp",
    ],
    "geolocation": [
        "geolocation_zip_code_prefix", "geolocation_lat", "geolocation_lng",
        "geolocation_city", "geolocation_state",
    ],
    "category_translation": ["product_category_name", "product_category_name_english"],
}

# Columns stored as text that are really timestamps.
DATE_COLUMNS = {
    "orders": [
        "order_purchase_timestamp", "order_approved_at",
        "order_delivered_carrier_date", "order_delivered_customer_date",
        "order_estimated_delivery_date",
    ],
    "order_items": ["shipping_limit_date"],
    "reviews": ["review_creation_date", "review_answer_timestamp"],
}

# Zip code prefixes keep their leading zeros, so read them as text.
TEXT_COLUMNS = {
    "customers": ["customer_zip_code_prefix"],
    "sellers": ["seller_zip_code_prefix"],
    "geolocation": ["geolocation_zip_code_prefix"],
}

TARGET = "is_late"
SPLIT_FILE = DATA_PROCESSED / "split.csv"


def load_table(name: str, data_dir: Path = DATA_RAW) -> pd.DataFrame:
    """Read one raw table, with dates parsed and zip prefixes kept as text."""
    path = Path(data_dir) / RAW_FILES[name]
    return pd.read_csv(
        path,
        # utf-8-sig drops the invisible byte-order mark some of the files start with
        encoding="utf-8-sig",
        parse_dates=DATE_COLUMNS.get(name, []),
        dtype={col: str for col in TEXT_COLUMNS.get(name, [])},
    )


def load_all(data_dir: Path = DATA_RAW) -> dict[str, pd.DataFrame]:
    """Read every raw table into a dict keyed by table name."""
    return {name: load_table(name, data_dir) for name in RAW_FILES}


def add_target(orders: pd.DataFrame) -> pd.DataFrame:
    """Keep the orders whose outcome is known and label each one late or not.

    Population: orders with status "delivered" and a recorded delivery date.
    Cancelled or unavailable orders never arrived, so "late" is undefined for them.

    Late: delivered on a calendar day after the estimated delivery day. The
    estimate is a date (stored as midnight) while delivery has a time, so we
    compare days: an order delivered at 15:00 on the promised day is on time.
    """
    known = orders[
        (orders["order_status"] == "delivered")
        & orders["order_delivered_customer_date"].notna()
    ].copy()
    delivered_day = known["order_delivered_customer_date"].dt.normalize()
    promised_day = known["order_estimated_delivery_date"].dt.normalize()
    known[TARGET] = (delivered_day > promised_day).astype(int)
    return known


def make_split(labelled: pd.DataFrame) -> pd.DataFrame:
    """Assign each labelled order to "train" or "test" (stratified, fixed seed).

    Stratifying keeps the same late rate in both parts. Sorting by order_id
    first makes the result independent of the row order of the input file.
    The test set is not looked at again until the final evaluation.
    """
    ids = labelled.sort_values("order_id")[["order_id", TARGET]].reset_index(drop=True)
    _, test_ids = train_test_split(
        ids["order_id"], test_size=TEST_SIZE, stratify=ids[TARGET],
        random_state=RANDOM_STATE,
    )
    split = ids[["order_id"]].copy()
    split["split"] = np.where(split["order_id"].isin(set(test_ids)), "test", "train")
    return split


def load_split() -> pd.DataFrame:
    """Read the saved train/test assignment."""
    return pd.read_csv(SPLIT_FILE)
