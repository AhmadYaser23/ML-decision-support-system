"""Build one row per order, using only information known at checkout.

The raw data has one row per item, payment, etc. The model predicts per
order, so everything is combined here into a single order-level table.
Columns recorded after checkout (delivery dates, status, reviews) are never
used as features; see reports/problem_statement.md, section 7.
"""
import numpy as np
import pandas as pd

from src.data import TARGET, add_target

# Rough bounding box of Brazil. A few geolocation points fall outside it
# (data-entry errors) and would distort the distance feature.
BRAZIL_LAT = (-34.0, 5.5)
BRAZIL_LNG = (-74.0, -34.0)

EARTH_RADIUS_KM = 6371.0

# Data-error rules found in the exploratory analysis (notebooks/01_eda.ipynb, 2.3).
# They are fixed rules, not learned from data, so they cannot leak information.
MAX_HANDLING_DAYS = 60  # a few seller deadlines are up to 1,052 days away: data errors


def zip_coordinates(geolocation: pd.DataFrame) -> pd.DataFrame:
    """One latitude/longitude per zip code prefix: the mean of its points.

    The raw table has many points per prefix (and exact duplicate rows);
    averaging gives one representative location per prefix.
    """
    inside = geolocation["geolocation_lat"].between(*BRAZIL_LAT) & geolocation[
        "geolocation_lng"
    ].between(*BRAZIL_LNG)
    return (
        geolocation[inside]
        .groupby("geolocation_zip_code_prefix")[["geolocation_lat", "geolocation_lng"]]
        .mean()
        .rename(columns={"geolocation_lat": "lat", "geolocation_lng": "lng"})
    )


def haversine_km(lat1, lng1, lat2, lng2):
    """Great-circle distance in km between two points (works on arrays)."""
    lat1, lng1, lat2, lng2 = map(np.radians, (lat1, lng1, lat2, lng2))
    a = (
        np.sin((lat2 - lat1) / 2) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin((lng2 - lng1) / 2) ** 2
    )
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))


def clean_products(products: pd.DataFrame) -> pd.DataFrame:
    """Treat a weight of 0 g as missing: no product weighs nothing."""
    products = products.copy()
    products["product_weight_g"] = products["product_weight_g"].replace(0, np.nan)
    return products


def clean_payments(payments: pd.DataFrame) -> pd.DataFrame:
    """Fix impossible payment values: 0 instalments means 1; 'not_defined' is missing."""
    payments = payments.copy()
    payments["payment_installments"] = payments["payment_installments"].clip(lower=1)
    payments["payment_type"] = payments["payment_type"].replace("not_defined", np.nan)
    return payments


def _items_with_details(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Order items joined with their product and seller details."""
    products = clean_products(tables["products"]).merge(
        tables["category_translation"], on="product_category_name", how="left"
    )
    # English name if translated, else the Portuguese one, else "unknown".
    products["category"] = (
        products["product_category_name_english"]
        .fillna(products["product_category_name"])
        .fillna("unknown")
    )
    products["volume_cm3"] = (
        products["product_length_cm"] * products["product_height_cm"] * products["product_width_cm"]
    )
    items = tables["order_items"].merge(products, on="product_id", how="left")
    return items.merge(tables["sellers"], on="seller_id", how="left")


def _sum_or_nan(values: pd.Series, groups: pd.Series) -> pd.Series:
    """Sum per group, but NaN if any value in the group is missing."""
    total = values.groupby(groups).sum()
    any_missing = values.isna().groupby(groups).any()
    return total.mask(any_missing)


def build_order_table(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One row per delivered order: checkout-time features plus the target."""
    orders = add_target(tables["orders"])
    items = _items_with_details(tables)
    by_order = items["order_id"]

    # Totals over all items in the order.
    totals = items.groupby("order_id").agg(
        n_items=("order_item_id", "size"),
        n_products=("product_id", "nunique"),
        n_sellers=("seller_id", "nunique"),
        price_total=("price", "sum"),
        freight_total=("freight_value", "sum"),
        shipping_limit_date=("shipping_limit_date", "max"),
    )
    totals["weight_total_g"] = _sum_or_nan(items["product_weight_g"], by_order)
    totals["volume_total_cm3"] = _sum_or_nan(items["volume_cm3"], by_order)

    # The most expensive item stands for the order's category and seller.
    main = (
        items.sort_values(["order_id", "price", "order_item_id"], ascending=[True, False, True])
        .drop_duplicates("order_id")
        .set_index("order_id")[
            ["category", "seller_id", "seller_state", "seller_zip_code_prefix",
             "product_photos_qty", "product_description_lenght"]
        ]
        .rename(columns={"product_description_lenght": "product_description_length"})
    )

    # Payment: method of the largest payment, and the most instalments used.
    payments = clean_payments(tables["payments"])
    main_payment = (
        payments.sort_values(["order_id", "payment_value"], ascending=[True, False])
        .drop_duplicates("order_id")
        .set_index("order_id")[["payment_type"]]
    )
    installments = payments.groupby("order_id")["payment_installments"].max()

    customers = tables["customers"].set_index("customer_id")[
        ["customer_state", "customer_zip_code_prefix"]
    ]

    df = (
        orders[["order_id", "customer_id", "order_purchase_timestamp",
                "order_estimated_delivery_date", TARGET]]
        .join(customers, on="customer_id")
        .join(totals, on="order_id", how="inner")  # orders with no items are dropped
        .join(main, on="order_id")
        .join(main_payment, on="order_id")
        .join(installments, on="order_id")
    )

    purchase = df["order_purchase_timestamp"]
    df["purchase_month"] = purchase.dt.month
    df["purchase_weekday"] = purchase.dt.day_of_week  # 0 = Monday
    df["purchase_hour"] = purchase.dt.hour
    # Days between purchase and the delivery date promised to the customer.
    df["promised_days"] = (
        df["order_estimated_delivery_date"].dt.normalize() - purchase.dt.normalize()
    ).dt.days
    # Days the seller has to hand the order to the carrier.
    df["handling_days"] = (
        (df["shipping_limit_date"] - purchase).dt.total_seconds() / 86400
    ).clip(upper=MAX_HANDLING_DAYS)
    df["freight_ratio"] = df["freight_total"] / df["price_total"]
    df["same_state"] = (df["customer_state"] == df["seller_state"]).astype(int)

    coords = zip_coordinates(tables["geolocation"])
    cust = coords.reindex(df["customer_zip_code_prefix"]).to_numpy()
    sell = coords.reindex(df["seller_zip_code_prefix"]).to_numpy()
    df["distance_km"] = haversine_km(cust[:, 0], cust[:, 1], sell[:, 0], sell[:, 1])

    columns = [
        "order_id", "order_purchase_timestamp",
        # time of purchase
        "purchase_month", "purchase_weekday", "purchase_hour",
        # the promise and the seller's deadline
        "promised_days", "handling_days",
        # basket
        "n_items", "n_products", "n_sellers", "price_total", "freight_total",
        "freight_ratio", "weight_total_g", "volume_total_cm3",
        # main product
        "category", "product_photos_qty", "product_description_length",
        # seller and geography
        "seller_id", "customer_state", "seller_state", "same_state", "distance_km",
        # payment
        "payment_type", "payment_installments",
        TARGET,
    ]
    return df[columns].reset_index(drop=True)
