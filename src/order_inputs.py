"""From what a user enters to a checked model input row (Step 12, the app).

The app asks for an order in plain terms: states, promised days, price and so
on. This module adds the inputs the model derives from them (same state,
freight share, distance, purchase weekday and hour), and checks every value
against what the model saw in training. The robustness tests (Step 11,
notebooks/09_robustness.ipynb) showed why:

- a missing customer state is read as one of the rare remote states, so the
  states and the promised days are required;
- values outside the training range give scores with no support in the data;
- text in a number field or a missing column makes the model fail.

order_problems() lists what stops an order from being scored; range_warnings()
lists numbers outside the training range, which are scored with a warning.

The reference data the app needs (ranges, lists of values, sellers, typical
distances between states, column averages for the explanation) is computed
once from the training set by build_reference() and saved next to the model,
so the app runs without the raw dataset.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import MODELS_DIR
from src.pipeline import output_features

REFERENCE_FILE = "app_reference.json"

NUMERIC_INPUTS = [
    "promised_days", "handling_days", "n_items", "n_products", "n_sellers", "price_total",
    "freight_total", "freight_ratio", "weight_total_g", "volume_total_cm3", "product_photos_qty",
    "product_description_length", "distance_km", "payment_installments", "same_state",
    "purchase_weekday", "purchase_hour",
]
CATEGORY_INPUTS = ["customer_state", "seller_state", "category", "payment_type", "seller_id"]
INPUTS = NUMERIC_INPUTS + CATEGORY_INPUTS
REQUIRED = ["customer_state", "seller_state", "promised_days"]

# A state with fewer training orders than this share gets a note: the model
# has little to go on there (Step 11, unseen regions).
RARE_SHARE = 0.01
# Distances between two states are taken from past orders when there are enough.
MIN_PAIR_ORDERS = 5

STATE_NAMES = {
    "AC": "Acre", "AL": "Alagoas", "AM": "Amazonas", "AP": "Amapá", "BA": "Bahia", "CE": "Ceará",
    "DF": "Federal District", "ES": "Espírito Santo", "GO": "Goiás", "MA": "Maranhão",
    "MG": "Minas Gerais", "MS": "Mato Grosso do Sul", "MT": "Mato Grosso", "PA": "Pará",
    "PB": "Paraíba", "PE": "Pernambuco", "PI": "Piauí", "PR": "Paraná", "RJ": "Rio de Janeiro",
    "RN": "Rio Grande do Norte", "RO": "Rondônia", "RR": "Roraima", "RS": "Rio Grande do Sul",
    "SC": "Santa Catarina", "SE": "Sergipe", "SP": "São Paulo", "TO": "Tocantins",
}
PAYMENT_NAMES = {"credit_card": "Credit card", "boleto": "Boleto (bank slip)",
                 "voucher": "Voucher", "debit_card": "Debit card"}

# How each input is named in messages to the user.
LABELS = {
    "promised_days": "Promised delivery days", "handling_days": "Days the seller has to ship",
    "n_items": "Items", "n_products": "Different products", "n_sellers": "Sellers",
    "price_total": "Price", "freight_total": "Shipping cost", "freight_ratio": "Shipping cost ÷ price",
    "weight_total_g": "Weight", "volume_total_cm3": "Package volume", "product_photos_qty": "Photos",
    "product_description_length": "Description length", "distance_km": "Distance",
    "payment_installments": "Instalments", "same_state": "Same state", "purchase_weekday": "Purchase weekday",
    "purchase_hour": "Purchase hour", "customer_state": "Customer state", "seller_state": "Seller state",
    "category": "Product category", "payment_type": "Payment type", "seller_id": "Seller",
}


def state_label(code) -> str:
    return f"{STATE_NAMES[code]} ({code})" if code in STATE_NAMES else str(code)


def category_label(category) -> str:
    return str(category).replace("_", " ").capitalize()


# ----------------------------------------------------------------- reference data

def build_reference(X: pd.DataFrame, y: pd.Series, pipeline) -> dict:
    """Everything the app needs from the training data, as plain JSON types."""
    numeric = X[NUMERIC_INPUTS].astype(float)
    sellers = (pd.DataFrame({"seller": X["seller_id"], "state": X["seller_state"], "late": y.to_numpy()})
               .groupby("seller").agg(state=("state", lambda s: s.mode().iat[0]), orders=("late", "size"),
                                      late_rate=("late", "mean"))
               .sort_values("orders", ascending=False))
    pairs = X.groupby(["seller_state", "customer_state"])["distance_km"].agg(["median", "size"])
    pairs = pairs[pairs["size"] >= MIN_PAIR_ORDERS]
    Z = pd.DataFrame(pipeline[:-1].transform(X), columns=output_features(pipeline))
    return {
        "orders": int(len(X)),
        "late_rate": float(y.mean()),
        "first_purchase": str(X["order_purchase_timestamp"].min().date()),
        "last_purchase": str(X["order_purchase_timestamp"].max().date()),
        "ranges": {c: {"min": float(numeric[c].min()), "max": float(numeric[c].max()),
                       "median": float(numeric[c].median())} for c in NUMERIC_INPUTS},
        "counts": {c: {str(k): int(v) for k, v in X[c].value_counts().items()}
                   for c in ["customer_state", "seller_state", "category", "payment_type"]},
        "sellers": {seller: {"state": row.state, "orders": int(row.orders), "late_rate": round(float(row.late_rate), 4)}
                    for seller, row in sellers.iterrows()},
        "distance": {
            "pairs": {f"{s}>{c}": round(float(d), 1) for (s, c), d in pairs["median"].items()},
            "by_customer_state": {str(k): round(float(v), 1)
                                  for k, v in X.groupby("customer_state")["distance_km"].median().items()},
            "overall": round(float(X["distance_km"].median()), 1),
        },
        "model_columns": list(Z.columns),
        "column_means": [float(v) for v in Z.mean()],
    }


def save_reference(reference: dict, directory: Path = MODELS_DIR) -> Path:
    path = Path(directory) / REFERENCE_FILE
    path.write_text(json.dumps(reference, indent=1, ensure_ascii=False))
    return path


def load_reference(directory: Path = MODELS_DIR) -> dict:
    return json.loads((Path(directory) / REFERENCE_FILE).read_text())


# ----------------------------------------------------------------- building an order

def estimate_distance(seller_state, customer_state, reference: dict) -> float | None:
    """Typical distance in past orders between the two states, or None if unknown."""
    if seller_state is None or customer_state is None:
        return None
    distance = reference["distance"]
    return distance["pairs"].get(f"{seller_state}>{customer_state}",
                                 distance["by_customer_state"].get(customer_state, distance["overall"]))


def make_order(values: dict, reference: dict) -> pd.DataFrame:
    """One model input row from the values a user entered.

    Required: customer_state, seller_state, promised_days. Everything else
    falls back to the training median (numbers) or to "not given" (category,
    payment type). A known seller_id fills in the seller's state. Derived:
    same_state, freight_ratio, distance_km (when not given), and the purchase
    weekday and hour (from `purchased_at`, default now).
    """
    medians = {c: r["median"] for c, r in reference["ranges"].items()}
    get = lambda key: values.get(key) if values.get(key) is not None else medians.get(key)

    seller = values.get("seller_id")
    seller_state = values.get("seller_state")
    if seller in reference["sellers"]:
        seller_state = reference["sellers"][seller]["state"]
    customer_state = values.get("customer_state")
    purchased = pd.Timestamp(values.get("purchased_at") or pd.Timestamp.now()).floor("s")
    price, freight = get("price_total"), get("freight_total")
    distance = values.get("distance_km")
    if distance is None:
        distance = estimate_distance(seller_state, customer_state, reference)

    row = {
        "order_id": values.get("order_id", "entered in the app"),
        "order_purchase_timestamp": purchased,
        "purchase_weekday": purchased.day_of_week,
        "purchase_hour": purchased.hour,
        "promised_days": values.get("promised_days"),
        "handling_days": get("handling_days"),
        "n_items": get("n_items"), "n_products": get("n_products"), "n_sellers": get("n_sellers"),
        "price_total": price, "freight_total": freight,
        "freight_ratio": freight / price if price else np.nan,
        "weight_total_g": get("weight_total_g"), "volume_total_cm3": get("volume_total_cm3"),
        "category": values.get("category"),
        "product_photos_qty": get("product_photos_qty"),
        "product_description_length": get("product_description_length"),
        "seller_id": seller,
        "customer_state": customer_state, "seller_state": seller_state,
        "same_state": int(customer_state == seller_state) if customer_state and seller_state else np.nan,
        "distance_km": distance,
        "payment_type": values.get("payment_type"),
        "payment_installments": get("payment_installments"),
    }
    order = pd.DataFrame([row])
    for column in NUMERIC_INPUTS:
        order[column] = pd.to_numeric(order[column], errors="coerce").astype(float)
    for column in CATEGORY_INPUTS:
        order[column] = order[column].astype(object).where(order[column].notna(), np.nan)
    return order


# ----------------------------------------------------------------- checking orders

def missing_columns(X: pd.DataFrame) -> list[str]:
    """Model inputs absent from a table of orders (the model cannot score it)."""
    return [c for c in INPUTS if c not in X.columns]


def order_problems(X: pd.DataFrame) -> pd.Series:
    """Problems that stop each order from being scored ("" when there are none).

    A required value missing, text or a negative number in a number field,
    or a state code that does not exist.
    """
    problems = pd.Series([[] for _ in range(len(X))], index=X.index)

    def add(mask, message):
        for i in X.index[np.asarray(mask, dtype=bool)]:
            problems[i].append(message)

    for column in REQUIRED:
        add(X[column].isna(), f"{LABELS[column]} is required")
    for column in NUMERIC_INPUTS:
        number = pd.to_numeric(X[column], errors="coerce")
        add(X[column].notna() & number.isna(), f"{LABELS[column]} is not a number")
        add(number < 0, f"{LABELS[column]} is negative")
    for column in ["customer_state", "seller_state"]:
        add(X[column].notna() & ~X[column].isin(STATE_NAMES), f"{LABELS[column]} is not a Brazilian state code")
    return problems.map("; ".join)


def range_warnings(X: pd.DataFrame, reference: dict) -> pd.Series:
    """Numbers outside the range of the training data ("" when there are none).

    The order can still be scored, but the model has no examples like it, so
    the score rests on extrapolation (Step 11, failure cases).
    """
    warnings = pd.Series([[] for _ in range(len(X))], index=X.index)
    for column in NUMERIC_INPUTS:
        number = pd.to_numeric(X[column], errors="coerce")
        low, high = reference["ranges"][column]["min"], reference["ranges"][column]["max"]
        for i in X.index[((number < low) | (number > high)).to_numpy()]:
            warnings[i].append(f"{LABELS[column]} is outside the training range ({low:,.4g} to {high:,.4g})")
    return warnings.map("; ".join)


def order_notes(order: pd.Series, reference: dict) -> list[str]:
    """Things the user should know about how the model sees this order."""
    notes = []
    seller = order.get("seller_id")
    if isinstance(seller, str) and seller in reference["sellers"]:
        info = reference["sellers"][seller]
        notes.append(f"This seller had {info['orders']:,} orders in the training data, "
                     f"{info['late_rate']:.0%} of them late.")
    else:
        notes.append("New or unknown seller: the model uses the average record of all sellers.")
    counts = reference["counts"]["customer_state"]
    state = order.get("customer_state")
    if state in STATE_NAMES and counts.get(state, 0) < RARE_SHARE * reference["orders"]:
        notes.append(f"Only {counts.get(state, 0):,} training orders went to {state_label(state)}: "
                     "the estimate is less certain there.")
    category = order.get("category")
    if isinstance(category, str) and category not in reference["counts"]["category"]:
        notes.append("This product category is new to the model; it is treated like the rare categories.")
    return notes


def describe_input(column: str, order: pd.Series, reference: dict) -> str:
    """One input of an order in plain words, for the explanation of its score."""
    value = order.get(column)
    if column != "seller_id" and (value is None or (isinstance(value, float) and np.isnan(value))):
        return f"{LABELS[column]} not given"
    number = lambda v, unit="": f"{v:,.0f}{unit}"
    if column == "promised_days":
        return f"Delivery promised in {value:.0f} days"
    if column == "handling_days":
        return f"Seller has {value:.0f} days to ship"
    if column == "customer_state":
        return f"Customer in {state_label(value)}"
    if column == "seller_state":
        return f"Seller in {state_label(value)}"
    if column == "same_state":
        return "Customer and seller in the same state" if value == 1 else "Customer and seller in different states"
    if column == "distance_km":
        return f"About {number(value, ' km')} from seller to customer"
    if column == "seller_id":
        if isinstance(value, str) and value in reference["sellers"]:
            info = reference["sellers"][value]
            return f"Seller's record: {info['late_rate']:.0%} late over {info['orders']:,} orders"
        return "New or unknown seller"
    if column == "category":
        return f"Category: {category_label(value)}"
    if column == "payment_type":
        return f"Paid by {PAYMENT_NAMES.get(value, str(value)).lower()}"
    if column == "payment_installments":
        return f"{value:.0f} instalment{'s' if value != 1 else ''}"
    if column == "price_total":
        return f"Price R$ {value:,.2f}"
    if column == "freight_total":
        return f"Shipping cost R$ {value:,.2f}"
    if column == "freight_ratio":
        return f"Shipping is {value:.0%} of the price"
    if column == "weight_total_g":
        return f"Weight {number(value, ' g')}"
    if column == "volume_total_cm3":
        return f"Package volume {number(value, ' cm³')}"
    if column in ("n_items", "n_products", "n_sellers"):
        noun = {"n_items": "item", "n_products": "different product", "n_sellers": "seller"}[column]
        return f"{value:.0f} {noun}{'s' if value != 1 else ''}"
    if column == "product_photos_qty":
        return f"{value:.0f} product photo{'s' if value != 1 else ''}"
    if column == "product_description_length":
        return f"Product description of {number(value)} characters"
    if column == "purchase_hour":
        return f"Bought at {value:02.0f}:00"
    if column == "purchase_weekday":
        days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        return f"Bought on a {days[int(value)]}"
    return f"{LABELS.get(column, column)}: {value}"


if __name__ == "__main__":
    # python -m src.order_inputs: rebuild the app's reference data after the model is saved.
    from src.dataset import load_train
    from src.model_io import load_model

    X_train, y_train = load_train()
    model, _ = load_model()
    print(f"Saved {save_reference(build_reference(X_train, y_train, model))}")
