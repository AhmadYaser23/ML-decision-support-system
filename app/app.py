"""Late Delivery Check: the decision support app (Step 12).

Run from the project folder:

    streamlit run app/app.py

Three tabs:
  Check an order      one order in, its chance of late delivery, the decision at
                      the chosen cost ratio, and the inputs that drive it
  Check many orders   a CSV of orders in, ranked by risk, with a contact budget
  About the model     how well it works and where it fails

The model, its card and the app's reference data are read from models/.
"""
import sys
from datetime import date, datetime, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import streamlit as st

from src.explain import contributions, effect_in_points
from src.model_io import load_model
from src.order_inputs import (CATEGORY_INPUTS, INPUTS, NUMERIC_INPUTS, PAYMENT_NAMES, STATE_NAMES,
                              category_label, describe_input, estimate_distance, load_reference, make_order,
                              missing_columns, order_notes, order_problems, range_warnings, state_label)
from src.pipeline import output_features

SAMPLE_FILE = Path(__file__).with_name("sample_orders.csv")
NEW_SELLER = "new seller"

st.set_page_config(page_title="Late Delivery Check", page_icon=":material/local_shipping:", layout="wide")

# Layout only: a readable line length on wide screens, and the tighter tracking
# Apple uses for large titles. Colours, fonts and corners come from the theme
# in .streamlit/config.toml.
st.html("""
<style>
  [data-testid="stMainBlockContainer"] { max-width: 1180px; padding-top: 2.75rem; padding-bottom: 4rem; }
  h1 { letter-spacing: -0.022em; }
  h2, h3 { letter-spacing: -0.012em; }
  [data-testid="stMainBlockContainer"] hr { margin: 0.5rem 0; }
  [data-testid="stSidebar"] hr { margin: 1rem 0; }
</style>
""")


@st.cache_resource
def load_resources():
    model, card = load_model()
    reference = load_reference()
    if reference["model_columns"] != output_features(model):
        raise RuntimeError("models/app_reference.json does not match the saved model. "
                           "Rebuild it with: python -m src.order_inputs")
    return model, card, reference


model, card, reference = load_resources()
AVERAGE = reference["late_rate"]
RANGES = reference["ranges"]
THRESHOLDS = {5: card["threshold"],
              7: card["thresholds_by_cost_ratio"]["7:1"]["threshold"],
              10: card["thresholds_by_cost_ratio"]["10:1"]["threshold"]}
LEVELS = {
    "high": {"label": "Contact the customer", "icon": ":material/error:", "color": "red", "dot": "#FF3B30"},
    "elevated": {"label": "Above-average risk", "icon": ":material/warning:", "color": "orange", "dot": "#FF9500"},
    "low": {"label": "Lower than average risk", "icon": ":material/check_circle:", "color": "green", "dot": "#34C759"},
}


def pct(p: float) -> str:
    return "under 1%" if p < 0.005 else f"{p:.0%}"


def risk_level(score: float, threshold: float) -> str:
    if score >= threshold:
        return "high"
    return "elevated" if score >= AVERAGE else "low"


def score_orders(X: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(X)[:, 1]


def effects(X: pd.DataFrame, scores: np.ndarray) -> pd.DataFrame:
    """Points each input adds to (or takes from) each order's chance, against an average order."""
    C = contributions(model, X, reference["column_means"])
    return pd.DataFrame(effect_in_points(scores[:, None], C.to_numpy()), index=C.index, columns=C.columns)


def gauge(score: float, threshold: float, level: str) -> str:
    """A bar from 0% to 50% (100% for higher scores): green below the average order, orange up to the
    threshold, red above it, with a dot for this order. Decorative: the text next to it says the same."""
    top = 0.5 if score <= 0.47 else 1.0
    at = lambda p: min(p / top, 1.0) * 100
    return f"""
<div aria-hidden="true" style="margin: 0.25rem 0 0.5rem; font-size: 0.8rem;">
  <div style="position: relative; height: 1.4em; margin-bottom: 0.2rem; opacity: 0.72;">
    <span style="position: absolute; left: calc({at(AVERAGE):.2f}% - 1px); white-space: nowrap;
                 padding-left: 0.35rem; border-left: 1px solid currentColor;">average order {pct(AVERAGE)}</span>
  </div>
  <div style="position: relative; height: 22px;">
    <div style="position: absolute; top: 6px; left: 0; right: 0; height: 10px; border-radius: 5px;
                overflow: hidden; display: flex;">
      <div style="width: {at(AVERAGE):.2f}%; background: rgba(52,199,89,0.38);"></div>
      <div style="width: {at(threshold) - at(AVERAGE):.2f}%; background: rgba(255,149,0,0.38);"></div>
      <div style="flex: 1; background: rgba(255,59,48,0.38);"></div>
    </div>
    <div style="position: absolute; top: 1px; left: calc({at(score):.2f}% - 10px); width: 20px; height: 20px;
                border-radius: 50%; background: {LEVELS[level]['dot']};
                box-shadow: 0 0 0 3px rgba(255,255,255,0.95), 0 1px 4px rgba(0,0,0,0.35);"></div>
  </div>
  <div style="position: relative; height: 1.4em; margin-top: 0.3rem; opacity: 0.72;">
    <span style="position: absolute; left: 0;">0%</span>
    <span style="position: absolute; left: calc({at(threshold):.2f}% - 1px); white-space: nowrap;
                 padding-left: 0.35rem; border-left: 1px solid currentColor;">contact from {pct(threshold)}</span>
    <span style="position: absolute; right: 0;">{top:.0%}</span>
  </div>
</div>"""


# ----------------------------------------------------------------- sidebar: the decision rule

with st.sidebar:
    st.subheader("Decision rule")
    ratio = st.segmented_control(
        "Cost of a missed late order", [5, 7, 10], default=5, required=True, key="cost_ratio",
        format_func=lambda r: f"{r}×", width="stretch",
        help="In customer contacts. The project assumes 5×: a late order the team did not see coming "
             "costs about five times as much as contacting a customer in advance.")
    threshold = THRESHOLDS[ratio]
    st.caption(f"If a missed late order costs as much as {ratio} contacts, contacting the customer pays off "
               f"when the chance of late delivery is "
               f"**at least {pct(threshold)}**. The average order has {pct(AVERAGE)}.")
    st.divider()
    st.caption(f"Estimates come from {reference['orders']:,} orders placed between "
               f"{reference['first_purchase']} and {reference['last_purchase']}. "
               "The real share of late deliveries changes from month to month; see **About the model**.")


st.title("Late Delivery Check")
st.markdown(":gray[Estimate at checkout whether an order will arrive after the promised date, "
            "and whether to contact the customer before it ships.]")

tab_one, tab_many, tab_about = st.tabs(["Check an order", "Check many orders", "About the model"])


# ----------------------------------------------------------------- tab 1: one order

EMPTY = {
    "customer_state": None, "seller_id": NEW_SELLER, "seller_state": None, "promised_days": None,
    "handling_days": round(RANGES["handling_days"]["median"]), "price_total": round(RANGES["price_total"]["median"], 2),
    "freight_total": round(RANGES["freight_total"]["median"], 2), "category": None, "payment_type": "credit_card",
    "payment_installments": 1, "n_items": 1, "n_products": 1, "n_sellers": 1,
    "weight_total_g": round(RANGES["weight_total_g"]["median"]),
    "volume_total_cm3": round(RANGES["volume_total_cm3"]["median"]),
    "product_photos_qty": round(RANGES["product_photos_qty"]["median"]),
    "product_description_length": round(RANGES["product_description_length"]["median"]),
    "distance_km": None, "purchase_date": None, "purchase_time": None,
}
# Two real test orders (Step 10): an ordinary one and one that was flagged and arrived late.
EXAMPLES = {
    "ordinary": {**EMPTY, "customer_state": "SP", "seller_id": "d2374cbcbb3ca4ab1086534108cc3ab7",
                 "promised_days": 20, "handling_days": 8, "price_total": 17.90, "freight_total": 11.85,
                 "category": "bed_bath_table", "weight_total_g": 250, "volume_total_cm3": 4800,
                 "product_photos_qty": 1, "product_description_length": 125, "distance_km": 209.8,
                 "purchase_date": date(2017, 11, 21), "purchase_time": time(0, 0)},
    "risky": {**EMPTY, "customer_state": "RJ", "seller_id": "88460e8ebdecbfecb5f9601833981930",
              "promised_days": 21, "handling_days": 6, "price_total": 949.90, "freight_total": 29.52,
              "category": "computers_accessories", "payment_installments": 4, "weight_total_g": 2533,
              "volume_total_cm3": 22770, "product_photos_qty": 1, "product_description_length": 240,
              "distance_km": 881.6, "purchase_date": date(2017, 11, 21), "purchase_time": time(17, 0)},
}
for key, value in EMPTY.items():
    st.session_state.setdefault(key, value)
if st.session_state["purchase_date"] is None:
    now = datetime.now()
    st.session_state["purchase_date"], st.session_state["purchase_time"] = now.date(), time(now.hour)


def fill(values: dict) -> None:
    now = datetime.now()
    st.session_state.update({**values, "purchase_date": values["purchase_date"] or now.date(),
                             "purchase_time": values["purchase_time"] or time(now.hour)})


def number(label, key, help=None, step=1, fmt=None, placeholder=None, low=None, high=None):
    low = RANGES[key]["min"] if low is None else low
    high = RANGES[key]["max"] if high is None else high
    if isinstance(step, int):
        low, high = int(np.ceil(low)), int(np.floor(high))
    return st.number_input(label, min_value=low, max_value=high, step=step, format=fmt, key=key, help=help,
                           placeholder=placeholder or f"{low:,} to {high:,}")


STATES = sorted(STATE_NAMES)
SELLERS = [NEW_SELLER, *reference["sellers"]]  # most orders first
CATEGORIES = sorted(reference["counts"]["category"], key=category_label)


def seller_label(seller: str) -> str:
    if seller == NEW_SELLER:
        return "New or unknown seller"
    info = reference["sellers"][seller]
    return f"{seller[:10]}…  ·  {info['state']}  ·  {info['orders']:,} orders"


with tab_one:
    form, result = st.columns([1.25, 1], gap="large")

    with form:
        with st.container(horizontal=True, gap="small"):
            st.button("Fill in an ordinary order", icon=":material/package_2:", type="tertiary",
                      on_click=fill, args=(EXAMPLES["ordinary"],))
            st.button("Fill in a risky order", icon=":material/warning:", type="tertiary",
                      on_click=fill, args=(EXAMPLES["risky"],))
            st.button("Clear", icon=":material/close:", type="tertiary", on_click=fill, args=(EMPTY,))

        with st.container(border=True):
            st.markdown("##### Customer and seller")
            seller = st.selectbox("Seller", SELLERS, format_func=seller_label, key="seller_id",
                                  help="Type the start of the seller's ID to search. Sellers with past "
                                       "orders are listed with their state and number of orders.")
            known = seller != NEW_SELLER
            if known:  # a known seller ships from the state of its past orders
                st.session_state["seller_state"] = reference["sellers"][seller]["state"]
            left, right = st.columns(2)
            with left:
                st.selectbox("Seller's state", STATES, format_func=state_label, key="seller_state",
                             placeholder="Choose a state", disabled=known,
                             help="Taken from the seller's past orders." if known
                             else "Required for a new seller. Where the order ships from.")
            with right:
                st.selectbox("Customer's state", STATES, format_func=state_label, key="customer_state",
                             placeholder="Choose a state", help="Required. Where the order is delivered.")

        with st.container(border=True):
            st.markdown("##### Delivery promise")
            left, right = st.columns(2)
            with left:
                promised = RANGES["promised_days"]
                number("Promised delivery (days)", "promised_days",
                       placeholder=f"Required: {promised['min']:.0f} to {promised['max']:.0f}",
                       help="Required. Days from purchase to the delivery date promised to the customer.")
            with right:
                number("Days the seller has to ship", "handling_days",
                       help="Days the seller has to hand the order to the carrier.")

        with st.container(border=True):
            st.markdown("##### Items and payment")
            left, right = st.columns(2)
            with left:
                number("Price (R$)", "price_total", step=1.0, fmt="%.2f")
            with right:
                number("Shipping cost (R$)", "freight_total", step=1.0, fmt="%.2f")
            st.selectbox("Product category", CATEGORIES, format_func=category_label, key="category",
                         placeholder="Not specified", help="Category of the main item.")
            left, right = st.columns(2)
            with left:
                st.selectbox("Payment", list(PAYMENT_NAMES), format_func=PAYMENT_NAMES.get, key="payment_type")
            with right:
                number("Instalments", "payment_installments")

        with st.expander("More details (optional)"):
            st.caption("Left as they are, these take the value of a typical order.")
            cols = st.columns(3)
            with cols[0]:
                number("Items", "n_items")
            with cols[1]:
                number("Different products", "n_products")
            with cols[2]:
                number("Sellers", "n_sellers")
            left, right = st.columns(2)
            with left:
                number("Weight (g)", "weight_total_g")
                number("Product photos", "product_photos_qty")
            with right:
                number("Package volume (cm³)", "volume_total_cm3", help="Length × width × height of the package.")
                number("Description length (characters)", "product_description_length")
            estimate = estimate_distance(st.session_state["seller_state"], st.session_state["customer_state"],
                                         reference)
            number("Distance from seller to customer (km)", "distance_km", step=1.0, fmt="%.0f", low=0.0,
                   placeholder=f"Estimated from the states: about {estimate:,.0f} km" if estimate
                   else "Estimated from the two states",
                   help="Leave empty to use the typical distance between the two states in past orders.")
            left, right = st.columns(2)
            with left:
                st.date_input("Purchase date", key="purchase_date")
            with right:
                st.time_input("Purchase time", key="purchase_time", step=3600, help="Only the hour is used.")

    with result:
        state = st.session_state
        values = {key: state[key] for key in EMPTY if key not in ("purchase_date", "purchase_time")}
        values["seller_id"] = None if state["seller_id"] == NEW_SELLER else state["seller_id"]
        values["purchased_at"] = datetime.combine(state["purchase_date"], state["purchase_time"])
        order = make_order(values, reference)
        missing = [name for name, given in [("the customer's state", order.at[0, "customer_state"]),
                                            ("the seller's state", order.at[0, "seller_state"]),
                                            ("the promised delivery days", order.at[0, "promised_days"])]
                   if pd.isna(given)]

        with st.container(border=True):
            if missing:
                st.markdown("##### Your estimate appears here")
                st.markdown(f":gray[Enter {', '.join(missing[:-1]) + ' and ' if len(missing) > 1 else ''}"
                            f"{missing[-1]} to see the chance that this order arrives late.]")
                st.caption(":material/lightbulb: Or fill in one of the example orders above.")
            else:
                score = float(score_orders(order)[0])
                level = risk_level(score, threshold)
                st.badge(LEVELS[level]["label"], icon=LEVELS[level]["icon"], color=LEVELS[level]["color"])
                st.metric("Chance of late delivery", pct(score),
                          delta=f"{(score - AVERAGE) * 100:+.0f} points vs the average order",
                          delta_color="inverse", delta_arrow="auto" if abs(score - AVERAGE) >= 0.005 else "off")
                st.html(gauge(score, threshold, level))
                if level == "high":
                    st.markdown(f"At or above {pct(threshold)}, contacting the customer costs less than a missed "
                                f"late order. **Contact the customer before the order ships.**")
                elif level == "elevated":
                    st.markdown(f"Higher than the average order ({pct(AVERAGE)}), but below the {pct(threshold)} "
                                f"at which contacting the customer pays off. **No action needed.**")
                else:
                    st.markdown(f"Lower than the average order ({pct(AVERAGE)}). **No action needed.**")

                st.divider()
                st.markdown("##### What drives this estimate")
                points = effects(order, np.array([score])).iloc[0]
                up = points[points >= 0.005].sort_values(ascending=False).head(3)
                down = points[points <= -0.005].sort_values().head(2)
                for column, value in [*up.items(), *down.items()]:
                    color, arrow = ("red", "arrow_upward") if value > 0 else ("green", "arrow_downward")
                    size = round(abs(value) * 100)
                    st.markdown(f":{color}-badge[:material/{arrow}: {size} pt{'s' if size != 1 else ''}]&nbsp; "
                                f"{describe_input(column, order.iloc[0], reference)}")
                if up.empty and down.empty:
                    st.markdown(":gray[Every input is close to an average order.]")
                st.caption("Points: how much each input moves this order's chance compared with an order "
                           "that is average in that respect.")

                notes = order_notes(order.iloc[0], reference)
                if pd.isna(values["distance_km"]):
                    notes.append(f"Distance estimated from the two states: about {order.at[0, 'distance_km']:,.0f} km.")
                warning = range_warnings(order, reference).iat[0]
                if warning:
                    notes.append(f"{warning}: the estimate is less reliable.")
                st.divider()
                for note in notes:
                    st.caption(f":material/info: {note}")


# ----------------------------------------------------------------- tab 2: many orders

@st.cache_data
def read_orders(data: bytes) -> pd.DataFrame:
    from io import BytesIO
    return pd.read_csv(BytesIO(data))


with tab_many:
    st.markdown("Upload a CSV file with one order per row, in the columns of the project's order table. "
                "The orders are ranked by their chance of late delivery, so the team can contact the riskiest "
                "first. A fixed share of the riskiest orders held up better over time than a fixed threshold "
                "(robustness tests, Step 11).")
    upload_col, sample_col = st.columns([3, 1], vertical_alignment="bottom")
    with upload_col:
        uploaded = st.file_uploader("Orders (CSV)", type="csv",
                                    help=f"Needs these columns: {', '.join(INPUTS)}. An order_id column is optional.")
    with sample_col:
        st.download_button("Download the sample file", SAMPLE_FILE.read_bytes(), file_name=SAMPLE_FILE.name,
                           mime="text/csv", icon=":material/download:", width="stretch")

    if uploaded is None:
        st.caption(":material/info: Showing the 300 sample orders (unseen test orders). Upload a file to check your own.")
        orders = read_orders(SAMPLE_FILE.read_bytes())
    else:
        orders = read_orders(uploaded.getvalue())

    absent = missing_columns(orders)
    if absent:
        st.error(f"The file is missing {len(absent)} column{'s' if len(absent) > 1 else ''} the model needs: "
                 f"{', '.join(absent)}.", icon=":material/error:")
        st.stop()

    orders = orders.reset_index(drop=True)
    if "order_id" not in orders:
        orders["order_id"] = [f"row {i + 1}" for i in range(len(orders))]
    problems = order_problems(orders)
    valid = orders[problems == ""].copy()
    for column in NUMERIC_INPUTS:
        valid[column] = pd.to_numeric(valid[column]).astype(float)
    for column in CATEGORY_INPUTS:
        valid[column] = valid[column].astype(object).where(valid[column].notna(), np.nan)

    if valid.empty:
        st.error("No order in the file can be scored. See the reasons below.", icon=":material/error:")
    else:
        valid["chance"] = score_orders(valid)
        valid = valid.sort_values("chance", ascending=False).reset_index(drop=True)

        share = st.slider("Contact the riskiest share of orders", 1, 50, 10, format="%d%%",
                          help="Your contact budget. The table marks the orders to contact.")
        contact = int(np.ceil(len(valid) * share / 100))
        expected_all, expected_contacted = valid["chance"].sum(), valid["chance"].head(contact).sum()
        by_rule = int((valid["chance"] >= threshold).sum())

        a, b, c = st.columns(3)
        a.metric("Orders checked", f"{len(valid):,}", border=True, delta_color="off", delta_arrow="off",
                 delta=f"{len(orders) - len(valid):,} could not be scored" if len(valid) < len(orders)
                 else "every order in the file")
        b.metric("To contact", f"{contact:,}", delta=f"riskiest {share}%", delta_color="off",
                 delta_arrow="off", border=True)
        c.metric("Late orders expected among them", f"≈ {expected_contacted:,.0f} of {expected_all:,.0f}",
                 delta=f"{expected_contacted / expected_all:.0%} of the expected late orders", delta_color="off",
                 delta_arrow="off", border=True,
                 help="Sum of the estimated chances: the number of late orders to expect if the estimates hold.")
        st.caption(f"The cost rule in the sidebar ({ratio}×) would contact {by_rule:,} of these orders "
                   f"({by_rule / len(valid):.0%}): those with a chance of at least {pct(threshold)}.")

        points = effects(valid[INPUTS], valid["chance"].to_numpy())
        top = points.idxmax(axis=1)
        valid["reason"] = [describe_input(col, valid.iloc[i], reference) if points.iat[i, points.columns.get_loc(col)] > 0
                           else "No input raises the risk" for i, col in enumerate(top)]
        valid["level"] = [LEVELS[risk_level(s, threshold)]["label"] for s in valid["chance"]]
        valid["contact"] = valid.index < contact
        valid["check"] = range_warnings(valid, reference)
        table = valid.assign(rank=valid.index + 1, chance=(valid["chance"] * 100).round(1))[
            ["rank", "order_id", "chance", "level", "contact", "reason", "check"]]
        short_id = lambda order_id: f"{order_id[:10]}…" if len(str(order_id)) > 12 else str(order_id)
        st.dataframe(
            table.assign(order_id=table["order_id"].map(short_id)), hide_index=True, width="stretch", height=420,
            column_config={
                "rank": st.column_config.NumberColumn("Rank", width="small"),
                "order_id": st.column_config.TextColumn("Order", help="Full IDs are in the download"),
                "chance": st.column_config.ProgressColumn("Chance of late delivery", format="%.0f%%", min_value=0.0,
                                                          max_value=max(50.0, float(table["chance"].max()))),
                "level": st.column_config.TextColumn("Risk", width="medium"),
                "contact": st.column_config.CheckboxColumn("Contact", width="small", help=f"Among the riskiest {share}%"),
                "reason": st.column_config.TextColumn("Main reason", width="large"),
                "check": st.column_config.TextColumn("Check", help="Values outside the training range"),
            })
        download = table.rename(columns={"chance": "chance_of_late_delivery_pct", "check": "outside_training_range"})
        st.download_button("Download the ranked orders", download.to_csv(index=False).encode(),
                           file_name="ranked_orders.csv", mime="text/csv", icon=":material/download:")

    skipped = orders[problems != ""]
    if not skipped.empty:
        with st.expander(f"{len(skipped):,} order{'s' if len(skipped) > 1 else ''} could not be scored"):
            st.dataframe(pd.DataFrame({"Order": skipped["order_id"], "Reason": problems[problems != ""]}),
                         hide_index=True, width="stretch")


# ----------------------------------------------------------------- tab 3: about

with tab_about:
    results = card["test_results"]
    st.markdown(
        f"The estimate comes from a **logistic regression** trained on {reference['orders']:,} orders of the "
        "Olist marketplace, placed between "
        f"{reference['first_purchase']} and {reference['last_purchase']}, and tested once on 19,294 orders it had "
        "never seen. Of the six kinds of model compared, the random forest ranked those test orders "
        "better, but the logistic regression held up better on later orders, gives real probabilities, and can "
        "show what drives each estimate.")
    st.markdown("##### How well it works")
    a, b, c = st.columns(3)
    a.metric("Ranking (PR-AUC)", f"{results['PR-AUC']:.3f}", delta=f"{results['PR-AUC'] / results['late_rate']:.1f}× random",
             delta_color="off", delta_arrow="off", border=True,
             help="Average precision over all thresholds. A random ranking scores the share of late orders.")
    b.metric("Flags that are right", f"1 in {1 / results['precision']:.0f}", delta=f"at {pct(card['threshold'])}",
             delta_color="off", delta_arrow="off", border=True, help="Precision at the 5:1 threshold.")
    c.metric("Late orders caught", pct(results["recall"]), delta=f"at {pct(card['threshold'])}",
             delta_color="off", delta_arrow="off", border=True, help="Recall at the 5:1 threshold.")
    st.markdown("The riskiest 10% of orders contain about 30% of the late ones, three times the share a random "
                "pick would find. That ranking is the model's main value; at a 5:1 cost ratio, contacting "
                "customers saves only a few percent of the cost of doing nothing.")

    st.markdown("##### Where it fails")
    st.markdown(
        "- **Waves of late deliveries.** The model knows the order, not the carriers' workload that week. "
        "From January to March 2018, 13% of orders arrived late, while its average estimate was 6%.\n"
        "- **The estimate follows the past.** When the share of late deliveries changes, the fixed threshold "
        "flags too many or too few orders; ranking holds up better.\n"
        "- **São Paulo.** Late orders to São Paulo look like on-time ones to the model; it caught under 1% of "
        "them in the test.\n"
        "- **Regions it has seen little of.** States with few training orders get less reliable estimates; the "
        "app notes them.\n"
        "- **Unusual values.** Beyond the ranges seen in training the estimate rests on extrapolation; the form "
        "keeps to those ranges and the file check marks values outside them.")

    st.markdown("##### When to contact the customer")
    st.dataframe(pd.DataFrame({
        "A missed late order costs as much as": [f"{r} contacts" for r in THRESHOLDS],
        "Contact when the chance is at least": [pct(t) for t in THRESHOLDS.values()],
    }), hide_index=True, width="content")
    st.caption(f"scikit-learn {card['scikit_learn_version']} · trained {card['saved_on']} · "
               "details in notebooks 07–09 of the project.")
    st.download_button("Download the model card (JSON)", (ROOT / "models" / "model_card.json").read_bytes(),
                       file_name="model_card.json", mime="application/json", icon=":material/description:")
