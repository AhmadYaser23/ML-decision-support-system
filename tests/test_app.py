"""Smoke tests for the Streamlit app (app/app.py), run headless with the saved model."""
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

from src.order_inputs import missing_columns, order_problems

APP = Path(__file__).resolve().parents[1] / "app" / "app.py"
SAMPLE = APP.with_name("sample_orders.csv")


@pytest.fixture
def app():
    return AppTest.from_file(str(APP), default_timeout=120).run()


def texts(at) -> str:
    return " ".join([m.value for m in at.markdown] + [c.value for c in at.caption])


def chance(at) -> str:
    return next(m.value for m in at.metric if m.label == "Chance of late delivery")


def click(at, label):
    next(b for b in at.button if b.label == label).click().run()


def test_app_starts_and_waits_for_the_required_inputs(app):
    assert not app.exception
    assert "Your estimate appears here" in texts(app)
    assert all(m.label != "Chance of late delivery" for m in app.metric)


def test_risky_example_is_flagged(app):
    click(app, "Fill in a risky order")
    assert not app.exception
    assert chance(app) == "35%"
    assert "Contact the customer before the order ships." in texts(app)
    assert "Seller's record: 18% late over 188 orders" in texts(app)


def test_ordinary_example_needs_no_action(app):
    click(app, "Fill in an ordinary order")
    assert not app.exception
    assert chance(app) == "4%"
    assert "No action needed." in texts(app)


def test_required_inputs_alone_give_an_estimate(app):
    app.selectbox(key="customer_state").set_value("RJ")
    app.selectbox(key="seller_state").set_value("SP")
    app.number_input(key="promised_days").set_value(10).run()
    assert not app.exception
    assert chance(app).endswith("%")
    assert "New or unknown seller" in texts(app)
    assert "Distance estimated from the two states" in texts(app)


def test_clear_empties_the_form(app):
    click(app, "Fill in a risky order")
    click(app, "Clear")
    assert "Your estimate appears here" in texts(app)


def test_cost_ratio_changes_the_threshold(app):
    assert "at least 20%" in texts(app)
    app.segmented_control(key="cost_ratio").set_value(10).run()
    assert "at least 10%" in texts(app)


def test_sample_orders_are_ranked(app):
    metrics = {m.label: m.value for m in app.metric}
    assert metrics["Orders checked"] == "300"
    assert metrics["To contact"] == "30"


def test_sample_file_is_complete_and_valid():
    sample = pd.read_csv(SAMPLE)
    assert len(sample) == 300 and sample["order_id"].is_unique
    assert missing_columns(sample) == []
    assert (order_problems(sample) == "").all()
