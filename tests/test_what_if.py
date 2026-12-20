"""The defense helper (what_if.py) runs every command end to end, on fake orders."""
import sys

import pandas as pd
import pytest

import what_if
from tests.fakes import fake_orders


@pytest.fixture(autouse=True)
def fake_training_data(monkeypatch):
    X, y = fake_orders(n=2500)
    X["order_purchase_timestamp"] = pd.date_range("2017-01-01", periods=len(X), freq="h")
    monkeypatch.setattr(what_if, "load_train", lambda: (X, y))


@pytest.mark.parametrize("command", [
    ["knn", "--k", "5", "50"],
    ["tree", "--depth", "2", "none"],
    ["tree", "--depth", "2", "--scratch"],
    ["drop", "promised_days", "geography"],
    ["threshold", "0.1", "0.2"],
    ["--time", "threshold", "0.2", "--cost", "10"],
    ["scaling"],
    ["trace", "--depth", "2", "--order", "3"],
])
def test_command_runs(command, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["what_if.py", *command])
    what_if.main()
    out = capsys.readouterr().out
    assert out.strip()
    if command[0] == "trace":
        assert "Root Gini" in out and "leaf" in out
    elif "threshold" in command:
        assert "TP" in out and "saved vs flag nothing" in out
    else:
        assert "val PR-AUC" in out
