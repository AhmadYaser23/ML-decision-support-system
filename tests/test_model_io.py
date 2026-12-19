"""Tests for saving and loading the final model."""
import json

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from src.model_io import CARD_FILE, load_model, save_model
from src.pipeline import build_pipeline
from tests.fakes import fake_orders


def test_saved_model_predicts_the_same_after_loading(tmp_path):
    X, y = fake_orders(n=400)
    model = build_pipeline(LogisticRegression()).fit(X, y)
    save_model(model, {"threshold": 0.2}, directory=tmp_path)
    loaded, card = load_model(directory=tmp_path)
    assert card["threshold"] == 0.2 and "scikit_learn_version" in card
    assert np.allclose(loaded.predict_proba(X), model.predict_proba(X))


def test_loading_refuses_another_scikit_learn_version(tmp_path):
    X, y = fake_orders(n=400)
    save_model(build_pipeline(LogisticRegression()).fit(X, y), {}, directory=tmp_path)
    card = json.loads((tmp_path / CARD_FILE).read_text())
    (tmp_path / CARD_FILE).write_text(json.dumps({**card, "scikit_learn_version": "0.0.1"}))
    with pytest.raises(RuntimeError, match="requirements.txt"):
        load_model(directory=tmp_path)
