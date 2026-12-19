"""Tests for the Step 7 model set."""
import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

from src.models import Subsampled, build_models
from tests.fakes import fake_orders


def test_subsampled_fits_on_a_stratified_sample():
    X, y = fake_orders(n=600)
    model = Subsampled(LogisticRegression(), max_samples=200).fit(X[["price_total"]], y)
    assert model.n_training_rows_ == 200
    small = Subsampled(LogisticRegression(), max_samples=10_000).fit(X[["price_total"]], y)
    assert small.n_training_rows_ == 600


def test_subsampled_offers_only_the_methods_of_its_classifier():
    assert hasattr(Subsampled(SVC()), "decision_function")
    assert not hasattr(Subsampled(SVC()), "predict_proba")
    assert hasattr(Subsampled(LogisticRegression()), "predict_proba")


@pytest.mark.parametrize("name", list(build_models()))
def test_every_model_fits_and_scores_new_orders(name):
    X, y = fake_orders(n=600)
    model = build_models()[name].fit(X.iloc[:500], y.iloc[:500])
    new = X.iloc[500:]
    scores = model.predict_proba(new)[:, 1] if hasattr(model, "predict_proba") else model.decision_function(new)
    assert scores.shape == (100,) and np.isfinite(scores).all()
