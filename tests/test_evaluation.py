"""Tests for the shared cross-validation helpers."""
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression

from src.evaluation import cv_scores, make_cv, make_time_cv, sort_by_time, summarize
from src.pipeline import build_pipeline
from tests.fakes import fake_orders


def test_folds_are_reproducible_and_stratified():
    X, y = fake_orders(n=600)
    first = [val for _, val in make_cv().split(X, y)]
    second = [val for _, val in make_cv().split(X, y)]
    assert all((a == b).all() for a, b in zip(first, second))
    rates = [y.iloc[val].mean() for val in first]
    assert max(rates) - min(rates) < 0.02


def test_cv_scores_has_one_row_per_fold():
    X, y = fake_orders(n=600)
    scores = cv_scores(build_pipeline(LogisticRegression()), X, y, return_train_score=True)
    assert list(scores["fold"]) == [1, 2, 3, 4, 5]
    assert {"val_pr_auc", "val_roc_auc", "train_pr_auc", "train_roc_auc"} <= set(scores.columns)
    assert scores["val_roc_auc"].between(0, 1).all()


def test_dummy_scores_match_the_late_rate():
    # A constant score ranks nothing: ROC-AUC 0.5 and PR-AUC equal to the late rate.
    X, y = fake_orders(n=600)
    scores = cv_scores(DummyClassifier(strategy="prior"), X, y)
    assert (scores["val_roc_auc"] == 0.5).all()
    assert abs(scores["val_pr_auc"].mean() - y.mean()) < 0.01


def test_summarize_gives_mean_and_std_per_group():
    X, y = fake_orders(n=600)
    scores = cv_scores(DummyClassifier(), X, y).assign(model="dummy")
    summary = summarize(scores, by=["model"])
    assert list(summary.index) == ["dummy"]
    assert {"val_pr_auc mean", "val_pr_auc std"} <= set(summary.columns)


def test_time_ordered_folds_validate_on_later_orders():
    X, y = fake_orders(n=600)
    X["order_purchase_timestamp"] = pd.date_range("2017-01-01", periods=600, freq="h")[::-1]
    X_time, y_time = sort_by_time(X, y)
    assert X_time["order_purchase_timestamp"].is_monotonic_increasing
    assert (y_time.to_numpy() == y.to_numpy()[::-1]).all()
    for train, val in make_time_cv().split(X_time):
        assert train.max() < val.min()
