"""Tests for the shared cross-validation helpers."""
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from src.evaluation import (cv_scores, learning_curve_scores, make_cv, make_time_cv, sort_by_time, summarize,
                            validation_curve_scores)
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


def test_validation_curve_shows_a_deep_tree_overfitting():
    X, y = fake_orders(n=600)
    pipeline = build_pipeline(DecisionTreeClassifier(random_state=0))
    curve = validation_curve_scores(pipeline, X, y, "model__max_depth", [1, None])
    assert len(curve) == 10 and list(curve["fold"][:5]) == [1, 2, 3, 4, 5]
    assert curve["value"].iloc[0] == 1 and curve["value"].iloc[-1] is None
    stump, fully_grown = curve.iloc[:5].mean(numeric_only=True), curve.iloc[5:].mean(numeric_only=True)
    # The fully grown tree fits its training orders far better than new ones, and than the stump does.
    assert fully_grown["train_pr_auc"] > fully_grown["val_pr_auc"] + 0.3
    assert fully_grown["train_pr_auc"] > stump["train_pr_auc"]


def test_learning_curve_grows_the_training_fold():
    X, y = fake_orders(n=600)
    curve = learning_curve_scores(build_pipeline(LogisticRegression()), X, y, [0.5, 1.0])
    assert sorted(curve["train_rows"].unique()) == [240, 480]
    assert curve[["train_pr_auc", "val_pr_auc"]].stack().between(0, 1).all()
