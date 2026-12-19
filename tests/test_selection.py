"""Tests for the feature selectors and the full model pipeline."""
import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from src.pipeline import build_pipeline, output_features
from src.preprocessing import ALL_FEATURES
from src.selection import FEATURE_GROUPS, SELECTION_METHODS, build_selector
from tests.fakes import fake_orders


@pytest.mark.parametrize("method", SELECTION_METHODS)
def test_every_method_fits_and_predicts_inside_the_pipeline(method):
    X, y = fake_orders()
    pipe = build_pipeline(LogisticRegression(), selector=build_selector(method, k=5, l1_alpha=1))
    proba = pipe.fit(X, y).predict_proba(X)[:, 1]
    assert proba.shape == (len(X),)
    assert np.isfinite(proba).all()


@pytest.mark.parametrize("method", ["anova", "mutual_info", "rfe"])
def test_subset_methods_keep_k_named_columns(method):
    X, y = fake_orders()
    pipe = build_pipeline(LogisticRegression(), selector=build_selector(method, k=7)).fit(X, y)
    all_columns = output_features(build_pipeline(LogisticRegression()).fit(X, y))
    kept = output_features(pipe)
    assert len(kept) == 7
    assert set(kept) <= set(all_columns)


def test_stronger_l1_penalty_keeps_fewer_columns():
    X, y = fake_orders()
    kept = [len(output_features(build_pipeline(
        LogisticRegression(), selector=build_selector("l1", l1_alpha=alpha)).fit(X, y)))
        for alpha in (0.1, 5)]
    assert kept[0] > kept[1]


def test_pca_returns_fewer_components_than_columns():
    X, y = fake_orders()
    n_columns = len(output_features(build_pipeline(LogisticRegression()).fit(X, y)))
    pipe = build_pipeline(LogisticRegression(), selector=build_selector("pca", pca_variance=0.8))
    assert 0 < len(output_features(pipe.fit(X, y))) < n_columns


def test_unknown_method_is_an_error():
    with pytest.raises(ValueError, match="Unknown selection method"):
        build_selector("lasso")


def test_feature_groups_cover_every_input_feature_once():
    grouped = [f for group in FEATURE_GROUPS.values() for f in group]
    assert sorted(grouped) == sorted(ALL_FEATURES)


def test_pipeline_leaves_out_month_unless_asked():
    X, y = fake_orders()
    assert "purchase_month" not in output_features(build_pipeline(LogisticRegression()).fit(X, y))
    with_month = build_pipeline(LogisticRegression(), include_month=True).fit(X, y)
    assert "purchase_month" in output_features(with_month)
