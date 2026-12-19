"""Tests for the Step 9 hyperparameter search."""
from sklearn.linear_model import LogisticRegression

from src.models import build_models
from src.pipeline import build_pipeline
from src.tuning import grid_search_scores, label, param_grids
from tests.fakes import fake_orders


def test_every_grid_matches_a_model_and_its_parameters():
    models = build_models()
    for name, grid in param_grids().items():
        assert name in models
        valid = models[name].get_params()
        assert set(grid) <= set(valid), f"{name}: unknown setting"


def test_grid_search_gives_one_row_per_setting_best_first():
    X, y = fake_orders(n=600)
    grid = {"model__alpha": [0.1, 100.0], "model__class_weight": [None, "balanced"]}
    scores = grid_search_scores(build_pipeline(LogisticRegression()), grid, X, y)
    assert len(scores) == 4
    assert list(scores["rank"]) == sorted(scores["rank"])
    assert {"alpha", "class_weight", "val_pr_auc mean", "fold 5"} <= set(scores.columns)
    assert set(scores["class_weight"]) == {"none", "balanced"}
    # The best row's settings can be applied directly to the pipeline.
    build_pipeline(LogisticRegression()).set_params(**scores.loc[0, "params"]).fit(X, y)


def test_labels_are_short():
    assert label(None) == "none"
    assert label(0.0001) == "0.0001"
    assert label(LogisticRegression()) == "LogisticRegression"
    assert label("scale") == "scale"
