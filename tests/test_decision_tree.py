"""Tests for the from-scratch Gini decision tree."""
import numpy as np
import pytest
from sklearn.datasets import load_iris, make_classification
from sklearn.exceptions import NotFittedError
from sklearn.tree import DecisionTreeClassifier

from src.evaluation import cv_scores
from src.pipeline import build_pipeline
from src.scratch.decision_tree import LEAF, GiniDecisionTree, gini
from src.scratch.verify import compare_with_sklearn
from tests.fakes import fake_orders


def both_trees(X, y, **params):
    ours = GiniDecisionTree(**params).fit(X, y)
    theirs = DecisionTreeClassifier(criterion="gini", random_state=0, **params).fit(X, y)
    return ours, theirs


# ---------------------------------------------------------------- the maths
def test_gini_of_pure_and_mixed_nodes():
    assert gini(np.array([10.0, 0.0])) == 0.0
    assert gini(np.array([5.0, 5.0])) == pytest.approx(0.5)
    assert gini(np.array([3.0, 1.0])) == pytest.approx(1 - (0.75**2 + 0.25**2))


def test_hand_worked_split():
    # Distance separates the classes perfectly at 450 km (midpoint of 400 and 500);
    # promised days does not. Root Gini = 1 - (0.5^2 + 0.5^2) = 0.5, children 0.
    X = np.array([[100, 10], [200, 30], [300, 20], [400, 40],
                  [500, 10], [600, 30], [700, 20], [800, 40]], dtype=float)
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    tree = GiniDecisionTree(max_depth=1).fit(X, y)
    assert tree.feature_[0] == 0
    assert tree.threshold_[0] == 450
    assert tree.impurity_[0] == pytest.approx(0.5)
    assert list(tree.impurity_[1:]) == [0.0, 0.0]
    assert list(tree.predict([[420, 99], [460, 0]])) == [0, 1]


# ---------------------------------------------------- agreement with sklearn
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_shallow_trees_are_identical_to_sklearn(seed):
    X, y = make_classification(3000, 8, n_informative=5, random_state=seed)
    ours, theirs = both_trees(X, y, max_depth=3)
    result = compare_with_sklearn(ours, theirs, X, y)
    assert result["identical"] == result["scratch_nodes"] == result["sklearn_nodes"]
    np.testing.assert_array_equal(ours.predict_proba(X), theirs.predict_proba(X))
    np.testing.assert_allclose(ours.feature_importances_, theirs.feature_importances_)


def test_one_column_trees_are_identical_at_any_depth():
    # With a single column, ties between columns cannot happen.
    rng = np.random.default_rng(0)
    X = rng.normal(size=(2000, 1))
    y = (rng.random(2000) < 1 / (1 + np.exp(-2 * X[:, 0]))).astype(int)
    for params in [{}, {"min_samples_leaf": 15}, {"max_depth": 6, "min_samples_split": 40}]:
        ours, theirs = both_trees(X, y, **params)
        result = compare_with_sklearn(ours, theirs, X, y)
        assert result["identical"] == result["scratch_nodes"] == result["sklearn_nodes"]
        np.testing.assert_array_equal(ours.threshold_, np.where(ours.feature_ == LEAF, LEAF, ours.threshold_))
        np.testing.assert_array_equal(ours.predict_proba(X), theirs.predict_proba(X))


@pytest.mark.parametrize("params", [{}, {"min_samples_leaf": 10}, {"max_depth": 6, "min_samples_split": 30}])
def test_deep_trees_differ_from_sklearn_only_by_ties(params):
    for seed in range(3):
        X, y = make_classification(2000, 10, n_informative=5, random_state=seed)
        result = compare_with_sklearn(*both_trees(X, y, **params), X, y)
        assert result["mismatches"] == 0


def test_three_classes_differ_from_sklearn_only_by_ties():
    X, y = load_iris(return_X_y=True)
    ours, theirs = both_trees(X, y)
    assert compare_with_sklearn(ours, theirs, X, y)["mismatches"] == 0
    assert (ours.predict(X) == y).all()  # a full tree fits its training data


# ------------------------------------------------------------ stopping rules
def test_stopping_rules_are_respected():
    X, y = make_classification(1500, 6, random_state=3)
    tree = GiniDecisionTree(max_depth=5, min_samples_leaf=25, min_samples_split=80).fit(X, y)
    leaves = tree.children_left_ == LEAF
    assert tree.get_depth() <= 5
    assert (tree.n_node_samples_[leaves] >= 25).all()
    assert (tree.n_node_samples_[~leaves] >= 80).all()


def test_pure_or_constant_data_gives_a_single_leaf():
    X = np.random.default_rng(1).normal(size=(50, 3))
    assert GiniDecisionTree().fit(X, np.ones(50)).get_n_leaves() == 1
    assert GiniDecisionTree().fit(np.ones((50, 3)), np.arange(50) % 2).get_n_leaves() == 1


def test_text_labels_are_kept():
    X = np.array([[0.0], [1.0], [2.0], [3.0]])
    tree = GiniDecisionTree().fit(X, ["on time", "on time", "late", "late"])
    assert list(tree.classes_) == ["late", "on time"]
    assert list(tree.predict([[0.2], [2.8]])) == ["on time", "late"]


# ------------------------------------------------------------- explanations
def test_explanation_follows_the_prediction_path():
    X, y = make_classification(800, 4, random_state=4)
    tree = GiniDecisionTree(max_depth=4).fit(X, y)
    names = ["a", "b", "c", "d"]
    for row in X[:20]:
        path = tree.decision_path(row)
        assert path[0] == 0 and path[-1] == tree.apply(row.reshape(1, -1))[0]
        text = tree.explain(row, names)
        assert len(text.splitlines()) == len(path)
        assert text.splitlines()[-1].startswith(f"leaf {path[-1]}:")


def test_export_text_lists_every_leaf():
    X, y = make_classification(500, 3, n_informative=2, n_redundant=0, random_state=5)
    tree = GiniDecisionTree(max_depth=3).fit(X, y)
    text = tree.export_text(["a", "b", "c"], class_names=["on time", "late"])
    assert text.count("leaf ") == tree.get_n_leaves()
    assert "late" in text
    assert "branch not shown" in tree.export_text(max_depth=1)


# ----------------------------------------------------------- input checking
def test_invalid_inputs_are_rejected():
    tree = GiniDecisionTree()
    with pytest.raises(NotFittedError):
        tree.predict([[1.0]])
    with pytest.raises(ValueError, match="missing values"):
        tree.fit([[np.nan], [1.0]], [0, 1])
    tree.fit([[0.0, 1.0], [1.0, 0.0]], [0, 1])
    with pytest.raises(ValueError, match="columns"):
        tree.predict([[1.0]])


def test_works_inside_the_pipeline_with_cross_validation():
    X, y = fake_orders(n=600)
    pipeline = build_pipeline(GiniDecisionTree(max_depth=3, min_samples_leaf=10),
                              scale=False, log_transform=False)
    scores = cv_scores(pipeline, X, y)
    assert len(scores) == 5 and scores["val_roc_auc"].between(0, 1).all()
