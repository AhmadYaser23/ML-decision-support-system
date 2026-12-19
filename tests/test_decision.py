"""Tests for costs, thresholds and confidence intervals (Step 10)."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

from src.decision import (best_threshold, bootstrap_interval, cost_curve, expected_cost,
                          out_of_fold_scores)
from src.evaluation import make_time_cv
from src.pipeline import build_pipeline
from tests.fakes import fake_orders


def test_expected_cost_counts_flags_and_missed_late_orders():
    y = [1, 1, 0, 0]
    assert expected_cost(y, [0, 0, 0, 0]) == 10 / 4    # two late orders missed: 2 x 5
    assert expected_cost(y, [1, 1, 1, 1]) == 4 / 4     # every order flagged: 4 x 1
    assert expected_cost(y, [1, 0, 0, 0]) == 6 / 4     # 1 flag + 1 missed
    assert expected_cost(y, [1, 0, 0, 0], cost_missed=2) == 3 / 4


def test_cost_curve_and_best_threshold():
    y = np.array([1, 1, 0, 0, 0, 0])
    scores = np.array([0.9, 0.6, 0.5, 0.2, 0.1, 0.1])
    curve = cost_curve(y, scores, thresholds=[0.05, 0.55, 0.95])
    assert list(curve["recall"]) == [1.0, 1.0, 0.0]
    assert list(curve["flagged"].round(3)) == [1.0, round(2 / 6, 3), 0.0]
    # Flagging the two late orders only costs 2/6; flagging all costs 6/6; none costs 10/6.
    assert best_threshold(y, scores, thresholds=[0.05, 0.55, 0.95]) == 0.55


def test_calibrated_scores_give_a_threshold_near_one_fifth():
    # If scores are true probabilities, the cost-optimal rule is flag when p > 1/5.
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 0.6, 200_000)
    y = rng.random(p.size) < p
    assert abs(best_threshold(y, p) - 0.2) <= 0.01


def test_out_of_fold_scores_leave_the_first_time_block_empty():
    X, y = fake_orders(n=600)
    oof = out_of_fold_scores(build_pipeline(LogisticRegression()), X, y, make_time_cv())
    first_block = next(make_time_cv().split(X))[0]
    assert oof.iloc[first_block].isna().all()
    assert oof.drop(index=oof.index[first_block]).between(0, 1).all()


def test_bootstrap_interval_contains_the_point_estimate():
    rng = np.random.default_rng(1)
    y = (rng.random(2000) < 0.1).astype(int)
    scores = y * 0.3 + rng.random(2000)
    low, high = bootstrap_interval(y, scores, average_precision_score, n_boot=200)
    assert low < average_precision_score(y, scores) < high
