"""From risk scores to decisions: costs, thresholds and confidence intervals (Step 10).

The cost of errors is defined in reports/problem_statement.md, section 4:
every flagged order costs one unit of action, and every late order that is
not flagged costs five units. The total cost is therefore

    cost = 1 x (orders flagged) + 5 x (late orders missed)

and it is reported per order so that data sets of different sizes compare.
If the scores were true probabilities p, the best rule would be to flag an
order when 5p > 1, that is p > 0.2 (= cost_flag / cost_missed). The threshold
is chosen on out-of-fold predictions of the training set, never on the test set.
"""
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import average_precision_score, roc_auc_score

from src.config import RANDOM_STATE

COST_FLAG = 1     # one unit of action for every flagged order
COST_MISSED = 5   # a late order that was not flagged

THRESHOLDS = np.round(np.arange(0.005, 1.0, 0.005), 3)
METRICS = {"PR-AUC": average_precision_score, "ROC-AUC": roc_auc_score}  # threshold-free


def expected_cost(y, flagged, *, cost_missed: float = COST_MISSED, cost_flag: float = COST_FLAG) -> float:
    """Average cost per order of a set of decisions."""
    late, flagged = np.asarray(y).astype(bool), np.asarray(flagged).astype(bool)
    return (cost_flag * flagged.sum() + cost_missed * (late & ~flagged).sum()) / len(late)


def cost_curve(y, scores, thresholds=THRESHOLDS, *, cost_missed: float = COST_MISSED,
               cost_flag: float = COST_FLAG) -> pd.DataFrame:
    """Decisions at every threshold (flag when score >= threshold).

    Columns: threshold, flagged (share of orders), precision, recall, cost (per order).
    """
    late, scores = np.asarray(y).astype(bool), np.asarray(scores)
    rows = []
    for t in thresholds:
        flagged = scores >= t
        caught = (late & flagged).sum()
        rows.append({"threshold": t, "flagged": flagged.mean(),
                     "precision": caught / flagged.sum() if flagged.any() else np.nan,
                     "recall": caught / late.sum(),
                     "cost": expected_cost(late, flagged, cost_missed=cost_missed, cost_flag=cost_flag)})
    return pd.DataFrame(rows)


def best_threshold(y, scores, thresholds=THRESHOLDS, **costs) -> float:
    """The threshold with the lowest cost per order (the lowest such threshold on ties)."""
    curve = cost_curve(y, scores, thresholds, **costs)
    return float(curve.loc[curve["cost"].idxmin(), "threshold"])


def score(model, X) -> np.ndarray:
    """The model's risk score for the late class: a probability where the model gives one."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def out_of_fold_scores(estimator, X, y, cv) -> pd.Series:
    """Score every order with a model that did not see it during fitting.

    Works with any splitter, including time-ordered folds, where the first
    block is never validated: those orders get NaN.
    """
    oof = pd.Series(np.nan, index=X.index, dtype=float)
    for train, val in cv.split(X, y):
        model = clone(estimator).fit(X.iloc[train], y.iloc[train])
        oof.iloc[val] = score(model, X.iloc[val])
    return oof


def bootstrap_interval(y, scores, metric, *, n_boot: int = 1000, level: float = 0.95,
                       random_state: int = RANDOM_STATE) -> tuple[float, float]:
    """Percentile bootstrap confidence interval of metric(y, scores) on one data set.

    Orders are resampled with replacement; the interval shows how much the
    metric could move with a different test sample of the same size.
    """
    y, scores = np.asarray(y), np.asarray(scores)
    rng = np.random.default_rng(random_state)
    values = []
    for _ in range(n_boot):
        rows = rng.integers(0, len(y), len(y))
        if y[rows].min() != y[rows].max():  # both classes needed
            values.append(metric(y[rows], scores[rows]))
    tail = (1 - level) / 2 * 100
    return float(np.percentile(values, tail)), float(np.percentile(values, 100 - tail))

