"""Cross-validation shared by every model comparison (Steps 5 to 9).

Every comparison uses the same five stratified folds of the training set
(seed 42) and the same metrics. Differences between results therefore come
from the models and settings being compared, not from how the data happened
to be split. Because the folds are shared, two settings can also be compared
fold by fold (a paired comparison), which is less noisy than comparing means.
"""
import pandas as pd
from sklearn.model_selection import (StratifiedKFold, TimeSeriesSplit, cross_validate, learning_curve,
                                     validation_curve)

from src.config import CV_FOLDS, RANDOM_STATE

# PR-AUC (average precision) is the main metric; ROC-AUC is reported as well.
SCORING = {"pr_auc": "average_precision", "roc_auc": "roc_auc"}


def make_cv(n_splits: int = CV_FOLDS) -> StratifiedKFold:
    """The stratified folds used by every experiment."""
    return StratifiedKFold(n_splits, shuffle=True, random_state=RANDOM_STATE)


def sort_by_time(X: pd.DataFrame, y: pd.Series) -> tuple[pd.DataFrame, pd.Series]:
    """Training orders sorted by purchase time, for time-ordered validation."""
    order = X["order_purchase_timestamp"].argsort(kind="stable")
    return X.iloc[order].reset_index(drop=True), y.iloc[order].reset_index(drop=True)


def make_time_cv(n_splits: int = CV_FOLDS) -> TimeSeriesSplit:
    """Time-ordered folds: train on earlier orders, validate on the next block.

    Use with data from sort_by_time. Added in Step 5, where random folds
    turned out to be optimistic (experiment log E15, E16).
    """
    return TimeSeriesSplit(n_splits=n_splits)


def cv_scores(estimator, X, y, *, cv=None, return_train_score: bool = False,
              n_jobs: int | None = None) -> pd.DataFrame:
    """Cross-validate an estimator and return one row per fold.

    Columns: fold, val_pr_auc, val_roc_auc, fit_seconds, and train_pr_auc and
    train_roc_auc when return_train_score is True. The estimator should be a
    full Pipeline, so that preprocessing is refitted inside every fold.
    """
    result = cross_validate(estimator, X, y, cv=cv or make_cv(), scoring=SCORING,
                            return_train_score=return_train_score, n_jobs=n_jobs)
    scores = pd.DataFrame({"fold": range(1, len(result["fit_time"]) + 1)})
    for metric in SCORING:
        scores[f"val_{metric}"] = result[f"test_{metric}"]
        if return_train_score:
            scores[f"train_{metric}"] = result[f"train_{metric}"]
    scores["fit_seconds"] = result["fit_time"]
    return scores


def summarize(scores: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Mean and standard deviation over folds of every score column."""
    metrics = [c for c in scores.columns if c.startswith(("val_", "train_"))]
    summary = scores.groupby(by, sort=False)[metrics].agg(["mean", "std"])
    summary.columns = [f"{metric} {stat}" for metric, stat in summary.columns]
    return summary


def validation_curve_scores(estimator, X, y, param_name: str, values: list, *, cv=None,
                            n_jobs: int | None = None) -> pd.DataFrame:
    """Training and validation PR-AUC for each value of one setting (Step 8).

    For every value, the pipeline is refitted on each training fold and scored
    on that same training fold and on its validation fold. A large gap between
    the two means overfitting; two low scores close together mean underfitting.
    param_name uses the pipeline's step names, e.g. "model__max_depth".
    Returns one row per value and fold: value, fold, train_pr_auc, val_pr_auc.
    """
    train, val = validation_curve(estimator, X, y, param_name=param_name, param_range=values,
                                  cv=cv or make_cv(), scoring=SCORING["pr_auc"], n_jobs=n_jobs)
    n_folds = train.shape[1]
    # object dtype keeps values such as None (no depth limit) as given
    return pd.DataFrame({"value": pd.Series([v for v in values for _ in range(n_folds)], dtype=object),
                         "fold": list(range(1, n_folds + 1)) * len(values),
                         "train_pr_auc": train.ravel(), "val_pr_auc": val.ravel()})


def learning_curve_scores(estimator, X, y, train_sizes: list[float], *, cv=None,
                          n_jobs: int | None = None) -> pd.DataFrame:
    """Training and validation PR-AUC as the training fold grows (Step 8).

    Each training fold is shuffled (seed 42) and cut to the given fractions;
    the validation fold stays the same. Returns one row per size and fold:
    train_rows, fold, train_pr_auc, val_pr_auc.
    """
    rows, train, val = learning_curve(estimator, X, y, train_sizes=train_sizes, cv=cv or make_cv(),
                                      scoring=SCORING["pr_auc"], shuffle=True,
                                      random_state=RANDOM_STATE, n_jobs=n_jobs)
    n_folds = train.shape[1]
    return pd.DataFrame({"train_rows": [n for n in rows for _ in range(n_folds)],
                         "fold": list(range(1, n_folds + 1)) * len(rows),
                         "train_pr_auc": train.ravel(), "val_pr_auc": val.ravel()})
