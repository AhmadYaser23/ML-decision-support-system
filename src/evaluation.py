"""Cross-validation shared by every model comparison (Steps 5 to 9).

Every comparison uses the same five stratified folds of the training set
(seed 42) and the same metrics. Differences between results therefore come
from the models and settings being compared, not from how the data happened
to be split. Because the folds are shared, two settings can also be compared
fold by fold (a paired comparison), which is less noisy than comparing means.
"""
import pandas as pd
from sklearn.model_selection import StratifiedKFold, TimeSeriesSplit, cross_validate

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
