"""Why the final model gives an order its score (Step 12, the app).

The final model is a logistic regression, so its log-odds are a sum:

    log-odds(order) = intercept + sum over model columns of  weight × value

Measuring each value against its average in the training data splits this
into the log-odds of an average order plus one contribution per column:

    log-odds(order) = log-odds(average order) + sum of  weight × (value − average)

The contributions of the columns that come from one input (for example the
19 one-hot columns of the customer state) are added up, so each input the
user entered gets one number. A positive contribution raises the risk.
"""
import numpy as np
import pandas as pd

from src.pipeline import output_features
from src.preprocessing import CATEGORICAL_FEATURES

SELLER_COLUMNS = {"seller_late_rate": "seller_id", "seller_order_count": "seller_id"}


def input_of(column: str) -> str:
    """The user input a model column comes from (one-hot and seller columns grouped)."""
    if column in SELLER_COLUMNS:
        return SELLER_COLUMNS[column]
    for feature in CATEGORICAL_FEATURES:
        if column.startswith(f"{feature}_"):
            return feature
    return column


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-12, 1 - 1e-12)
    return np.log(p / (1 - p))


def sigmoid(z):
    return 1 / (1 + np.exp(-np.asarray(z, dtype=float)))


def contributions(pipeline, X: pd.DataFrame, column_means) -> pd.DataFrame:
    """Contribution of each input to each order's log-odds, against an average order."""
    columns = output_features(pipeline)
    Z = pipeline[:-1].transform(X)
    weights = pipeline[-1].coef_[0]
    per_column = pd.DataFrame((Z - np.asarray(column_means)) * weights, columns=columns, index=X.index)
    return per_column.T.groupby(input_of).sum().T


def average_log_odds(pipeline, column_means) -> float:
    """Log-odds the model gives an order whose model columns all sit at their training average."""
    model = pipeline[-1]
    return float(model.intercept_[0] + np.dot(model.coef_[0], column_means))


def effect_in_points(scores, contribution) -> np.ndarray:
    """How much one input moves the score: the score with it minus the score without it."""
    scores = np.asarray(scores, dtype=float)
    return scores - sigmoid(logit(scores) - np.asarray(contribution, dtype=float))
