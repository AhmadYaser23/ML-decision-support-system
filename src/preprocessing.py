"""The preprocessing pipeline: every step that learns something from data.

Everything here is fitted inside a scikit-learn Pipeline, so during
cross-validation it learns only from the training folds, and the test set
never influences it. Fixed cleaning rules that learn nothing live in
src/features.py instead.

    raw order features ──► impute ──► (log) ──► (scale) ──┐
    categories ─────────► impute ──► one-hot (rare→infrequent) ──┤──► model
    seller_id ──────────► late rate (target encoding) ─────────────┤
              └─────────► order count ──► (log) ──► (scale) ───────┘
    (a missing seller id is scored like an unseen seller)
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (FunctionTransformer, OneHotEncoder,
                                   StandardScaler, TargetEncoder)

from src.config import RANDOM_STATE

# Heavily right-skewed amounts: log-transformed for scale-sensitive models.
SKEWED_FEATURES = [
    "price_total", "freight_total", "freight_ratio", "weight_total_g",
    "volume_total_cm3", "distance_km", "product_description_length",
]
NUMERIC_FEATURES = [
    "promised_days", "handling_days", "n_items", "n_products", "n_sellers",
    "product_photos_qty", "payment_installments", "same_state",
    "purchase_hour", "purchase_weekday",
]
# Kept separate because it can pick up one-off events (EDA, section 6).
MONTH_FEATURE = "purchase_month"
CATEGORICAL_FEATURES = ["customer_state", "seller_state", "category", "payment_type"]
SELLER_FEATURE = "seller_id"
ALL_FEATURES = [*SKEWED_FEATURES, *NUMERIC_FEATURES, MONTH_FEATURE,
                *CATEGORICAL_FEATURES, SELLER_FEATURE]


class FrequencyEncoder(BaseEstimator, TransformerMixin):
    """Replace each value by how many times it occurs in the training data.

    Used for the seller's order count. Values never seen in training get 0.
    It does not use the target, so it cannot leak labels.
    """

    def __init__(self, output_name: str = "count"):
        self.output_name = output_name

    def fit(self, X, y=None):
        self.counts_ = pd.Series(np.asarray(X).ravel()).value_counts()
        self.n_features_in_ = 1
        return self

    def transform(self, X):
        values = pd.Series(np.asarray(X).ravel())
        return values.map(self.counts_).fillna(0).to_numpy(dtype=float).reshape(-1, 1)

    def get_feature_names_out(self, input_features=None):
        return np.array([self.output_name])


def _seller_late_rate_name(transformer, input_features):
    return np.array(["seller_late_rate"])


def log1p_nonnegative(X):
    """log(1 + x) with negative values treated as 0.

    The amounts it is used on are never negative in the data, so this changes
    nothing there; an invalid negative input no longer turns into NaN or -inf
    and crashes the model (found in Step 11, experiment log E52).
    """
    return np.log1p(np.clip(X, 0, None))


# A missing seller id is scored like a seller never seen in training: overall
# late rate, order count 0. Without this the target encoder crashes on a mix
# of text and NaN (Step 11, experiment log E52).
MISSING_SELLER = "unknown seller"


def _numeric_steps(log_transform: bool, scale: bool) -> list:
    steps = [("impute", SimpleImputer(strategy="median"))]
    if log_transform:
        steps.append(("log", FunctionTransformer(log1p_nonnegative, feature_names_out="one-to-one")))
    if scale:
        steps.append(("scale", StandardScaler()))
    return steps


def build_preprocessor(
    *,
    scale: bool = True,
    log_transform: bool = True,
    include_month: bool = True,
    seller_features: bool = True,
    min_category_share: float = 0.005,
    exclude: tuple[str, ...] = (),
) -> ColumnTransformer:
    """Build the (unfitted) preprocessing step.

    scale              standardise numeric features (needed by KNN, SVM, LR)
    log_transform      log1p the skewed amounts before scaling
    include_month      use purchase_month as a feature
    seller_features    add the seller's late rate and order count
    min_category_share categories rarer than this share of the training
                       data are grouped into one "infrequent" column
    exclude            input features to leave out, e.g. to measure what a
                       group of features adds; "seller_id" removes both
                       seller features
    """
    unknown = set(exclude) - set(ALL_FEATURES)
    if unknown:
        raise ValueError(f"Unknown features in exclude: {sorted(unknown)}")

    def keep(columns):
        return [c for c in columns if c not in exclude]

    numeric = NUMERIC_FEATURES + ([MONTH_FEATURE] if include_month else [])
    blocks = [
        ("skewed", Pipeline(_numeric_steps(log_transform, scale)), keep(SKEWED_FEATURES)),
        ("numeric", Pipeline(_numeric_steps(False, scale)), keep(numeric)),
        ("categorical", Pipeline([
            ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
            ("one_hot", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                      min_frequency=min_category_share, sparse_output=False)),
        ]), keep(CATEGORICAL_FEATURES)),
    ]
    transformers = [block for block in blocks if block[2]]
    if seller_features and SELLER_FEATURE not in exclude:
        transformers += [
            # Late rate per seller, learned from the training data only. During
            # fit it is cross-fitted (5 internal folds), so an order's own label
            # never enters its own value. Unseen sellers get the overall rate.
            ("seller_late_rate", Pipeline([
                ("impute", SimpleImputer(strategy="constant", fill_value=MISSING_SELLER)),
                ("encode", TargetEncoder(
                    target_type="binary",
                    cv=StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE),
                )),
                ("name", FunctionTransformer(feature_names_out=_seller_late_rate_name)),
                # Standardised like every other numeric column; otherwise its tiny
                # spread (rates near 0.07) makes it nearly invisible to KNN, the
                # SVM and PCA (found in Step 7, experiment log E26).
                *([("scale", StandardScaler())] if scale else []),
            ]), [SELLER_FEATURE]),
            ("seller_order_count", Pipeline([
                ("impute", SimpleImputer(strategy="constant", fill_value=MISSING_SELLER)),
                ("count", FrequencyEncoder("seller_order_count")),
                *_numeric_steps(log_transform, scale)[1:],  # counts are never missing
            ]), [SELLER_FEATURE]),
        ]
    return ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)
