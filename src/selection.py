"""Feature selection methods compared in experiment 2 (Step 5).

Each selector is a pipeline step placed after the preprocessor (see
src/pipeline.py), so in cross-validation it is fitted on the training folds
only, exactly like scaling and encoding. Selecting features on the whole
training set first and then cross-validating would leak, in the same way as
the leaky seller rate in notebooks/02_preprocessing.ipynb.

Selection works on the 81 model columns, not on the 23 input features, so a
categorical feature can be kept in part (for example only some states).

    method        family    how it chooses
    ----------    --------  -------------------------------------------------
    all           -         keeps every column (the reference)
    anova         filter    k columns with the largest ANOVA F statistic
    mutual_info   filter    k columns with the most mutual information
    l1            embedded  columns an L1-penalised Logistic Regression keeps
    rfe           wrapper   Logistic Regression, dropping the weakest columns
                            step by step until k are left
    pca           -         not a subset: new uncorrelated components keeping
                            a given share of the variance
"""
from functools import partial

from sklearn.decomposition import PCA
from sklearn.feature_selection import (RFE, SelectFromModel, SelectKBest, f_classif,
                                       mutual_info_classif)
from sklearn.linear_model import LogisticRegression

from src.config import RANDOM_STATE

SELECTION_METHODS = ("all", "anova", "mutual_info", "l1", "rfe", "pca")

# Input features grouped by what they describe, for the ablation study:
# remove one group at a time and measure what the model loses.
FEATURE_GROUPS = {
    "geography": ["distance_km", "same_state", "customer_state", "seller_state"],
    "delivery promise": ["promised_days", "handling_days"],
    "purchase time": ["purchase_month", "purchase_weekday", "purchase_hour"],
    "order size and value": ["n_items", "n_products", "n_sellers", "price_total",
                             "freight_total", "freight_ratio", "weight_total_g",
                             "volume_total_cm3"],
    "product": ["category", "product_photos_qty", "product_description_length"],
    "payment": ["payment_type", "payment_installments"],
    "seller history": ["seller_id"],
}


def build_selector(method: str, *, k: int = 20, l1_alpha: float = 100.0,
                   pca_variance: float = 0.95):
    """Return an unfitted selector for one of SELECTION_METHODS.

    k             columns kept by anova, mutual_info and rfe
    l1_alpha      L1 penalty strength (alpha = 1/C); larger keeps fewer columns
                  (100 keeps about 20 of the 81 on the training set)
    pca_variance  share of the variance the PCA components must keep
    """
    if method == "all":
        return "passthrough"
    if method == "anova":
        return SelectKBest(f_classif, k=k)
    if method == "mutual_info":
        return SelectKBest(partial(mutual_info_classif, random_state=RANDOM_STATE), k=k)
    if method == "l1":
        # l1_ratio=1 is a pure L1 penalty: weak columns get a weight of exactly 0.
        l1_model = LogisticRegression(alpha=l1_alpha, l1_ratio=1.0, solver="newton-cd-gram",
                                      max_iter=1000)
        return SelectFromModel(l1_model, threshold=1e-5)
    if method == "rfe":
        return RFE(LogisticRegression(max_iter=2000), n_features_to_select=k, step=5)
    if method == "pca":
        return PCA(n_components=pca_variance, random_state=RANDOM_STATE)
    raise ValueError(f"Unknown selection method {method!r}; choose from {SELECTION_METHODS}")
