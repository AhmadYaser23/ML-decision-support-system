"""The full model pipeline: preprocessing, optional feature selection, model.

    order features ──► preprocessor ──► selector (optional) ──► classifier

Every step that learns from data sits in this one Pipeline. During
cross-validation the whole chain is refitted on each training fold, so
neither the preprocessing nor the feature selection ever sees the
validation fold.
"""
from sklearn.pipeline import Pipeline

from src.preprocessing import build_preprocessor

# Project decisions applied to every model from Step 5 on. They can be
# overridden per call, e.g. build_pipeline(model, include_month=True).
#
# purchase_month is left out: under random cross-validation it lets a model
# recognise periods with delivery problems (orders from the same weeks sit in
# both training and validation folds), but on later orders it does not help.
# See notebooks/03_feature_selection.ipynb, section 3, and experiment log E15.
PIPELINE_DEFAULTS = {"include_month": False}


def build_pipeline(model, *, selector="passthrough", memory=None,
                   **preprocessor_options) -> Pipeline:
    """Chain the preprocessor, a feature selector and a classifier.

    selector              a scikit-learn selector or PCA, or "passthrough"
                          to keep every column
    memory                optional joblib cache: fitted preprocessing and
                          selection steps are reused when several models are
                          cross-validated on the same folds
    preprocessor_options  passed to build_preprocessor (scale, exclude, ...);
                          they override PIPELINE_DEFAULTS
    """
    options = {**PIPELINE_DEFAULTS, **preprocessor_options}
    return Pipeline([
        ("preprocess", build_preprocessor(**options)),
        ("select", selector),
        ("model", model),
    ], memory=memory)


def output_features(pipeline: Pipeline) -> list[str]:
    """Names of the columns a fitted pipeline passes to its model."""
    return list(pipeline[:-1].get_feature_names_out())
