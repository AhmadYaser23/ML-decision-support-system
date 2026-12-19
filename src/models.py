"""The classifiers compared from Step 7 on, each inside its full pipeline.

Settings come from earlier steps and are not tuned yet (tuning is Step 9):

    model                 pipeline                                     why
    --------------------  -------------------------------------------  -----------------------------
    Baseline              always predicts the training late rate       the bar every model must clear
    Logistic Regression   all columns, log + scaled                    best with all columns (Step 5)
    Naive Bayes           PCA keeping 95% of the variance              tied best with L1 (Step 5)
    KNN                   20 columns chosen by ANOVA, 50 neighbours    best for KNN (Step 5)
    Decision Tree         unscaled, depth <= 8, >= 20 orders per leaf  trees need no scaling
    Decision Tree         same, the from-scratch tree (Step 6)
      (from scratch)
    Random Forest         unscaled, 200 trees, >= 20 orders per leaf
    SVM (RBF kernel)      log + scaled, class weights balanced,        a kernel SVM trains in time
                          trained on 20,000 orders per fold            roughly quadratic in rows
    SVM (linear)          log + scaled, class weights balanced,        as good as the RBF kernel and
                          C = 0.1, all training orders                 much faster (Step 7, E32)

The SVM keeps the full preprocessing of each training fold; only the SVM
step itself learns from a stratified sample of 20,000 of its orders (see
Subsampled). It is scored on every validation order.
"""
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC, LinearSVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.metaestimators import available_if

from src.config import RANDOM_STATE
from src.pipeline import build_pipeline
from src.scratch.decision_tree import GiniDecisionTree
from src.selection import build_selector

SVM_TRAINING_ROWS = 20_000
TREE_PREPROCESSING = {"scale": False, "log_transform": False}  # trees split on raw values


def _inner_has(attribute):
    """Offer a method only if the wrapped classifier has it (SVC: no predict_proba)."""
    return lambda self: hasattr(self.estimator, attribute)


class Subsampled(ClassifierMixin, BaseEstimator):
    """Fit a classifier on a stratified random sample of the training rows.

    Used for the kernel SVM, whose training time grows roughly with the
    square of the number of rows. With max_samples or fewer rows, all rows
    are used. Prediction uses the fitted classifier as is.
    """

    def __init__(self, estimator, max_samples=SVM_TRAINING_ROWS, random_state=RANDOM_STATE):
        self.estimator = estimator
        self.max_samples = max_samples
        self.random_state = random_state

    def fit(self, X, y):
        if len(y) > self.max_samples:
            X, _, y, _ = train_test_split(X, y, train_size=self.max_samples, stratify=y,
                                          random_state=self.random_state)
        self.estimator_ = clone(self.estimator).fit(X, y)
        self.classes_ = self.estimator_.classes_
        self.n_training_rows_ = len(y)
        return self

    def predict(self, X):
        return self.estimator_.predict(X)

    @available_if(_inner_has("decision_function"))
    def decision_function(self, X):
        return self.estimator_.decision_function(X)

    @available_if(_inner_has("predict_proba"))
    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)


def build_models(*, memory=None) -> dict:
    """Every compared model as an unfitted pipeline, keyed by display name (linear SVM added in Step 8)."""
    tree = dict(max_depth=8, min_samples_leaf=20)
    return {
        "Baseline (late rate)": DummyClassifier(strategy="prior"),
        "Logistic Regression": build_pipeline(LogisticRegression(max_iter=2000), memory=memory),
        "Naive Bayes": build_pipeline(GaussianNB(), selector=build_selector("pca"), memory=memory),
        "KNN": build_pipeline(KNeighborsClassifier(n_neighbors=50),
                              selector=build_selector("anova", k=20), memory=memory),
        "Decision Tree": build_pipeline(DecisionTreeClassifier(random_state=RANDOM_STATE, **tree),
                                        memory=memory, **TREE_PREPROCESSING),
        "Decision Tree (from scratch)": build_pipeline(GiniDecisionTree(**tree), memory=memory,
                                                       **TREE_PREPROCESSING),
        "Random Forest": build_pipeline(
            RandomForestClassifier(n_estimators=200, min_samples_leaf=20, random_state=RANDOM_STATE),
            memory=memory, **TREE_PREPROCESSING),
        "SVM (RBF kernel)": build_pipeline(Subsampled(SVC(class_weight="balanced")), memory=memory),
        "SVM (linear)": build_pipeline(LinearSVC(class_weight="balanced", C=0.1), memory=memory),
    }


# Step 9 (notebooks/07_tuning.ipynb, experiment log E39-E43). A searched setting replaced the
# Step 7 setting only when it beat it on later orders (time-ordered folds) by more than one
# standard error of the fold-by-fold difference. Logistic Regression, the linear SVM and
# Naive Bayes gained less than that, so they keep their Step 7 settings.
TUNED_SETTINGS = {
    "KNN": {"model__n_neighbors": 1000, "model__weights": "distance", "select__k": 20},
    "Decision Tree": {"model__max_depth": 10, "model__min_samples_leaf": 200, "model__class_weight": "balanced"},
    "Random Forest": {"model__min_samples_leaf": 50, "model__max_features": 0.2,
                      "model__class_weight": "balanced_subsample"},
    "SVM (RBF kernel)": {"model__estimator__C": 1, "model__estimator__gamma": 0.003},
}

# The model taken to the final test (Step 10): best on later orders, tied with the tuned RBF
# SVM, and the simplest and fastest of the two, with probability outputs.
FINAL_MODEL = "Logistic Regression"


def build_tuned_models(*, memory=None) -> dict:
    """Every model with its Step 9 settings (Step 7 settings where tuning did not help).

    The from-scratch tree keeps its Step 7 settings: it has no class weights,
    which the tuned scikit-learn tree uses.
    """
    models = build_models(memory=memory)
    for name, settings in TUNED_SETTINGS.items():
        models[name].set_params(**settings)
    return models
