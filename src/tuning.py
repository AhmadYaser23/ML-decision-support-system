"""Hyperparameter search for the compared models (Step 9, experiment 3).

The ranges come from the validation curves of Step 8
(notebooks/06_fit_curves.ipynb, experiment log E33-E38):

    model                 searched                                   why this range
    --------------------  -----------------------------------------  ------------------------------------
    Logistic Regression   alpha 0.1-100, class weights               flat below alpha 10; reference model
    SVM (linear)          C 0.0001-0.1, class weights                later orders favoured the smallest C
    Naive Bayes           PCA or L1 selection, variance smoothing    tied best selection steps (Step 5)
    KNN                   k 200-1,500, ANOVA columns, vote weights   k = 50 overfits; best k was the largest
    Decision Tree         depth 5-10, orders per leaf, class weights validation peaked at depth 6-8
    Random Forest         orders per leaf 5-50, columns per split,   leaf size mattered little; the other
                          class weights                              settings are untested
    SVM (RBF kernel)      C and gamma around the defaults            not covered by Step 8

Every combination is cross-validated with the same folds (grid search), so
two settings can be compared fold by fold.
"""
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.model_selection import GridSearchCV

from src.evaluation import SCORING, make_cv
from src.selection import build_selector


def param_grids() -> dict:
    """The search space of each model, keyed by its name in src.models.build_models.

    Parameter names follow the pipeline's steps (preprocess, select, model).
    A function rather than a constant, so every call gets fresh selector objects.
    """
    return {
        "Logistic Regression": {
            "model__alpha": [0.1, 1, 10, 100],
            "model__class_weight": [None, "balanced"],
        },
        "SVM (linear)": {
            "model__C": [0.0001, 0.001, 0.01, 0.1],
            "model__class_weight": [None, "balanced"],
        },
        "Naive Bayes": {
            "select": [build_selector("pca"), build_selector("l1")],
            "model__var_smoothing": [1e-9, 1e-4, 1e-2, 1e-1],
        },
        "KNN": {
            "model__n_neighbors": [200, 400, 700, 1000, 1500],
            "select__k": [10, 15, 20, 30],
            "model__weights": ["uniform", "distance"],
        },
        "Decision Tree": {
            "model__max_depth": [5, 6, 7, 8, 10],
            "model__min_samples_leaf": [10, 20, 50, 100, 200],
            "model__class_weight": [None, "balanced"],
        },
        "Random Forest": {
            "model__min_samples_leaf": [5, 10, 20, 50],
            "model__max_features": ["sqrt", 0.2, 0.4],
            "model__class_weight": [None, "balanced_subsample"],
        },
        "SVM (RBF kernel)": {
            "model__estimator__C": [0.1, 1, 10],
            "model__estimator__gamma": [0.003, "scale", 0.03],
        },
    }


def label(value) -> str:
    """Short text for a setting's value, for tables and charts."""
    if value is None:
        return "none"
    if isinstance(value, BaseEstimator):
        return type(value).__name__
    return f"{value:g}" if isinstance(value, float) else str(value)


def _short_names(keys: list[str]) -> dict[str, str]:
    """model__max_depth -> max_depth, unless two settings would get the same name."""
    short = {key: key.split("__")[-1] for key in keys}
    clashes = {name for name in short.values() if list(short.values()).count(name) > 1}
    return {key: key if name in clashes else name for key, name in short.items()}


def grid_search_scores(estimator, param_grid: dict, X, y, *, cv=None,
                       n_jobs: int | None = None) -> pd.DataFrame:
    """Cross-validate every combination of param_grid; one row per combination, best first.

    Columns: params (the settings as a dict, ready for set_params), one text
    column per setting, PR-AUC and ROC-AUC mean and std over the folds, mean
    fit time, the PR-AUC rank, and the PR-AUC of every fold (fold 1, fold 2, ...).
    """
    search = GridSearchCV(estimator, param_grid, scoring=SCORING, refit=False, cv=cv or make_cv(),
                          n_jobs=n_jobs, error_score="raise")
    search.fit(X, y)
    result = search.cv_results_
    names = _short_names(list(param_grid))
    scores = pd.DataFrame({"params": result["params"]})
    for key, name in names.items():
        scores[name] = [label(params[key]) for params in result["params"]]
    for metric in SCORING:
        scores[f"val_{metric} mean"] = result[f"mean_test_{metric}"]
        scores[f"val_{metric} std"] = result[f"std_test_{metric}"]
    scores["fit_seconds"] = result["mean_fit_time"]
    scores["rank"] = result["rank_test_pr_auc"]
    for fold in range(search.n_splits_):
        scores[f"fold {fold + 1}"] = result[f"split{fold}_test_pr_auc"]
    return scores.sort_values(["rank", "fit_seconds"]).reset_index(drop=True)
