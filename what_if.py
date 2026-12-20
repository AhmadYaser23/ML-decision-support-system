"""Quick what-if experiments for the practical defense.

Each command changes one thing, re-runs 5-fold cross-validation on the
training set (never the test set) and prints training and validation scores,
so a prediction about the change can be checked in about a minute.

Run from the project folder, with the virtual environment active:

    python what_if.py knn --k 1 10 50 200 1000
    python what_if.py tree --depth 2 4 8 12 none
    python what_if.py tree --depth 4 8 --scratch
    python what_if.py drop promised_days customer_state "seller history"
    python what_if.py threshold 0.1 0.2 0.3 0.5
    python what_if.py threshold 0.14 0.2 --cost 7
    python what_if.py scaling
    python what_if.py trace --depth 2 --order 0

Add --time to validate on later orders (time-ordered folds) instead of
random folds. Needs the dataset in data/raw/ (see README).
"""
import argparse
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

from src.config import RANDOM_STATE
from src.dataset import load_train
from src.decision import cost_curve, out_of_fold_scores
from src.evaluation import cv_scores, make_cv, make_time_cv, sort_by_time
from src.models import TREE_PREPROCESSING
from src.pipeline import build_pipeline, output_features
from src.preprocessing import build_preprocessor
from src.scratch.decision_tree import GiniDecisionTree
from src.selection import FEATURE_GROUPS, build_selector

pd.set_option("display.width", 120)


def data(time_ordered: bool):
    X, y = load_train()
    if time_ordered:
        X, y = sort_by_time(X, y)
        return X, y, make_time_cv()
    return X, y, make_cv()


def report(rows: list[dict], label: str) -> None:
    table = pd.DataFrame(rows).set_index(label)
    table["gap"] = table["train PR-AUC"] - table["val PR-AUC"]
    print(table.round(3).to_string())


def evaluate(model, X, y, cv) -> dict:
    start = time.time()
    s = cv_scores(model, X, y, cv=cv, return_train_score=True)
    return {"train PR-AUC": s["train_pr_auc"].mean(), "val PR-AUC": s["val_pr_auc"].mean(),
            "val ROC-AUC": s["val_roc_auc"].mean(), "seconds": time.time() - start}


def knn(args):
    # Step 7 setting: 20 columns chosen by ANOVA; only the number of neighbours changes.
    X, y, cv = data(args.time)
    rows = []
    for k in args.k:
        model = build_pipeline(KNeighborsClassifier(n_neighbors=k), selector=build_selector("anova", k=20))
        rows.append({"k": k, **evaluate(model, X, y, cv)})
    report(rows, "k")


def tree(args):
    X, y, cv = data(args.time)
    rows = []
    for depth in args.depth:
        depth = None if str(depth).lower() == "none" else int(depth)
        cls = GiniDecisionTree(max_depth=depth, min_samples_leaf=20) if args.scratch else \
            DecisionTreeClassifier(max_depth=depth, min_samples_leaf=20, random_state=RANDOM_STATE)
        rows.append({"max_depth": str(depth), **evaluate(build_pipeline(cls, **TREE_PREPROCESSING), X, y, cv)})
    report(rows, "max_depth")


def drop(args):
    # Logistic Regression (the final model) with all inputs, then without each named input or group.
    X, y, cv = data(args.time)
    rows = [{"removed": "nothing", **evaluate(build_pipeline(LogisticRegression(max_iter=2000)), X, y, cv)}]
    for name in args.features:
        columns = FEATURE_GROUPS.get(name, [name])
        columns = [c for c in columns if c != "purchase_month"]  # never used by the models
        model = build_pipeline(LogisticRegression(max_iter=2000), exclude=tuple(columns))
        rows.append({"removed": name, **evaluate(model, X, y, cv)})
    report(rows, "removed")


def threshold(args):
    # Out-of-fold scores of the final model: every order is scored by a model that did not see it.
    X, y, cv = data(args.time)
    scores = out_of_fold_scores(build_pipeline(LogisticRegression(max_iter=2000)), X, y, cv)
    keep = scores.notna()
    y, scores = y[keep], scores[keep]
    curve = cost_curve(y, scores, thresholds=args.thresholds, cost_missed=args.cost)
    nothing = args.cost * y.mean()  # flag no order: every late order is missed
    curve["saved vs flag nothing"] = 1 - curve["cost"] / nothing
    late = y.to_numpy().astype(bool)
    for t in args.thresholds:
        flagged = scores.to_numpy() >= t
        tp, fp = int((late & flagged).sum()), int((~late & flagged).sum())
        fn, tn = int((late & ~flagged).sum()), int((~late & ~flagged).sum())
        print(f"threshold {t}: TP {tp:,}  FP {fp:,}  FN {fn:,}  TN {tn:,}")
    curve["F1"] = 2 * curve["precision"] * curve["recall"] / (curve["precision"] + curve["recall"])
    print(f"\ncost of a missed late order = {args.cost}, of a flag = 1; flagging nothing costs {nothing:.3f} per order")
    print(curve.round(3).to_string(index=False))


def scaling(args):
    # Experiment 1: KNN (k = 50, all columns) with and without standardisation.
    X, y, cv = data(args.time)
    rows = []
    for name, options in [("raw", {"scale": False, "log_transform": False}),
                          ("scaled", {"log_transform": False}), ("log + scaled", {})]:
        model = build_pipeline(KNeighborsClassifier(n_neighbors=50), **options)
        rows.append({"features": name, **evaluate(model, X, y, cv)})
    report(rows, "features")


def trace(args):
    # A small from-scratch tree on 2,000 training orders, then one order traced from root to leaf.
    X, y = load_train()
    sample = X.sample(2000, random_state=RANDOM_STATE)
    # Without the seller features: on its own training orders the target encoder uses their labels (E12).
    prep = build_preprocessor(**TREE_PREPROCESSING, include_month=False, seller_features=False).fit(sample, y[sample.index])
    names = list(prep.get_feature_names_out())
    Z = prep.transform(sample)
    tree = GiniDecisionTree(max_depth=args.depth, min_samples_leaf=20).fit(Z, y[sample.index].to_numpy())
    print(tree.export_text(feature_names=names, class_names=["on time", "late"]))
    row = Z[args.order]
    print(f"\nOrder {args.order} of the sample (actually {'late' if y[sample.index].iat[args.order] else 'on time'}):")
    print(tree.explain(row, feature_names=names, class_names=["on time", "late"]))
    root = tree.n_node_samples_[0]
    late = tree.value_[0][1]
    print(f"\nRoot Gini = 1 - ({1 - late:.4f}^2 + {late:.4f}^2) = {1 - (1 - late) ** 2 - late ** 2:.4f} over {root:,} orders")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--time", action="store_true", help="validate on later orders (time-ordered folds)")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("knn"); p.add_argument("--k", type=int, nargs="+", default=[1, 10, 50, 200, 1000])
    p.set_defaults(run=knn)
    p = sub.add_parser("tree"); p.add_argument("--depth", nargs="+", default=["2", "4", "8", "12", "none"])
    p.add_argument("--scratch", action="store_true", help="use the from-scratch tree"); p.set_defaults(run=tree)
    p = sub.add_parser("drop"); p.add_argument("features", nargs="+",
                                               help=f"inputs or groups: {', '.join(FEATURE_GROUPS)}")
    p.set_defaults(run=drop)
    p = sub.add_parser("threshold"); p.add_argument("thresholds", type=float, nargs="+")
    p.add_argument("--cost", type=float, default=5, help="cost of a missed late order (a flag costs 1)")
    p.set_defaults(run=threshold)
    p = sub.add_parser("scaling"); p.set_defaults(run=scaling)
    p = sub.add_parser("trace"); p.add_argument("--depth", type=int, default=2)
    p.add_argument("--order", type=int, default=0, help="row of the 2,000-order sample to trace")
    p.set_defaults(run=trace)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
