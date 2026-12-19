"""Check the from-scratch tree against scikit-learn's DecisionTreeClassifier.

Both trees choose, at every node, the split with the lowest weighted Gini
impurity of the children. When two different splits tie exactly, they may
choose differently (this tree takes the first column, scikit-learn the first
in a random order), and from there on their subtrees hold different orders
and cannot be compared. So the check walks both trees together from the root
and, at every node they share, accepts either

    the same split (same column and threshold), or
    a different split with exactly the same weighted impurity (a tie),

and anything else counts as a mismatch, which would mean a bug.
"""
import numpy as np

from src.scratch.decision_tree import LEAF, GiniDecisionTree


def _weighted_child_impurity(X, y_index, rows, feature, threshold, n_classes):
    total = 0.0
    goes_left = X[rows, feature] <= threshold
    for side in (rows[goes_left], rows[~goes_left]):
        counts = np.bincount(y_index[side], minlength=n_classes).astype(np.float64)
        total += len(side) - float(np.sum(counts * counts)) / len(side)  # = n * Gini
    return total


def _left_counts(X, y_index, rows, feature, threshold, n_classes):
    """Class counts of the rows a split sends left."""
    left = rows[X[rows, feature] <= threshold]
    return np.bincount(y_index[left], minlength=n_classes).tolist()


def compare_with_sklearn(scratch: GiniDecisionTree, sklearn_tree, X, y) -> dict:
    """Walk both fitted trees from the root and classify every shared node.

    Returns counts of nodes that are identical, ties, or mismatches, the
    number of nodes in each tree, and the details of every tie ("tie_details":
    node numbers, rows in the node, both splits and their weighted impurity).
    X and y must be the training data of both trees.
    """
    X = np.asarray(X, dtype=np.float32)
    _, y_index = np.unique(np.asarray(y), return_inverse=True)
    n_classes = int(y_index.max()) + 1
    tree = sklearn_tree.tree_
    result = {"identical": 0, "ties": 0, "mismatches": 0,
              "scratch_nodes": len(scratch.feature_), "sklearn_nodes": tree.node_count,
              "tie_details": []}

    stack = [(0, 0, np.arange(len(X)))]
    while stack:
        a, b, rows = stack.pop()
        a_leaf, b_leaf = scratch.children_left_[a] == LEAF, tree.children_left[b] == -1
        if a_leaf and b_leaf:
            same = (scratch.n_node_samples_[a] == tree.n_node_samples[b]
                    and np.allclose(scratch.value_[a], tree.value[b, 0]))
            result["identical" if same else "mismatches"] += 1
            continue
        if a_leaf != b_leaf:
            result["mismatches"] += 1
            continue
        split_a = (scratch.feature_[a], scratch.threshold_[a])
        split_b = (tree.feature[b], tree.threshold[b])
        if split_a == split_b:
            result["identical"] += 1
            goes_left = X[rows, split_a[0]] <= split_a[1]
            stack += [(scratch.children_left_[a], tree.children_left[b], rows[goes_left]),
                      (scratch.children_right_[a], tree.children_right[b], rows[~goes_left])]
        else:
            score_a = _weighted_child_impurity(X, y_index, rows, *split_a, n_classes)
            score_b = _weighted_child_impurity(X, y_index, rows, *split_b, n_classes)
            tie = np.isclose(score_a, score_b, rtol=0, atol=1e-9)
            result["ties" if tie else "mismatches"] += 1
            if tie:
                result["tie_details"].append({
                    "scratch_node": int(a), "sklearn_node": int(b), "rows": len(rows),
                    "scratch_split": (int(split_a[0]), float(split_a[1])),
                    "sklearn_split": (int(split_b[0]), float(split_b[1])),
                    "weighted_impurity": score_a,
                    "scratch_left_counts": _left_counts(X, y_index, rows, *split_a, n_classes),
                    "sklearn_left_counts": _left_counts(X, y_index, rows, *split_b, n_classes),
                })
    return result
