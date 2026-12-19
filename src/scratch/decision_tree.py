"""A Gini decision tree classifier written from scratch with NumPy.

How it learns
-------------
Starting with all training orders in one node, the tree repeatedly splits a
node in two with a question of the form "is column f <= t?". It picks the
question that makes the two child nodes as pure as possible, measured by Gini
impurity:

    Gini(node) = 1 - sum over classes k of p_k^2

where p_k is the share of the node's orders in class k. A pure node (all
on time, or all late) has Gini 0; a 50/50 node has Gini 0.5.

For a split of n orders into n_L (left) and n_R (right), the tree minimises
the weighted impurity of the children,

    n_L * Gini(left) + n_R * Gini(right),

which is the same as maximising the impurity decrease. Every column is tried,
and for each column every threshold halfway between two neighbouring distinct
values. A node becomes a leaf when it is pure, when max_depth is reached, when
it has fewer than min_samples_split orders, or when no split leaves at least
min_samples_leaf orders on each side.

Prediction: an order goes down the tree, left when its value is <= the
threshold and right otherwise, until it reaches a leaf. Its score is the share
of late training orders in that leaf.

Matching scikit-learn
---------------------
The rules above are the ones scikit-learn's DecisionTreeClassifier uses, so
on the same inputs both build the same tree (checked in tests and in
notebooks/04_scratch_decision_tree.ipynb). Like scikit-learn, values are
stored as 32-bit floats and thresholds are midpoints computed in 64 bits.
One difference: when two columns give exactly the same impurity, this tree
takes the one that comes first, while scikit-learn takes the first in a random
order of the columns. That can change which column a node uses, though both
then separate the orders equally well.

Only the interface (get_params, set_params, score) is inherited from
scikit-learn, so the tree can sit inside a Pipeline and be cross-validated.
The learning and prediction algorithm uses NumPy only.
"""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.exceptions import NotFittedError

LEAF = -1                 # child index of a leaf (as in scikit-learn)
FEATURE_THRESHOLD = 1e-7  # values closer than this count as equal
EPSILON = np.finfo(np.float64).eps


def _fmt(value) -> str:
    """Short readable number: whole numbers from 1,000 up, else 4 significant digits."""
    value = float(value)
    return f"{value:,.0f}" if abs(value) >= 1000 else f"{value:.4g}"


def gini(counts: np.ndarray) -> float:
    """Gini impurity of a node from its class counts."""
    total = counts.sum()
    return 1.0 - float(np.sum(counts * counts)) / (total * total)


class GiniDecisionTree(ClassifierMixin, BaseEstimator):
    """Decision tree classifier that splits on Gini impurity.

    max_depth          longest path from the root to a leaf (None: no limit)
    min_samples_split  a node with fewer orders than this becomes a leaf
    min_samples_leaf   every leaf keeps at least this many training orders

    After fit, the tree is stored node by node in arrays, in the order the
    nodes were created (root 0, then its left subtree, then its right one):
    children_left_, children_right_, feature_, threshold_ (LEAF = -1 for
    leaves), value_ (class shares), n_node_samples_ and impurity_.
    """

    def __init__(self, max_depth=None, min_samples_split=2, min_samples_leaf=1):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf

    # ------------------------------------------------------------------ fit
    def fit(self, X, y):
        X = self._check_X(X)
        y = np.asarray(y).ravel()
        if len(y) != len(X):
            raise ValueError(f"X has {len(X)} rows but y has {len(y)} values")
        if self.min_samples_leaf < 1 or self.min_samples_split < 2:
            raise ValueError("min_samples_leaf must be >= 1 and min_samples_split >= 2")

        self.classes_, y_index = np.unique(y, return_inverse=True)
        self.n_features_in_ = X.shape[1]
        self._X = X
        self._one_hot = np.eye(len(self.classes_))[y_index]  # row i: 1 in its class column
        self._max_depth = np.inf if self.max_depth is None else self.max_depth
        self._nodes = []

        self._grow(np.arange(len(X)), depth=0)

        nodes = self._nodes
        self.children_left_ = np.array([n["left"] for n in nodes])
        self.children_right_ = np.array([n["right"] for n in nodes])
        self.feature_ = np.array([n["feature"] for n in nodes])
        self.threshold_ = np.array([n["threshold"] for n in nodes], dtype=np.float64)
        self.n_node_samples_ = np.array([n["n"] for n in nodes])
        self.impurity_ = np.array([n["impurity"] for n in nodes])
        counts = np.array([n["counts"] for n in nodes])
        self.value_ = counts / counts.sum(axis=1, keepdims=True)
        self.feature_importances_ = self._importances(counts)
        del self._X, self._one_hot, self._nodes  # the training data is not kept
        return self

    def _grow(self, rows: np.ndarray, depth: int) -> int:
        """Create the node for these training rows and, if allowed, split it.

        Returns the node's index. Nodes are numbered as they are created:
        the node itself first, then its left subtree, then its right subtree.
        """
        counts = self._one_hot[rows].sum(axis=0)
        impurity = gini(counts)
        node = len(self._nodes)
        self._nodes.append({"left": LEAF, "right": LEAF, "feature": LEAF, "threshold": LEAF,
                            "n": len(rows), "impurity": impurity, "counts": counts})

        n = len(rows)
        is_leaf = (depth >= self._max_depth
                   or n < self.min_samples_split
                   or n < 2 * self.min_samples_leaf
                   or impurity <= EPSILON)
        split = None if is_leaf else self._best_split(rows, counts)
        if split is None:
            return node

        feature, threshold = split
        goes_left = self._X[rows, feature] <= threshold
        self._nodes[node].update(feature=feature, threshold=threshold)
        self._nodes[node]["left"] = self._grow(rows[goes_left], depth + 1)
        self._nodes[node]["right"] = self._grow(rows[~goes_left], depth + 1)
        return node

    def _best_split(self, rows: np.ndarray, counts: np.ndarray):
        """Find the (column, threshold) with the lowest weighted child impurity.

        Returns None if no column can be split while keeping at least
        min_samples_leaf rows on each side.
        """
        n = len(rows)
        X = self._X[rows]
        one_hot = self._one_hot[rows]
        n_left = np.arange(1, n, dtype=np.float64)  # position j: the first j+1 sorted rows go left
        n_right = n - n_left
        big_enough = (n_left >= self.min_samples_leaf) & (n_right >= self.min_samples_leaf)

        best_score, best = -np.inf, None
        for feature in range(X.shape[1]):
            order = np.argsort(X[:, feature], kind="stable")
            values = X[order, feature]
            if values[-1] <= values[0] + FEATURE_THRESHOLD:
                continue  # constant within this node

            # A threshold can only fall between two different neighbouring values.
            allowed = big_enough & (values[1:] > values[:-1] + FEATURE_THRESHOLD)
            if not allowed.any():
                continue

            # Class counts left of each position, and right of it, in one pass.
            left_counts = np.cumsum(one_hot[order], axis=0)[:-1]
            right_counts = counts - left_counts
            gini_left = 1.0 - (left_counts * left_counts).sum(axis=1) / (n_left * n_left)
            gini_right = 1.0 - (right_counts * right_counts).sum(axis=1) / (n_right * n_right)
            # Higher is better: minus the weighted impurity of the two children.
            score = -n_right * gini_right - n_left * gini_left
            score[~allowed] = -np.inf

            position = int(np.argmax(score))
            if score[position] > best_score:
                low, high = float(values[position]), float(values[position + 1])
                threshold = low / 2.0 + high / 2.0
                if threshold == high or np.isinf(threshold):
                    threshold = low  # the midpoint rounded up to the upper value
                best_score, best = score[position], (feature, threshold)
        return best

    def _importances(self, counts: np.ndarray) -> np.ndarray:
        """Total impurity decrease from each column's splits, scaled to sum to 1."""
        weighted = self.n_node_samples_ * self.impurity_
        importances = np.zeros(self.n_features_in_)
        for node in np.flatnonzero(self.children_left_ != LEAF):
            left, right = self.children_left_[node], self.children_right_[node]
            importances[self.feature_[node]] += weighted[node] - weighted[left] - weighted[right]
        total = importances.sum()
        return importances / total if total > 0 else importances

    # -------------------------------------------------------------- predict
    def apply(self, X) -> np.ndarray:
        """Index of the leaf each row ends up in."""
        X = self._check_X(X, fitted=True)
        node = np.zeros(len(X), dtype=int)
        while True:
            inner = self.children_left_[node] != LEAF
            if not inner.any():
                return node
            rows = np.flatnonzero(inner)
            at = node[rows]
            goes_left = X[rows, self.feature_[at]] <= self.threshold_[at]
            node[rows] = np.where(goes_left, self.children_left_[at], self.children_right_[at])

    def predict_proba(self, X) -> np.ndarray:
        """Class shares of the leaf each row reaches (columns ordered as classes_)."""
        leaves = self.apply(X)  # checks the tree is fitted
        return self.value_[leaves]

    def predict(self, X) -> np.ndarray:
        """Most common class of the leaf each row reaches (threshold 0.5 for two classes)."""
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]

    # ------------------------------------------------------------ inspect
    def get_depth(self) -> int:
        self._check_fitted()
        depth = np.zeros(len(self.feature_), dtype=int)
        for node in range(len(self.feature_)):  # parents come before children
            for child in (self.children_left_[node], self.children_right_[node]):
                if child != LEAF:
                    depth[child] = depth[node] + 1
        return int(depth.max())

    def get_n_leaves(self) -> int:
        self._check_fitted()
        return int(np.sum(self.children_left_ == LEAF))

    def decision_path(self, x) -> list[int]:
        """Nodes one row passes through, from the root to its leaf."""
        x = self._check_X(np.reshape(x, (1, -1)), fitted=True)[0]
        path = [0]
        while self.children_left_[path[-1]] != LEAF:
            node = path[-1]
            goes_left = x[self.feature_[node]] <= self.threshold_[node]
            path.append(self.children_left_[node] if goes_left else self.children_right_[node])
        return [int(node) for node in path]

    def explain(self, x, feature_names=None, class_names=None) -> str:
        """Describe, step by step, how the tree reaches its prediction for one row.

        Each line gives the node, the question asked, the row's value and the
        branch taken; the last line gives the leaf and its class shares.
        """
        names = self._names(feature_names)
        x = self._check_X(np.reshape(x, (1, -1)), fitted=True)[0]
        lines = []
        path = self.decision_path(x)
        for node, child in zip(path, path[1:]):
            feature, threshold = self.feature_[node], self.threshold_[node]
            goes_left = child == self.children_left_[node]
            lines.append(f"node {node}: {names[feature]} = {_fmt(x[feature])} "
                         f"{'<=' if goes_left else '>'} {_fmt(threshold)} -> {'left' if goes_left else 'right'}")
        lines.append(f"leaf {path[-1]}: {self._leaf_summary(path[-1], class_names)}")
        return "\n".join(lines)

    def export_text(self, feature_names=None, class_names=None, max_depth=None) -> str:
        """The tree as indented text, one question or leaf per line."""
        self._check_fitted()
        names = self._names(feature_names)
        lines = []

        def write(node, depth):
            indent = "|   " * depth + "|--- "
            if self.children_left_[node] == LEAF:
                lines.append(f"{indent}leaf {node}: {self._leaf_summary(node, class_names)}")
                return
            if max_depth is not None and depth >= max_depth:
                lines.append(f"{indent}... ({self.n_node_samples_[node]:,} orders, branch not shown)")
                return
            name, threshold = names[self.feature_[node]], _fmt(self.threshold_[node])
            lines.append(f"{indent}{name} <= {threshold}")
            write(self.children_left_[node], depth + 1)
            lines.append(f"{indent}{name} >  {threshold}")
            write(self.children_right_[node], depth + 1)

        write(0, 0)
        return "\n".join(lines)

    def _leaf_summary(self, node, class_names=None) -> str:
        labels = class_names if class_names is not None else [str(c) for c in self.classes_]
        shares = ", ".join(f"{label} {share:.3f}" for label, share in zip(labels, self.value_[node]))
        return f"{self.n_node_samples_[node]:,} training rows | {shares}"

    def _names(self, feature_names):
        if feature_names is None:
            return [f"x[{i}]" for i in range(self.n_features_in_)]
        if len(feature_names) != self.n_features_in_:
            raise ValueError(f"Expected {self.n_features_in_} feature names, got {len(feature_names)}")
        return list(feature_names)

    # ------------------------------------------------------------- helpers
    def _check_fitted(self):
        if not hasattr(self, "feature_"):
            raise NotFittedError("This GiniDecisionTree is not fitted yet; call fit first.")

    def _check_X(self, X, fitted=False) -> np.ndarray:
        if fitted:
            self._check_fitted()
        X = np.asarray(X, dtype=np.float32)
        if X.ndim != 2:
            raise ValueError("X must be a 2-D array (rows = orders, columns = features)")
        if np.isnan(X).any():
            raise ValueError("X contains missing values; impute them first")
        if fitted and X.shape[1] != self.n_features_in_:
            raise ValueError(f"X has {X.shape[1]} columns; the tree was fitted on {self.n_features_in_}")
        return X
