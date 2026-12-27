"""Shallow Extra Trees with leaf probabilities shrunk toward ancestor rates."""

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier


def _features(frame, columns):
    def col(name):
        return np.asarray(frame[name], dtype=float)

    def count(name):
        return np.log1p(np.maximum(col(name), 0.0))

    p = np.clip(col("omori"), 1e-6, 1 - 1e-6)
    features = [
        col("mag"), np.arcsinh(col("depth") / 20),
        np.log1p(np.maximum(col("start") - col("age"), 0)),
        np.log(p) - np.log1p(-p),
        count("n3"), count("n4"), count("n5"),
        (col("n4") + 0.5) / (col("n3") + 5),
    ]
    if "n" in columns:
        n = col("n")
        features.extend([
            col("cut"), count("n"), count("energy"),
            np.log1p(np.maximum(col("n3") - col("d1_3"), 0)),
            (n - col("d1")) / (n + 2),
            col("recent") / (n + 2),
            col("age") - col("last"),
            col("maxmag") - col("mag"), col("radial"),
        ])
    if "border" in columns:
        features.extend([count("border"), col("subduction")])
    if "speed" in columns:
        features.extend([col("convergence"), np.abs(col("shear"))])
    return np.nan_to_num(np.column_stack(features), nan=0, posinf=0, neginf=0)


def _tree_rates(estimator, x, prior):
    tree = estimator.tree_
    # Normalize both count and proportion representations of sklearn values.
    values = tree.value[:, 0, :]
    rates = values[:, 1] / values.sum(axis=1)
    rates[0] = prior
    # Parents precede their children. Give each child 24 observations at
    # the smoothed parent rate, retaining more local detail in large nodes.
    for parent in np.flatnonzero(tree.children_left >= 0):
        children = [tree.children_left[parent], tree.children_right[parent]]
        size = tree.n_node_samples[children]
        rates[children] = (size * rates[children] + 24 * rates[parent]) / (size + 24)
    return rates[estimator.apply(x)]


def predict(train, y, test):
    y = np.asarray(y, dtype=float).reshape(-1)
    prior = (y.sum() + 0.5) / (len(y) + 1)
    if not len(test) or np.unique(y).size < 2:
        return np.full(len(test), prior)

    forest = ExtraTreesClassifier(
        n_estimators=64, max_depth=5, min_samples_leaf=max(20, len(y) // 1000),
        max_features=0.65, criterion="entropy", random_state=1107, n_jobs=1,
    )
    forest.fit(_features(train, train.columns), y)
    x = _features(test, train.columns)
    probability = np.zeros(len(test))
    for estimator in forest.estimators_:
        probability += _tree_rates(estimator, x, prior)
    return np.clip(probability / len(forest.estimators_), 1e-6, 1 - 1e-6)
