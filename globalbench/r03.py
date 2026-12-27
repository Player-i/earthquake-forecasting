"""Shallow log-loss boosting on information available at issue time."""

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier


def _features(frame, columns):
    def value(name):
        return np.asarray(frame[name], dtype=float)

    features = [value(name) for name in columns]
    n3 = value("n3")
    # Shrink the fraction above M4 toward a one-in-ten magnitude tail.
    features.append((value("n4") + 1.0) / (n3 + 10.0))
    if "recent" in columns:
        # Separate late activity from the total productivity of the sequence.
        features.extend([
            np.maximum(n3 - value("d1_3"), 0.0),
            np.maximum(value("n4") - value("d1_4"), 0.0),
            value("recent") / (value("n") + 2.0),
            value("maxmag") - value("mag"),
        ])
    x = np.column_stack(features)
    x[~np.isfinite(x)] = np.nan
    return x


def predict(train, y, test):
    if len(test) == 0:
        return np.empty(0, dtype=float)
    y = np.asarray(y, dtype=float).reshape(-1)
    if np.unique(y).size < 2:
        return np.full(len(test), (y.sum() + 0.5) / (len(y) + 1.0))

    columns = ["omori", "mag", "depth", "radius", "age", "start",
               "n3", "n4", "n5", "n6", "n7"]
    if "recent" in train:
        columns.extend(["cut", "n", "recent", "last6", "last", "maxmag",
                        "energy", "radial", "outer"])
    for name in ("border", "subduction", "transform", "spreading",
                 "speed", "convergence", "shear"):
        if name in train:
            columns.append(name)

    model = HistGradientBoostingClassifier(
        loss="log_loss", max_iter=72, learning_rate=0.08,
        max_depth=3, max_leaf_nodes=5, max_bins=63,
        min_samples_leaf=max(30, min(120, len(y) // 300)),
        l2_regularization=5.0, early_stopping=False, random_state=303,
    )
    model.fit(_features(train, columns), y)
    p = model.predict_proba(_features(test, columns))[:, 1]
    return np.clip(p, 1e-6, 1.0 - 1e-6)
