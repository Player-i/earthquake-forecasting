"""A frozen forecast may miss broad interactions between activity and mechanics.

For example, coherent thrust motion or positive stress may matter only in
already active sequences. Shallow randomized trees pool similar sequences
and estimate one regularized log-odds adjustment to the frozen probability.
"""

import numpy as np
from scipy.special import expit, logit
from sklearn.ensemble import ExtraTreesRegressor


def _features(frame):
    columns = [
        "p", "mag", "depth", "radius", "n3", "n4",
        "fm_ok", "fm_thrust", "fm_normal", "fm_strike", "fm_coherence",
        "gps_ok", "gps_shear", "gps_dilation", "gps_misfit",
        "grid_ok", "grid_shear", "grid_dilation",
        "stress_count", "stress_signed", "stress_abs", "stress_positive",
    ]
    fault_style = frame["fm_coherence"] * (frame["fm_thrust"] - frame["fm_normal"])
    stress_balance = frame["stress_signed"] / (1.0 + frame["stress_abs"])
    return np.column_stack((frame[columns].to_numpy(dtype=float), fault_style, stress_balance))


def predict(train, y, test):
    p = train["p"].to_numpy(dtype=float)
    residual = np.asarray(y, dtype=float) - p
    curvature = p * (1.0 - p)
    # Limit the influence of near-certain forecasts on split selection.
    weight = np.maximum(curvature, 0.05)
    x = _features(train)
    forest = ExtraTreesRegressor(
        n_estimators=96, max_depth=2, min_samples_leaf=80,
        max_features=0.4, random_state=6, n_jobs=1,
    )
    forest.fit(x, residual / weight, sample_weight=weight)

    # Recompute each leaf's Newton step using the actual Bernoulli curvature.
    # A zero-centered quadratic penalty damps leaves with little information.
    x_test = _features(test)
    correction = np.zeros(len(test))
    for tree in forest.estimators_:
        leaf = tree.apply(x)
        score = np.bincount(leaf, weights=residual)
        information = np.bincount(leaf, weights=curvature)
        step = score / (information + 12.0)
        correction += np.clip(step[tree.apply(x_test)], -0.75, 0.75)

    offset = logit(test["p"].to_numpy(dtype=float))
    return expit(offset + 0.4 * correction / len(forest.estimators_))
