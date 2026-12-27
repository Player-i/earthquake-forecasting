"""A small odds correction for unusually deep, still-active seed chains."""

import numpy as np
from scipy.special import expit, logit


def _design(frame):
    def column(key):
        return np.asarray(frame[key], dtype=float)

    prior = np.column_stack((column("base4"), column("base5")))
    prior = np.clip(prior, 1e-9, 1 - 1e-9)
    n = np.maximum(column("n3"), 1)
    # Only reports beyond the first can provide evidence of secondary links.
    support = (n - 1) / (n - 1 + 3)
    recent = np.maximum(column("recent"), 0)
    activity = recent / (1 + recent)
    # A third-generation link contributes to both nested depth indicators.
    depth = column("f07_seed_gen2_plus") + column("f07_seed_gen3_plus")
    signal = (support * depth)[:, None] * np.column_stack(
        (np.ones_like(n), 2 * activity - 1)
    )
    # Compare histories with similar opportunities to form links. Apply the
    # same reliability factor to the controls so singletons stay unchanged.
    controls = support[:, None] * np.column_stack((
        np.ones_like(n), np.log(n), support, activity, support * activity,
        column("last"), logit(prior[:, 1]),
    ))
    return prior, controls, signal


def predict(train, y, test):
    """Fit a shared shift at M4 and M5, with extra weight on M5."""
    p, controls, signal = _design(train)
    q, new_controls, new_signal = _design(test)
    # Project out count, recency and baseline risk in the training fold.
    # Weight by the information available for fitting the odds shift.
    weights = np.array([0.4, 1.0])
    info = (p * (1 - p) * weights).sum(axis=1)
    weighted = controls.T * info
    projection = np.linalg.solve(
        weighted @ controls + 0.01 * np.eye(controls.shape[1]),
        weighted @ signal,
    )
    x = signal - controls @ projection
    new_x = new_signal - new_controls @ projection
    scale = np.sqrt((info[:, None] * x**2).sum(axis=0) / max(info.sum(), 1e-9))
    scale = np.maximum(scale, 0.05)
    x = np.clip(x / scale, -3, 3)
    new_x = np.clip(new_x / scale, -3, 3)

    # A 0.10 log-odds prior SD per feature keeps sparse folds near base5.
    offsets = logit(p)
    beta = np.zeros(2)
    precision = 100 * np.eye(2)
    for _ in range(6):
        shift = (x * beta).sum(axis=1)
        prob = expit(offsets + shift[:, None])
        score = ((y[:, :2] - prob) * weights).sum(axis=1)
        curvature = (prob * (1 - prob) * weights).sum(axis=1)
        step = np.linalg.solve(
            (x.T * curvature) @ x + precision,
            (x * score[:, None]).sum(axis=0) - precision @ beta,
        )
        beta += step
        if np.max(np.abs(step)) < 1e-7:
            break
    correction = np.clip((new_x * beta).sum(axis=1), -0.35, 0.35)
    return expit(logit(q[:, 1]) + correction)
