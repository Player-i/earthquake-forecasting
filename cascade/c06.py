"""Estimate how much to trust changes in small-report counts during bursts."""

import numpy as np
from scipy.special import expit, logit


def _inputs(frame):
    def col(key):
        return np.nan_to_num(np.asarray(frame[key], dtype=float))

    n = np.maximum(col("n3"), 1.0)
    early = col("d1")
    late = n - early
    # Exposure to crowding for a randomly chosen report, excluding itself.
    peers = sum(col(f"tBin{k}") * (col(f"tBin{k}") - 1) for k in range(8)) / n
    busy = peers / (peers + 2.0)

    # Historical frequencies describe recorded events, not true completeness.
    local_weight = col("local3") / (col("local3") + 24.0)
    capture = local_weight * col("locCapture") + (1 - local_weight) * col("areaCapture")
    drift = local_weight * col("locDrift") + (1 - local_weight) * col("areaDrift")
    q = np.clip(capture, 0.10, 0.90)
    deficit = (n * q - (n - col("n35"))) / np.sqrt((n + 4) * q * (1 - q))
    # A change in composition is only informative if both days were sampled.
    overlap = np.sqrt(np.maximum(early * late / n, 0.0))
    x = np.column_stack((
        busy * np.clip(deficit, -3, 3),
        np.clip(overlap * col("shiftLow"), -1, 1),
        busy * (q - 0.6),
        busy * np.clip(drift, -0.4, 0.4),
    ))
    p = np.clip(np.column_stack([col(f"base{k}") for k in (4, 5, 6)]), 1e-9, 1 - 1e-9)
    controls = np.column_stack((np.ones_like(n), logit(p[:, 0]), np.log1p(n),
                                busy, np.clip(col("decayErr"), -4, 4)))
    return x, controls, p


def predict(train, y, test):
    x, controls, p = _inputs(train)
    xt, ct, pt = _inputs(test)
    # One penalized logistic score step about the calibrated forecasts. Pool
    # thresholds for a common rate effect, with less weight on nested hits.
    weight = np.array([1.0, 0.7, 0.3])
    information = (p * (1 - p)) @ weight
    score = (np.asarray(y, dtype=float) - p) @ weight

    # Remove predictable effects of activity, ordinary decay and baseline risk.
    # Use exactly the training projection at prediction time.
    cw = controls.T * information
    projection = np.linalg.solve(cw @ controls + 1e-6 * np.eye(controls.shape[1]), cw @ x)
    x = x - controls @ projection
    xt = xt - ct @ projection
    scale = np.sqrt((information @ (x * x)) / max(information.sum(), 1.0))
    scale = np.maximum(scale, [0.30, 0.10, 0.05, 0.04])
    x = np.clip(x / scale, -3, 3)
    xt = np.clip(xt / scale, -3, 3)
    hessian = (x.T * information) @ x
    beta = np.linalg.solve(hessian + 160.0 * np.eye(x.shape[1]), x.T @ score)
    adjustment = np.clip(xt @ beta, -0.30, 0.30)
    return expit(logit(pt[:, 1]) + adjustment)
