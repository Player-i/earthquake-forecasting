"""Causal reweighting of six fixed intensity multipliers.

Only realized, earlier report times update the state. The evaluation controls
are sampled over the whole interval and cannot act as online exposure data.
Consequently this is a relative event-score heuristic. Persistent scale bias
cancels in the weight updates, but transient overprediction can be rewarded.
Full likelihood evaluation must still charge the integrated count penalty.
"""
import numpy as np

ARMS = ("geometry", "recovery", "context", "spatial", "visibility", "joint")
_LIMIT = np.log(2.)
_SLOW_STEP = 1. - 2.**(-1. / 128.)


def _states(t, values):
    """Return the state immediately after each distinct report time in days."""
    times, group, n = np.unique(t, return_inverse=True, return_counts=True)
    # Give one vote per timestamp, even if it contains multiple reports.
    means = np.column_stack([np.bincount(group, weights=x) for x in np.log(values).T])
    relative = means / n[:, None]
    relative -= relative.mean(axis=1, keepdims=True)
    evidence = np.zeros_like(relative)
    reference = relative[0].copy()
    discount = np.exp2(-np.diff(times) - 1. / 16.)
    for i in range(1, len(times)):
        innovation = np.clip(relative[i] - reference, -_LIMIT, _LIMIT)
        evidence[i] = discount[i - 1] * evidence[i - 1] + innovation
        reference += _SLOW_STEP * innovation
    return times, evidence


def pool(frame, mult, return_weights=False):
    """Average intensities in original row order. Optionally return (pool, weights).

    The N by 6 audit weights follow ARMS order. Only t (days) and the Boolean
    is_target field of frame are used. A multiplier vector must already be an
    out-of-sample, strict-history prediction for every event and control.
    """
    t = frame["t"].to_numpy(dtype=float)
    target = frame["is_target"].to_numpy()
    if target.dtype.kind != "b" or not np.isfinite(t).all():
        raise ValueError("Expected finite times and Boolean is_target")
    if any(key not in mult or np.shape(mult[key]) != t.shape for key in ARMS):
        raise ValueError("Missing or misaligned arm")
    values = np.column_stack([np.asarray(mult[key], dtype=float) for key in ARMS])
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Expected finite positive multipliers")

    weights = np.full_like(values, 1. / len(ARMS))
    if target.any():
        times, evidence = _states(t[target], values[target])
        # All controls and reports tied at t use exactly the same prior state.
        previous = np.searchsorted(times, t, side="left") - 1
        rows = previous >= 0
        j = previous[rows]
        decayed = evidence[j] * np.exp2(times[j] - t[rows])[:, None]
        odds = np.exp(np.clip(.25 * decayed, -2., 2.))
        weights[rows] = .5 / len(ARMS) + .5 * odds / odds.sum(axis=1, keepdims=True)
    result = (weights * values).sum(axis=1)
    if return_weights:
        return result, weights
    return result
