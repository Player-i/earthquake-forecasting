"""Paired circular block bootstrap for the frozen V5.27 and V5.28 panels."""

import numpy as np


def paired(delta, events):
    """Return total log difference, per-event gain and percentile intervals.

    Inputs are aligned chronological block totals from one panel. Include
    quiet blocks since they contribute to the compensator. Restart the same
    random stream for each comparison and draw length 2 before length 6.
    """
    d = np.asarray(delta, dtype=float)
    n = np.asarray(events, dtype=float)
    if d.ndim != 1 or n.shape != d.shape or not d.size:
        raise ValueError("expected matching nonempty block vectors")
    if (not np.isfinite(d).all() or not np.isfinite(n).all()
            or (n < 0).any() or (n != np.floor(n)).any() or not n.any()):
        raise ValueError("expected finite scores and valid counts with at least one target")

    result = {"nats": float(d.sum()), "gain": float(np.exp(d.sum() / n.sum()))}
    rng = np.random.default_rng(527)
    for length in (2, 6):
        runs = (d.size + length - 1) // length
        start = rng.integers(d.size, size=(10_000, runs, 1))
        idx = ((start + np.arange(length)) % d.size).reshape(10_000, -1)[:, :d.size]
        counts = n[idx].sum(axis=1)
        keep = counts > 0
        gains = np.exp(d[idx].sum(axis=1)[keep] / counts[keep])
        low, high = np.quantile(gains, [0.025, 0.975])
        result[f"lo{length}"] = float(low)
        result[f"hi{length}"] = float(high)
    return result
