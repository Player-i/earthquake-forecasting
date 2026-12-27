"""Daily regional count adjustment using completed ETAS exposure windows."""
import numpy as np


_WINDOW = 30
_PRIOR = 20.


def factor(times, query_times, days, expected, lag=0):
    """Return one positive multiplier per query, preserving input order.

    For query day d = floor(t), count all reports and sum regional ETAS
    expectations on [d - lag - 30, d - lag). Shrink their ratio toward
    one with 20 prior reports and 20 units of exposure. With lag=30 the
    history is the preceding, nonoverlapping window.

    times is the sorted catalog, including warmup. expected[i] integrates
    the fixed regional ETAS intensity over [days[i], days[i]+1), updating
    history causally. It must not come from evaluation controls. This
    adjustment uses regional ETAS residuals, not measured V5.4 exposure.
    """
    if (isinstance(lag, (bool, np.bool_)) or not isinstance(lag, (int, np.integer))
            or lag < 0):
        raise ValueError("Expected a nonnegative integer lag in days")
    times, query_times, days, expected = (
        np.asarray(a, dtype=float) for a in (times, query_times, days, expected))
    for a in (times, query_times, days, expected):
        if a.ndim != 1 or not np.isfinite(a).all():
            raise ValueError("Expected finite one-dimensional arrays")
    if (np.diff(times) < 0).any():
        raise ValueError("Expected sorted report times")
    if not len(days) or (days != np.floor(days)).any() or (np.diff(days) != 1).any():
        raise ValueError("Expected consecutive integer days")
    if expected.shape != days.shape or (expected < 0).any():
        raise ValueError("Expected one nonnegative exposure per day")

    # A day uses the same state at midnight and at every later query on it.
    end, inverse = np.unique(np.floor(query_times), return_inverse=True)
    end -= int(lag)
    start = end - _WINDOW
    if (start < days[0]).any() or (end > days[-1] + 1).any():
        raise ValueError("Incomplete daily exposure for requested history")

    n = np.searchsorted(times, end, side="left") - np.searchsorted(times, start, side="left")
    index = (start - days[0]).astype(np.intp)
    exposure = expected[index[:, None] + np.arange(_WINDOW)].sum(axis=1)
    return ((n + _PRIOR) / (exposure + _PRIOR))[inverse]
