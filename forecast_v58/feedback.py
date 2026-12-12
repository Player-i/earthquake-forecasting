"""Regional feedback from completed test days and frozen V5.4 predictions."""
import numpy as np


def _ratio(g, exposure):
    """Return (S + 20 D)/(E + 20 D) without squaring large reciprocals."""
    if not len(g):
        return 20. / (exposure + 20.)
    # Scale S, D and E by a common positive m. Now each m/g is at most
    # one and the scaled second moment equals m² Q. No weight is clipped.
    m = min(1., g.min())
    w = m / g
    s = w.sum()
    d = max(m, (w @ w) / s)
    return (s + 20. * d) / (m * exposure + 20. * d)


def adjust(frame, mult, days, expected, lag=0, raw=False):
    """Return a scale per query in original row order, held fixed within day.

    days[60] is the first test day. Use only observed test reports in
    [floor(t)-lag-30, floor(t)-lag), after 60 completed test days.
    expected is the daily regional ETAS exposure, never sampled controls.
    Set raw=True for unweighted counts with identical timing and clipping.
    """
    if (isinstance(lag, (bool, np.bool_)) or not isinstance(lag, (int, np.integer))
            or not 0 <= lag <= 30):
        raise ValueError("Expected an integer lag from 0 to 30 days")
    days = np.asarray(days, dtype=float)
    expected = np.asarray(expected, dtype=float)
    if (days.ndim != 1 or len(days) < 61 or not np.isfinite(days).all()
            or (days != np.floor(days)).any() or (np.diff(days) != 1).any()):
        raise ValueError("Expected consecutive integer days with 60 days of prehistory")
    if expected.shape != days.shape or not np.isfinite(expected).all() or (expected < 0).any():
        raise ValueError("Expected one finite nonnegative regional exposure per day")
    t = frame["t"].to_numpy(dtype=float)
    target = frame["is_target"].to_numpy()
    if target.dtype.kind != "b" or not np.isfinite(t).all():
        raise ValueError("Expected finite times and Boolean target flags")
    if (t < days[60]).any() or (t >= days[-1] + 1).any():
        raise ValueError("Query outside the test calendar")

    # The query list need not be chronological. Control multipliers and
    # control sampling weights are never inputs to the daily update.
    if raw:
        g = np.ones(target.sum())
    else:
        values = np.asarray(mult["v54"], dtype=float)
        if values.shape != t.shape:
            raise ValueError("Misaligned V5.4 multipliers")
        g = values[target]
        if not np.isfinite(g).all() or (g <= 0).any():
            raise ValueError("Expected positive finite multipliers at reports")
    order = np.argsort(t[target], kind="stable")
    events, g = t[target][order], g[order]
    day, inverse = np.unique(np.floor(t), return_inverse=True)
    scale = np.ones(len(day))
    for i in np.flatnonzero(day >= days[60] + 60):
        end = day[i] - int(lag)
        a, b = np.searchsorted(events, [end - 30, end], side="left")
        j = int(end - days[0])
        scale[i] = _ratio(g[a:b], expected[j-30:j].sum())
    return np.clip(scale, .8, 1.25)[inverse]
