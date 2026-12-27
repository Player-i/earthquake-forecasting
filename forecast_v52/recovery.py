"""Fixed short-history filters for the *recorded* earthquake process.

Inspired by post-spike history filters (Pillow et al., 2008,
doi:10.1038/nature07140) and catalog incompleteness (Hainzl, 2016,
doi:10.1002/2016JB013319). All scales below are experimental choices.
Only the tree fit assigns predictive effects to these features.
"""
import numpy as np
import pandas as pd

_COLUMNS = (
    "regional_trace_30s", "regional_trace_30m", "regional_contrast",
    "local_trace_30s", "local_trace_30m", "local_contrast",
    "local_mask_total", "local_mask_peak", "local_mark_balance", "local_large_age_s",
)
_KM_PER_DEGREE = 6378.1 * np.pi / 180.


def _traces(weight, fast, slow):
    f = (weight * fast).sum(axis=1)
    s = (weight * slow).sum(axis=1)
    # One pseudo-event in the slow trace. Equal expected rates would give s = 60f
    # in an untruncated stationary history. The 64-event limit can affect this ratio.
    return f, s, np.log1p(60 * f) - np.log1p(s)


def augment(base, frame):
    """Return only the ten extra columns. Times are days and angles are degrees.

    History uses recovered reports and queries use cell centers. Each query
    sees at most 64 strictly earlier regional reports. An empty history has
    zero traces and a censored large-event age of one day.
    """
    times = np.asarray(base.t, dtype=float)
    if not np.isfinite(times).all() or np.any(np.diff(times) < 0):
        raise ValueError("Expected a finite, time-sorted catalog")
    qt, qla, qlo = (frame[key].to_numpy(dtype=float) for key in ("t", "la", "lo"))
    if not (np.isfinite(qt).all() and np.isfinite(qla).all() and np.isfinite(qlo).all()):
        raise ValueError("Non-finite query")
    stops = np.searchsorted(times, qt, side="left")
    out = np.zeros((len(frame), len(_COLUMNS)))
    out[:, -1] = 86400.
    if times.size:
        lat, lon, marks = (np.asarray(x, dtype=float) for x in (base.la, base.lo, base.m))
        dm = marks - base.mc
        duration = 30 * 10**(.5 * np.clip(dm, 0, 4))
        for start in range(0, len(frame), 4096):
            rows = slice(start, start + 4096)
            ids = stops[rows, None] - np.arange(1, 65)
            missing = ids < 0
            ids[missing] = 0
            age = (qt[rows, None] - times[ids]) * 86400.
            age[missing] = np.inf
            y = lat[ids] - qla[rows, None]
            x = (lon[ids] - qlo[rows, None]) * np.cos(np.radians(qla[rows, None]))
            r2 = _KM_PER_DEGREE**2 * (x*x + y*y)
            weight = 1 / (1 + r2 / 20**2)
            weight[missing] = 0.
            fast = np.exp(-age / 30.)
            slow = np.exp(-age / 1800.)
            regional = _traces(1., fast, slow)
            local = _traces(weight, fast, slow)
            masking = weight * np.exp(-age / duration[ids])
            large = dm[ids] >= 1 - 1e-10
            # Regularized contrast of M >= Mc + 1 and smaller reports.
            balance = (weight * slow * np.where(large, 1., -1.)).sum(1) / (1 + local[1])
            large_age = np.minimum(86400., np.where(large & (r2 <= 50**2), age, np.inf).min(1))
            out[rows] = np.column_stack((*regional, *local, masking.sum(1), masking.max(1),
                                        balance, large_age))
    return pd.DataFrame(out, index=frame.index, columns=_COLUMNS)
