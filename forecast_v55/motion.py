"""Bounded local motion correction for a forecast at a reported cell.

Hypothesis: a displacement between two successive groups of nearby reports
continues beyond the newer group. An epoch swap must reverse the correction.
This is a forecast hypothesis, not an identification of fluid transport.
"""
import numpy as np


_LAGS = np.arange(1, 193)
_HOURS = (.5, 6.)
_BATCH = 2048
_KM = 6378.1 * np.pi / 180


def _epoch(mask, k, weight, x, y, r2):
    # Most recent first. Balance event counts so noisy centroids in the
    # smaller group do not systematically lie farther from the query.
    keep = mask & (mask.cumsum(axis=1, dtype=np.int16) <= k[:, None])
    w = weight * keep
    mass = w.sum(1)
    cx = (w * x).sum(1) / mass
    cy = (w * y).sum(1) / mass
    scatter = (w * r2).sum(1) / mass - cx*cx - cy*cy
    return cx, cy, mass, np.maximum(0., scatter)


def _clock(out, recent, older, x, y, r2):
    k = np.minimum(recent.sum(1), older.sum(1))
    rows = k >= 3
    if not rows.any():
        return
    k, x, y, r2 = k[rows], x[rows], y[rows], r2[rows]
    weight = np.exp(-r2 / 50.)
    nx, ny, nw, ns = _epoch(recent[rows], k, weight, x, y, r2)
    ox, oy, ow, os = _epoch(older[rows], k, weight, x, y, r2)

    # Coordinates are offsets from the query. Project from the midpoint,
    # leaving the strip between the two centroids unchanged. Switching old
    # and new negates v but leaves all attenuation factors unchanged.
    dx, dy = nx - ox, ny - oy
    d2 = dx*dx + dy*dy
    v = -.5 * (dx * (nx + ox) + dy * (ny + oy))
    excess = np.sign(v) * np.maximum(np.abs(v) - .5*d2, 0.)
    s2 = .5**2 + .5 * (ns + os)
    scale = np.sqrt(s2 * (d2 + 2*s2/k))
    support = np.minimum(nw, ow)
    out[rows] += .15 * support / (support + 4.) * np.tanh(excess / scale)


def _batch(catalog, query, stops):
    t, la, lo = catalog
    qt, qla, qlo = query
    ids = stops[:, None] - _LAGS
    seen = ids >= 0
    ids[~seen] = 0  # always masked, and these queries have at least six predecessors
    past = t[ids]
    x = _KM * (lo[ids] - qlo[:, None]) * np.cos(np.radians(qla[:, None]))
    y = _KM * (la[ids] - qla[:, None])
    r2 = x*x + y*y
    local = seen & (r2 <= 10.**2)
    out = np.zeros(len(qt))
    for hours in _HOURS:
        recent = past >= qt[:, None] - hours/24.
        window = past >= qt[:, None] - 2*hours/24.
        _clock(out, local & recent, local & window & ~recent, x, y, r2)
    return out


def log_tilt(base, frame):
    """Return one log multiplier in [-0.30, 0.30] per query in frame order.

    Only t (days), la and lo (degrees) are read. Take the last 192 strictly
    earlier regional reports, then restrict to 10 km. For h of 30 min and
    6 hours compare ages (0,h] with (h,2h]. Use exp(+tilt) for forward
    motion and exp(-tilt) for the matched reversal.
    """
    catalog = tuple(np.asarray(a, dtype=float) for a in (base.t, base.la, base.lo))
    query = tuple(frame[c].to_numpy(dtype=float) for c in ("t", "la", "lo"))
    t = catalog[0]
    if t.ndim != 1 or any(a.shape != t.shape for a in catalog) or (np.diff(t) < 0).any():
        raise ValueError("Expected a sorted catalog with matching one-dimensional arrays")
    if not all(np.isfinite(a).all() for a in catalog + query):
        raise ValueError("Non-finite times or coordinates")
    stops = np.searchsorted(t, query[0], side="left")
    out = np.zeros(len(frame))
    active = np.flatnonzero(stops >= 6)
    for start in range(0, len(active), _BATCH):
        rows = active[start:start + _BATCH]
        out[rows] = _batch(catalog, tuple(a[rows] for a in query), stops[rows])
    return out
