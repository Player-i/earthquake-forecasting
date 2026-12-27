"""Past-only spatial and short-lag features adapted from V5.1 and V5.2."""
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist


K = 32
RADIUS = 6378.1
KM = np.pi / 180 * RADIUS


def _xyz(la, lo):
    a, b = np.radians(la), np.radians(lo)
    return RADIUS * np.column_stack((np.cos(a) * np.cos(b), np.cos(a) * np.sin(b), np.sin(a)))


def _prior(points, query, stop):
    """K nearest among points[:stop[i]], padded with -1 for short histories.

    Coarse and fine blocks allow tree reuse. Trees only include completed
    blocks. A short final block is masked BEFORE nearest-neighbor selection.
    Fixed block widths ensure tied distances are unaffected by suffix changes.
    """
    out = np.full((len(stop), K), -1, dtype=int)
    order = np.argsort(stop, kind="stable")
    coarse, fine = 4096, 128
    starts = np.flatnonzero(np.diff(stop[order] // fine, prepend=-1))
    cached = -1
    for left, right in zip(starts, np.r_[starts[1:], len(order)]):
        begin = stop[order[left]] // fine * fine
        prefix = begin // coarse * coarse
        if prefix != cached:
            old = cKDTree(points[:prefix])
            cached = prefix
        mid = cKDTree(points[prefix:begin])
        for first in range(left, right, 4096):
            rows = order[first:min(first + 4096, right)]
            q = query[rows]
            d1, i1 = old.query(q, k=K)
            d2, i2 = mid.query(q, k=K)
            tail = np.arange(begin, begin + fine)
            d3 = np.full((len(q), fine), np.inf)
            n = stop[rows].max() - begin
            if n:
                d3[:, :n] = cdist(q, points[begin:begin+n])
                d3[tail[None, :] >= stop[rows, None]] = np.inf
            dist = np.column_stack((d1, d2, d3))
            ids = np.column_stack((i1, i2 + prefix, np.broadcast_to(tail, d3.shape)))
            take = np.argsort(dist, kind="stable", axis=1)[:, :K]
            out[rows] = np.where(np.isfinite(np.take_along_axis(dist, take, axis=1)),
                                 np.take_along_axis(ids, take, axis=1), -1)
    return out


def _batch(history, cutoff, t, la, lo, stop, ids):
    ht, hla, hlo, hm = history

    def offsets(indices):
        dx = (hlo[indices] - lo[:, None]) * KM * np.cos(np.radians(la[:, None]))
        dy = (hla[indices] - la[:, None]) * KM
        return dx, dy, np.hypot(dx, dy), t[:, None] - ht[indices]

    x, y, dist, age = offsets(ids)
    f = {"geom_age_nearest": age[:, 0]}
    for k in (1, 8, 32):
        f[f"geom_distance_{k}"] = dist[:, k-1]
    for k in (8, 32):
        u, v = x[:, :k], y[:, :k]
        cx, cy = u.mean(1), v.mean(1)
        # Fifty-metre floor for repeated coordinates and collinear clusters.
        xx, yy = u.var(1) + .05**2, v.var(1) + .05**2
        xy = ((u-cx[:, None]) * (v-cy[:, None])).mean(1)
        det = xx * yy - xy**2
        f[f"geom_offset_{k}"] = (yy*cx**2 - 2*xy*cx*cy + xx*cy**2) / det
        f[f"geom_area_{k}"] = np.sqrt(det)
        f[f"geom_anisotropy_{k}"] = np.hypot(xx-yy, 2*xy) / (xx+yy)
    f["geom_activity_32"] = np.nansum(1 / (age + 1/24), axis=1)
    f["geom_recent_age_8"] = np.min(age[:, :8], axis=1)

    # Most recent 64 regional reports in descending time order.
    ix = np.maximum(stop[:, None] - np.arange(1, 65), -1)
    _, _, r, lag = offsets(ix)
    mag = hm[ix] - cutoff
    f["recent_age"] = lag[:, 0]
    f["recent_distance"] = r[:, 0]
    f["recent_magnitude"] = mag[:, 0]
    for minutes in (1, 10):
        f[f"recent_count_{minutes}m"] = (lag <= minutes/1440).sum(1)
    f["recent_near_10m"] = np.min(np.where(lag <= 10/1440, r, np.inf), axis=1)
    f["recent_max_m_1h_25km"] = np.max(np.where((lag <= 1/24) & (r <= 25), mag, -np.inf), axis=1)
    # V5.2 short-lag persistence among the 32 most recent reports.
    w = 10**(.5 * np.minimum(mag[:, :32], 4.)) * np.exp(-r[:, :32]**2/200)
    f["recent_persistence"] = (w[:, 1:] * w[:, :-1]).sum(1) / (1e-9 + (w**2).sum(1))
    return pd.DataFrame(f).replace([np.inf, -np.inf], np.nan)


def extra(B, qt, qla, qlo):
    """Return one feature row per query. Only reports with B.t < qt enter."""
    t, la, lo = (np.asarray(v, float) for v in (qt, qla, qlo))
    history = tuple(np.asarray(v, float) for v in (B.t, B.la, B.lo, B.m))
    ht, hla, hlo, hm = history
    if np.any(np.diff(ht) < 0):
        raise ValueError("Expected a time-sorted history")
    stop = np.searchsorted(ht, t, side="left")
    ids = _prior(_xyz(hla, hlo), _xyz(la, lo), stop)
    # All missing indices refer to this sentinel, never to a later report.
    padded = tuple(np.r_[v, np.nan] for v in history)
    frames = []
    for first in range(0, max(1, len(t)), 8192):
        s = slice(first, first+8192)
        frames.append(_batch(padded, B.mc, t[s], la[s], lo[s], stop[s], ids[s]))
    return pd.concat(frames, ignore_index=True)
