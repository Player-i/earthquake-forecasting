"""Catalog geometry at query time. No event at the query time enters a feature."""
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

RADIUS = 6378.1  # km, as in EarthquakeNPP
NEIGHBORS = 32
HISTORY_BLOCK = 256


def xyz(lat, lon):
    a, b = np.radians(lat), np.radians(lon)
    return RADIUS * np.column_stack((np.cos(a) * np.cos(b), np.cos(a) * np.sin(b), np.sin(a)))


def prior_neighbors(points, queries, stop, k=NEIGHBORS, block=HISTORY_BLOCK):
    """K nearest from points[:stop[i]] for each query i, padded with -1.

    Search a tree of completed history blocks and the short remainder separately.
    This avoids constructing a new tree for every timestamp. Never search a
    full-catalog tree and then drop the future from a fixed list of k neighbors.
    """
    if np.any((stop < 0) | (stop > len(points))):
        raise ValueError("Invalid history length")
    answer = np.full((len(queries), k), -1, dtype=np.int64)
    order = np.argsort(stop, kind="stable")
    starts = np.flatnonzero(np.diff(stop[order] // block, prepend=-1))
    for first, last in zip(starts, np.r_[starts[1:], len(order)]):
        start = int(stop[order[first]] // block) * block
        tree = cKDTree(points[:start])
        for off in range(first, last, 4096):
            rows = order[off:min(last, off + 4096)]
            q = queries[rows]
            dist, ids = tree.query(q, k=np.arange(1, k + 1))
            remainder = np.arange(start, stop[rows].max())
            partial = cdist(q, points[remainder])
            partial[remainder[None, :] >= stop[rows, None]] = np.inf
            dist = np.column_stack((dist, partial))
            ids = np.column_stack((ids, np.broadcast_to(remainder, partial.shape)))
            # Stable sorting resolves ties within the block deterministically.
            take = np.argsort(dist, axis=1, kind="stable")[:, :k]
            valid = np.isfinite(np.take_along_axis(dist, take, axis=1))
            answer[rows] = np.where(valid, np.take_along_axis(ids, take, axis=1), -1)
    return answer


def _batch(base, t, la, lo, stop, neighbors):
    def offsets(ids):
        # Index 0 is only a placeholder in padding slots, which are masked below.
        idx = np.maximum(ids, 0)
        x = (base.lo[idx] - lo[:, None]) * np.cos(np.radians(la[:, None]))
        y = base.la[idx] - la[:, None]
        x, y = np.radians(x) * RADIUS, np.radians(y) * RADIUS
        age = np.where(ids >= 0, t[:, None] - base.t[idx], np.inf)
        distance = np.where(ids >= 0, np.hypot(x, y), np.inf)
        return x, y, distance, age

    fields = {}
    x, y, r, age = offsets(neighbors)
    for k in (1, 3, 8, 16, 32):
        fields[f"distance_k{k}"] = r[:, k - 1]
    fields["age_nearest"] = age[:, 0]
    for k in (8, 32):
        # Shape, centroid and squared Mahalanobis distance relative to the query.
        # A 50 m floor regularizes duplicate and nearly collinear epicenters.
        u, v = x[:, :k], y[:, :k]
        cx, cy = u.mean(1), v.mean(1)
        xx, yy = u.var(1) + 0.05**2, v.var(1) + 0.05**2
        xy = (u * v).mean(1) - cx * cy
        det = xx * yy - xy**2
        metrics = {
            "offset": (yy * cx**2 - 2 * xy * cx * cy + xx * cy**2) / det,
            "area": np.sqrt(det),
            "anisotropy": np.hypot(xx - yy, 2 * xy) / (xx + yy),
            "recent_age": age[:, :k].min(1),
            "median_age": np.median(age[:, :k], axis=1),
            "local_activity": np.sum(1 / (age[:, :k] + 1 / 24), axis=1),
        }
        for label, value in metrics.items():
            fields[f"{label}_k{k}"] = np.where(stop >= k, value, np.nan)

    # Short-time context from at most the last 64 regional events.
    recent = stop[:, None] - np.arange(1, 65)
    _, _, d, lag = offsets(recent)
    fields["regional_age"] = lag[:, 0]
    fields["last_distance"] = d[:, 0]
    fields["last_magnitude"] = np.where(stop > 0, base.m[np.maximum(recent[:, 0], 0)] - base.mc, np.nan)
    for minutes in (1, 10, 60):
        inside = lag <= minutes / 1440
        fields[f"regional_count_{minutes}m"] = inside.sum(1)
        fields[f"near_{minutes}m"] = np.where(inside, d, np.inf).min(1)
    return pd.DataFrame(fields).replace(np.inf, np.nan)


def augment(base, frame):
    """Add 27 features to the existing catalog, ETAS and coordinate columns."""
    if not len(base.t) or np.any(np.diff(base.t) < 0):
        raise ValueError("Expected a nonempty, time-sorted catalog")
    t, la, lo = (frame[c].to_numpy() for c in ("t", "la", "lo"))
    stop = np.searchsorted(base.t, t, side="left")
    neighbors = prior_neighbors(xyz(base.la, base.lo), xyz(la, lo), stop)
    parts = []
    for start in range(0, len(frame), 8192):
        s = slice(start, start + 8192)
        parts.append(_batch(base, t[s], la[s], lo[s], stop[s], neighbors[s]))
    extra = pd.concat(parts, ignore_index=True)
    extra.index = frame.index
    return pd.concat([frame, extra], axis=1)
