"""Candidate causal contrasts. These exploratory features require empirical evaluation."""
import numpy as np
import pandas as pd
from forecast_v5.geometry import prior_neighbors, xyz


def clock(history, query):
    """Compare elapsed time with past interevent durations, in days."""
    times = np.unique(history)
    lag = np.diff(times)
    j = np.searchsorted(times, query, side="left") - 1
    valid = j >= 32
    out = np.full((len(query), 2), np.nan)
    if valid.any():
        # Previous arrival t_j completes the jth gap, current gap stays open.
        gap = pd.Series(lag)
        fast = gap.ewm(alpha=.5, adjust=False).mean().to_numpy()[j[valid] - 1]
        slow = gap.ewm(alpha=1/32, adjust=False).mean().to_numpy()[j[valid] - 1]
        floor = 1 / 86400.
        out[valid, 0] = np.log1p((query[valid] - times[j[valid]]) / (slow + floor))
        out[valid, 1] = np.log((fast + floor) / (slow + floor))
    return out


def local_variation(ages):
    """Prior nearest-neighbor ages, row per query, full k columns required."""
    d = np.diff(np.sort(np.where(np.isfinite(ages), ages, 0.), axis=1))
    u, v = d[:, :-1], d[:, 1:]
    valid = (u > 0) & (v > 0)
    z = np.divide(u - v, u + v, out=np.zeros_like(u, dtype=float), where=valid)
    score = 3 * (z**2).sum(1) / np.maximum(valid.sum(1), 1)
    ok = np.isfinite(ages).all(1) & (valid.sum(1) >= 3)
    return np.where(ok, score, np.nan)


def contrast(frame, inner=5, outer=25, days=1):
    """Compare the local share of recent activity to its prior-year share."""
    if not (0 < inner < outer and days in (1, 7)):
        raise ValueError("Unsupported neighborhood or window")
    def counts(r):
        recent = np.expm1(frame[f"log1p_n_r{r}_{days}d"].to_numpy()).round()
        year = (np.exp(frame[f"lrate_r{r}_365d"].to_numpy()) - .5).round()
        return recent, year - recent
    i, bi = counts(inner)
    n, bn = counts(outer)
    valid = frame.t.to_numpy() >= 365.
    p = (np.where(valid, bi, 0.) + .5) / (np.where(valid, bn, 0.) + 1.)
    score = (i - p*n) / np.sqrt(1 + n*p*(1-p))
    return np.where(valid, score, np.nan)


def persistence(distance, magnitude_above_cutoff):
    """Last 32 strictly earlier events, in chronological or reverse order. No missing slots."""
    weight = 10.**(.5 * np.minimum(magnitude_above_cutoff, 4.)) * np.exp(-distance**2/200.)
    return (weight[:, 1:] * weight[:, :-1]).sum(1) / (1e-9 + (weight**2).sum(1))


def augment(base, frame):
    """Return nine columns computed from completed intervals and prior epicenters."""
    t, la, lo = (frame[c].to_numpy() for c in ("t", "la", "lo"))
    out = pd.DataFrame(clock(base.t, t), columns=["duration_surprise", "duration_ratio"],
                       index=frame.index)
    for near, far in ((1, 5), (5, 25)):
        for days in (1, 7):
            out[f"contrast_{near}_{far}_{days}"] = contrast(frame, near, far, days)
    stop = np.searchsorted(base.t, t, side="left")
    points = xyz(base.la, base.lo)
    queries = xyz(la, lo)
    values = np.full((len(t), 3), np.nan)
    if len(points):
        neighbors = prior_neighbors(points, queries, stop)
        for start in range(0, len(t), 8192):
            s = slice(start, start + 8192)
            ids = neighbors[s]
            ages = np.where(ids >= 0, t[s, None] - base.t[ids], np.nan)
            for col, k in enumerate((8, 32)):
                values[s, col] = local_variation(ages[:, :k])
            recent = stop[s, None] - np.arange(1, 33)
            idx = np.maximum(recent, 0)
            dist = np.linalg.norm(points[idx] - queries[s, None], axis=2)
            val = persistence(dist, base.m[idx] - base.mc)
            values[s, 2] = np.where(stop[s] >= 32, val, np.nan)
    out[["variation_8", "variation_32", "persistence"]] = values
    return out
