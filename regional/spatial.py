"""SCEDC spatial ETAS with a training-only magnitude law for each network.

The background, productivity, spatial and Omori kernels are fixed. As in
escalation.spatial, integrate the first generation over the disk and place
future parents at its centre. Only the probabilities of future marks change.
"""
import numpy as np
import pandas as pd
from scipy.optimize import brentq

from escalation import spatial as frozen
from escalation.spatial import DAY, MARKS, NGAP, WEEK
from oaf import transfer

PRIOR_COUNT = 100
LOW = MARKS < 4
OFFSET = MARKS - np.where(LOW, 3., 4.)
BELOW = MARKS < np.array([4, 5, 6])[:, None]


def _law(mags):
    """Fit the discrete two-band mark law, including the M9 truncation.

    Add fractional counts of the frozen SCEDC distribution. The M4+ share
    is then empirical. Fit one common Gutenberg–Richter slope within the
    two bands by matching the observed and expected within-band excess.
    """
    # Exact half-tenth boundaries (including 3.95, 4.95, 5.95) round up.
    bins = np.searchsorted(np.arange(305, 896, 10) / 100, mags, side="right")
    counts = np.bincount(bins, minlength=len(MARKS)) + PRIOR_COUNT * frozen.PM
    empirical = counts / counts.sum()
    q = empirical[~LOW].sum()

    def pm(b):
        p = 10 ** (-b * OFFSET)
        p[LOW] *= (1 - q) / p[LOW].sum()
        p[~LOW] *= q / p[~LOW].sum()
        return p

    def score(b):
        return (pm(b) - empirical) @ OFFSET

    # Use the same b-value bounds as the conditional temporal ETAS fit.
    lo, hi = .4, 2.
    if score(lo) <= 0:
        return pm(lo)
    if score(hi) >= 0:
        return pm(hi)
    return pm(brentq(score, lo, hi))


def _history(f, h):
    h = h.loc[h.id.isin(f.id), ["id", "ms", "mag", "r"]].astype(
        {"ms": float, "mag": float, "r": float})
    if not (f.id.is_unique and f.id.notna().all() and f.region.notna().all()
            and f.age.eq(2.).all() and f.start.ge(2.).all()
            and np.isfinite(f.start).all() and f.radius.gt(0).all()
            and h.ms.between(1, 2 * DAY).all() and h.r.between(0, 1).all()
            and np.isfinite(h.mag).all()):
        raise ValueError("Invalid issue, clock or history outside the 48-hour disk")
    h = h[h.mag >= 2.95]
    n = h.groupby("id", sort=False).size().reindex(f.id, fill_value=0)
    if not np.array_equal(n.to_numpy(), f.n3.to_numpy()):
        raise ValueError("M3 count disagrees with event history")
    return h


def mark_laws(train_f, train_h, after):
    """Pool non-seed M3+ events through the exclusive end of training weeks."""
    hist = _history(train_f, train_h)
    issues = train_f.set_index("id")
    a = after.loc[after.id.isin(issues.index), ["id", "ms", "mag"]].astype(
        {"ms": float, "mag": float})
    end = np.rint((a.id.map(issues.start) + 7) * DAY)
    if not ((a.ms > 2 * DAY).all() and (a.ms < end).all() and np.isfinite(a.mag).all()):
        raise ValueError("Training event outside the gap and week")
    marks = pd.concat([hist[["id", "mag"]], a[a.mag >= 2.95]], ignore_index=True)
    groups = marks.groupby(marks.id.map(issues.region), sort=False)
    return {region: _law(g.mag.to_numpy()) for region, g in groups}


def _branch(b, r, edges, pm, cache):
    """Use the frozen branching recursion with the local law in both periods."""
    key = (r.region, r.radius)
    if key not in cache:
        d = b.d * np.exp(b.gamma * (MARKS - b.m_ref))
        amp = b.k0 * np.exp(b.a * (MARKS - b.m_ref)) * np.pi / (b.rho * d**b.rho)
        amp *= 1 - (1 + r.radius**2 / d)**(-b.rho)
        mid = (WEEK[1:] + WEEK[:-1]) / 2
        kernel = np.diff(b.I(WEEK[None, :] - mid[:, None]), axis=1)
        below = pm * BELOW
        tail = (pm - below).sum(axis=1)
        cache[key] = amp, frozen._solve(kernel, amp, tail, below)
    amp, week = cache[key]
    # A root in the gap can trigger a hit but cannot be a hit itself.
    mid = (edges[:NGAP] + edges[1:NGAP + 1]) / 2
    kernel = np.diff(b.I(edges[None, :] - mid[:, None]), axis=1)
    gap = frozen._solve(kernel[:, :NGAP], amp, 0., np.broadcast_to(pm, BELOW.shape),
                        kernel[:, NGAP:] @ week)
    return np.vstack([gap, week])


def predict(f, h, train_f, train_h, after):
    """Return id,e4,e5,e6 in f order. Supply a completed, earlier training fold."""
    if f.id.isin(train_f.id).any():
        raise ValueError("Overlapping training and prediction IDs")
    if "t1" in train_f and "ms_time" in f:
        ends = train_f.groupby("region").t1.max()
        if (f.region.map(ends) > f.ms_time).any():
            raise ValueError("Training reaches a prediction sequence")
    laws = mark_laws(train_f, train_h, after)
    hist = _history(f, h)
    groups = hist.groupby("id", sort=False).indices
    t, m, radial = hist.ms.to_numpy() / DAY, hist.mag.to_numpy(), hist.r.to_numpy()
    rows, cache = [], {}
    for r in f.assign(reg_lat=f.lat, reg_lon=f.lon).itertuples(index=False):
        idx = groups.get(r.id, [])
        times = np.r_[0., t[idx]]
        x = np.r_[0., radial[idx] * r.radius]
        mags = np.r_[r.mag, m[idx]]
        edges = np.r_[np.linspace(r.age, r.start, NGAP, endpoint=False), r.start + WEEK]
        # Disk quadrature is isotropic. A common azimuth is sufficient.
        # Chunk the sources for unusually long sequences.
        for i in range(0, len(times), 4096):
            s = slice(i, i + 4096)
            b = transfer.base(r, times[s], x[s], np.zeros_like(x[s]), mags[s])
            if i == 0:
                hit = _branch(b, r, edges, laws.get(r.region, frozen.PM), cache)
                mass = np.diff(edges) * b.bg_day_R
            mass += (np.diff(b.I(edges[:, None] - times[s]), axis=0) * b.ASR).sum(axis=1)
        rows.append((r.id, *-np.expm1(-(mass @ hit))))
    return frozen._frame(rows)
