"""Frozen SCEDC M3 ETAS transfer to weekly M4+, M5+ and M6+ hits.

The same first-generation disk integral, centered future parents, clocks
and mark law as globalbench.spatial and oaf.transfer are used throughout.
The only fitted inputs are from the SCEDC fit ending 2014-01-01 exclusive.
"""
from hashlib import sha256

import numpy as np
import pandas as pd

from oaf import transfer

DAY = 86_400_000
NGAP = 6
WEEK = np.linspace(0., 7., 57)
HISTORIES = 64
SEED = 842
FIT_SHA = "32436b39f861922927c8a61802ea15f1f93fc837a47e27b4bbc64c6c5a27a94e"
if sha256((transfer.OUT / "fits/30_2014.json").read_bytes()).hexdigest() != FIT_SHA:
    raise ValueError("Unexpected SCEDC ETAS fit")

# The fitted M4+ share is empirical. Within each side of M4 use the
# transfer's discrete Gutenberg-Richter law, including its M9 truncation.
MARKS = np.arange(30, 91) / 10
PM = np.exp(-transfer.FIT["beta"] * (MARKS - 3))
for mask, total in [(MARKS < 4, 1 - transfer.Q), (MARKS >= 4, transfer.Q)]:
    PM[mask] *= total / PM[mask].sum()
BELOW = PM * (MARKS < np.array([4, 5, 6])[:, None])
TAIL = (PM - BELOW).sum(axis=1)


def _solve(kernel, amplitude, self_hit, other_marks, later=0.):
    """Hit via the root itself or, for all other marks, its descendants."""
    hit = np.zeros((len(kernel), 3))
    for _ in range(100):
        hazard = (kernel @ hit + later)[:, :, None] * amplitude
        new = self_hit + np.einsum("itm,tm->it", -np.expm1(-hazard), other_marks)
        if np.max(np.abs(new - hit)) < 1e-12:
            return new
        hit = new
    raise RuntimeError("Unconverged ETAS cascade")


def _branch(b, radius, edges, cache):
    """All 56 target bins depend only on radius. The gap varies by issue."""
    if radius not in cache:
        d = b.d * np.exp(b.gamma * (MARKS - b.m_ref))
        amp = b.k0 * np.exp(b.a * (MARKS - b.m_ref)) * np.pi / (b.rho * d**b.rho)
        amp *= 1 - (1 + radius**2 / d)**(-b.rho)
        mid = (WEEK[1:] + WEEK[:-1]) / 2
        kernel = np.diff(b.I(WEEK[None, :] - mid[:, None]), axis=1)
        cache[radius] = amp, _solve(kernel, amp, TAIL, BELOW)
    amp, week = cache[radius]
    # Gap roots cannot count directly. Include children in the week and
    # iterate over children in the remaining gap, including the same bin.
    mid = (edges[:NGAP] + edges[1:NGAP + 1]) / 2
    kernel = np.diff(b.I(edges[None, :] - mid[:, None]), axis=1)
    gap = _solve(kernel[:, :NGAP], amp, 0., np.broadcast_to(PM, BELOW.shape),
                 kernel[:, NGAP:] @ week)
    return np.vstack([gap, week])


def _probabilities(r, histories, cache):
    """Marginalize *probabilities* over possible histories, sharing the cascade."""
    if not (0 < r.age <= r.start and r.radius > 0):
        raise ValueError("Invalid forecast clock or radius")
    edges = np.r_[np.linspace(r.age, r.start, NGAP, endpoint=False), r.start + WEEK]
    # Each row of each source array is one history. Flatten only for the
    # disk and time quadratures. Chunk to bound memory on large sequences.
    t, x, y, m = histories
    t = t - t[:, :1]
    out = []
    step = max(1, 4096 // t.shape[1])
    for i in range(0, len(t), step):
        ti, xi, yi, mi = (v[i:i + step].ravel() for v in (t, x, y, m))
        b = transfer.base(r, ti, xi, yi, mi)
        if not i:
            hit = _branch(b, r.radius, edges, cache)
        direct = np.diff(b.I(edges[:, None] - ti), axis=0) * b.ASR
        mass = direct.reshape(len(hit), -1, t.shape[1]).sum(axis=2).T
        mass += np.diff(edges) * b.bg_day_R
        out.append(-np.expm1(-(mass @ hit)))
    return np.vstack(out).mean(axis=0)


def _frame(rows):
    out = pd.DataFrame(rows, columns=["id", "e4", "e5", "e6"])
    if not (out.id.is_unique and (out.e4 <= 1).all() and (out.e4 >= out.e5).all()
            and (out.e5 >= out.e6).all() and (out.e6 >= 0).all()):
        raise ValueError("Invalid issue IDs or non-nested probabilities")
    return out


def global_probs(frame, history):
    """Use the mainshock and exact M3+ event times and radii through 48 h."""
    h = history.loc[history.id.isin(frame.id), ["id", "ms", "mag", "r"]].astype(
        {"ms": float, "mag": float, "r": float})
    if not (frame.age.eq(2.).all() and h.ms.between(1, 2 * DAY).all()
            and h.r.between(0, 1).all() and np.isfinite(h.mag).all()):
        raise ValueError("History outside the 48-hour disk")
    h = h[h.mag >= 2.95]
    groups = h.groupby("id", sort=False).indices
    t, m, radial = h.ms.to_numpy() / DAY, h.mag.to_numpy(), h.r.to_numpy()
    rows, cache = [], {}
    for r in frame.assign(reg_lat=frame.lat, reg_lon=frame.lon).itertuples(index=False):
        idx = groups.get(r.id, [])
        if len(idx) != r.n3:
            raise ValueError("M3 count disagrees with event history")
        # All azimuths give the same integral about a disk's center.
        x = np.r_[0., radial[idx] * r.radius]
        sources = (np.r_[0., t[idx]], x, np.zeros_like(x), np.r_[r.mag, m[idx]])
        p = _probabilities(r, tuple(a[None, :] for a in sources), cache)
        rows.append((r.id, *p))
    return _frame(rows)


def issued_probs(issues):
    """Impute timed histories from nested OAF counts, using only issue inputs."""
    counts = issues[["n3", "n4", "n5", "n6", "n7"]].to_numpy(float)
    if not ((counts >= 0).all() and (counts % 1 == 0).all()
            and (np.diff(counts, axis=1) <= 0).all()
            and issues.min_depth.eq(-5).all() and issues.max_depth.eq(700).all()):
        raise ValueError("Invalid issued counts or depth limits")
    rows, cache = [], {}
    for r in issues.itertuples(index=False):
        seed = int(sha256(f"{SEED}/{r.id}".encode()).hexdigest()[:16], 16)
        rng = np.random.default_rng(seed)
        draws = [transfer.history(r, rng) for _ in range(HISTORIES if r.n3 else 1)]
        histories = tuple(np.stack(a) for a in zip(*draws, strict=True))
        rows.append((r.id, *_probabilities(r, histories, cache)))
    return _frame(rows)
