"""Per-sequence prequential averaging of three frozen occurrence experts.

Historical pseudoissues are reconstructed from the attached catalog available
at the real issue. They are not claims about earlier public catalog vintages.
Use disjoint completed cells only; the actual forecast never sees its target.
"""
import math
from collections import Counter

import numpy as np

from forecast_v545.horizon import controls
from forecast_v547.model import forecast as reference
from forecast_v530.joint import categories

PRIOR = np.array([.25, .25, .50])
MAX_WINDOWS = 8
MIN_WINDOWS = 2
HALF_LIFE = 4.
TEMPERATURE = .5
SHRINK = .5


def _inputs(times, n4, d, s, mc, days, times4):
    t = np.asarray(times, dtype=float)
    m = np.asarray(times4, dtype=float)
    if (t.ndim != 1 or m.ndim != 1 or
        not np.isfinite([n4,d,s,mc,days]).all() or
        not 0 < 2*days <= d <= s or int(n4) != n4 or n4 != len(m) or
        not ((t > 0) & (t <= d)).all() or not ((m > 0) & (m <= d)).all()):
        raise ValueError("Invalid released history or horizon")
    if Counter(m) - Counter(t):
        raise ValueError("M4 history must be a multiset subset of M3")
    return np.sort(t), np.sort(m)


def experts(t, n4, d, s, mc, days):
    """Stack V5.29, V5.38 and V5.47 nested event probabilities."""
    c = controls(t, n4, d, s, mc, days)
    r = reference(t, n4, d, s, mc, days)
    return np.stack((c["nested"], c["persistent"], r["candidate"]))


def past_cells(d, days):
    """Last up to eight complete [start,end) cells, earliest first."""
    cells = []
    for j in range(1, MAX_WINDOWS+1):
        start = d-j*days
        if start < 2*days:
            break
        cells.append((start, d-(j-1)*days))
    return list(reversed(cells))


def past_scores(t, m, d, mc, days):
    """Score each expert once per past cell, excluding its events from history."""
    out = []
    for start, end in past_cells(d, days):
        before = t[t < start]
        before4 = int(np.sum(m < start))
        # Strictly exclude the start boundary from history; the cell itself
        # owns it. The end boundary belongs to the following cell.
        hit3 = np.any((t >= start) & (t < end))
        hit4 = np.any((m >= start) & (m < end))
        y = int(hit3)+int(hit4)
        arms = experts(before,before4,start,start,mc,days)
        p = categories(arms[:,0], arms[:,1])
        out.append(np.log(p[:,y]))
    return np.asarray(out,dtype=float).reshape(-1,3)


def weights(logscores, discount=True, shrink=True):
    """Posterior tempered and shrunk toward the fixed prior."""
    l = np.asarray(logscores,dtype=float)
    if l.ndim != 2 or l.shape[1] != 3 or not np.isfinite(l).all():
        raise ValueError("Invalid prequential scores")
    if len(l) < MIN_WINDOWS:
        return PRIOR.copy()
    age = np.arange(len(l)-1,-1,-1,dtype=float)
    rho = np.exp2(-age/HALF_LIFE) if discount else np.ones(len(l))
    z = np.log(PRIOR)+TEMPERATURE*(rho@l)
    posterior = np.exp(z-np.logaddexp.reduce(z))
    return SHRINK*PRIOR+(1-SHRINK)*posterior if shrink else posterior


def forecast(times,n4,d,s,mc,days,times4):
    """Use only M3+ and M4+ report ages attached to actual issue, not targets."""
    t,m = _inputs(times,n4,d,s,mc,days,times4)
    l = past_scores(t,m,d,mc,days)
    p = experts(t,n4,d,s,mc,days)
    return dict(candidate=weights(l)@p, fixed_mix=PRIOR@p,
                unshrunk=weights(l,shrink=False)@p,
                no_discount=weights(l,discount=False)@p)
