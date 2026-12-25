"""Integrate a local background with unknown rate trend using released reports.

The recent component has the same Gamma(.1,35) prior on its mean rate over
the last two forecast horizons for all three shape hypotheses.  Before
that interval its rate is zero.  The rising and falling hypotheses double
or halve respectively per horizon, saturating at the end of the first
horizon after cutoff.  The mainshock decay component is unchanged.
"""
import math

import numpy as np

HALF_LOG = math.log(2.0)


def _moment(lo, hi, k):
    """Integral of exp(k x) over a dimensionless interval."""
    if k == 0:
        return hi-lo
    return math.exp(k*lo)*math.expm1(k*(hi-lo))/k


def shape_exposure(k, d, s, days):
    """Integrated local component over the target, accounting for the gap."""
    lo = (s-d)/days
    hi = lo+1
    norm = _moment(-2, 0, k)/2
    # The local profile continues for one forecast horizon after cutoff,
    # then holds that rate. No unbounded growth extrapolation.
    return days*(_moment(min(lo,1), min(hi,1), k) +
                 (max(hi,1)-max(lo,1))*math.exp(k))/norm


def local(times, n, d, s, days, q, k):
    """Exact conditional predictive hit probabilities and log Bayes factor."""
    width = 2*days
    r = 2 + math.log1p(d/.05)
    h = 35 + width
    norm = _moment(-2,0,k)/2
    logcoef = np.zeros(1)
    for age in times[times > d-width]:
        logodds = math.log(age+.05)+k*(age-d)/days-math.log(norm)
        logcoef = np.logaddexp(np.append(logcoef, -np.inf),
                               np.r_[-np.inf, logcoef+logodds])
    j = np.arange(len(logcoef)-1, dtype=float)
    steps = np.log(r*(.1+j)/(h*(n-.75-j)))
    mass = logcoef + np.r_[0., np.cumsum(steps)] - .1*math.log1p(width/35)
    logbf = np.logaddexp.reduce(mass)
    a = np.log1p(q*math.log1p(days/(s+.05))/r)
    b = np.log1p(q*shape_exposure(k,d,s,days)/h)
    jj = np.arange(len(mass))[:,None]
    p = np.exp(mass-logbf) @ (-np.expm1(-(n+.25-jj)*a-(jj+.1)*b))
    return p, logbf


def forecast(times, n4, d, s, mc, days):
    """Score only the original issue's forecast horizon.

    Prior mass is 1/2 for no local component and 1/6 for each of three
    possible trends. Compare with flat-only V5.47 and forced inclusion.
    This is a conditional Poisson rate model with fixed M4 thinning.
    """
    t = np.asarray(times, dtype=float)
    n = len(t) if t.ndim else 0
    if (t.ndim != 1 or not np.isfinite([n4,d,s,mc,days]).all() or
            not 0<2*days<=d<=s or not ((t>0)&(t<=d)).all() or
            not 0<=n4<=n or int(n4)!=n4):
        raise ValueError("Invalid released history or horizon")
    share = (n4+.1+10.**(min(4.,max(3.,mc))-4))/(n+2)
    q = np.array([1.,share])
    r = 2+math.log1p(d/.05)
    base = -np.expm1(-(n+.25)*np.log1p(q*math.log1p(days/(s+.05))/r))
    conditionals,bfs = zip(*(local(t,n,d,s,days,q,k) for k in
                             (-HALF_LOG,0.,HALF_LOG)))
    bfs = np.array(bfs)
    c = np.asarray(conditionals)
    logweights = np.r_[math.log(.5), bfs-math.log(6)]
    weights = np.exp(logweights-np.logaddexp.reduce(logweights))
    candidate = weights @ np.vstack([base,c])
    trend = np.exp(bfs-np.logaddexp.reduce(bfs)) @ c
    # Single-shape alternatives keep equal prior odds for null vs local.
    w = np.exp(-np.logaddexp(0.,-bfs))
    arms = base[None,:]*(1-w[:,None])+c*w[:,None]
    return dict(candidate=candidate, v547=arms[1], always_trend=trend,
                falling=arms[0], rising=arms[2], always_local=c[1])
