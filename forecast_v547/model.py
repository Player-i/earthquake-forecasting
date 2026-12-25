"""Infer a recent background rate without counting any event twice."""
import math

import numpy as np

from forecast_v546.model import forecast as previous


def forecast(times, n4, d, s, mc, days):
    """Mix zero background with background present after age d-2L."""
    if not 0 < 2*days <= d:
        raise ValueError("Need two full windows of released history")
    old = previous(times, n4, d, s, mc, days)
    t = np.asarray(times, dtype=float)
    n = len(t)
    width = 2*days
    r = 2 + math.log1p(d/.05)
    h = 35 + width

    # Relative to the all-declining history, assigning event i to B
    # exchanges A for B*(t_i+.05). Sum over assignments in log space.
    logcoef = np.zeros(1)
    for age in t[t > d-width]:
        logcoef = np.logaddexp(np.append(logcoef, -np.inf),
                               np.r_[-np.inf, logcoef+math.log(age+.05)])
    # Exact ratios of successive integrated Gamma moments. The j=0
    # term pays for observing zero B reports across the recent window.
    k = np.arange(len(logcoef)-1, dtype=float)
    steps = np.log(r*(.1+k)/(h*(n-.75-k)))
    logmass = logcoef + np.r_[0., np.cumsum(steps)] - .1*math.log1p(width/35)
    logbf = np.logaddexp.reduce(logmass)
    weight = math.exp(-np.logaddexp(0., -logbf))

    share = (n4+.1+10.**(min(4., max(3., mc))-4))/(n+2)
    q = np.array([1., share])
    a = np.log1p(q*math.log1p(days/(s+.05))/r)
    b = np.log1p(q*days/h)
    j = np.arange(len(logmass))[:,None]
    base = -np.expm1(-(n+.25)*a)
    conditional = -np.expm1(-(n+.25-j)*a-(j+.1)*b)
    local = np.exp(logmass-logbf) @ conditional
    return dict(candidate=(1-weight)*base+weight*local, always_local=local,
                slope=old["slope"], split=old["candidate"])
