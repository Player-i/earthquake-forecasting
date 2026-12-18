"""Continuous change in the Omori slope during the most recent month."""
import math
import numpy as np


def tail(a, b, knot):
    """Integrated kernels on [a,b] after the knot, in p=0,1,2 order."""
    z = knot + .05
    return np.array([(b-a)/z, math.log1p((b-a)/(a+.05)),
                     z*(b-a)/((a+.05)*(b+.05))])


def forecast(times,n4,d,s,mc,days):
    t = np.asarray(times, dtype=float)
    if (not np.isfinite([n4,d,s,mc,days]).all() or not 0<days<=d<=s
            or t.ndim!=1 or not ((t>0)&(t<=d)).all()
            or not 0<=n4<=len(t) or int(n4)!=n4):
        raise ValueError("Invalid issue history or horizon")
    knot = d-days
    shape = len(t)+.25
    rates = 2+math.log1p(knot/.05)+tail(knot,d,knot)
    # The prefix and kernel at the knot are common to every slope.
    log_age = np.log1p((t[t>knot]-knot)/(knot+.05)).sum()
    logw = np.log([.25,.5,.25])-np.arange(3)*log_age-shape*np.log(rates)
    q = np.array([1.,(n4+.1+10.**(min(4.,max(3.,mc))-4))/(len(t)+2)])
    exposure = tail(s,s+days,knot)
    p = -np.expm1(-shape*np.log1p(np.outer(exposure/rates,q)))

    def average(first):
        log_weights = logw[first:]
        w = np.exp(log_weights-log_weights.max())
        return (w/w.sum()) @ p[first:]

    return dict(candidate=average(0), no_flat=average(1))
