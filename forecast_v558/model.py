"""Exact marked independent gamma-Poisson rates for two severity classes."""
import math
import numpy as np
from forecast_v547.model import forecast as prior


def marked_class(times, d, s, days, share):
    """Return log BF, no-event under zero-background and under local models.

    Gamma shape hyperparameters are thinned by a fixed Gutenberg-Richter
    share. The gamma rate hyperparameters are unaltered. Integrating all
    possible assignments of recent events to a background component is
    the same polynomial calculation as V5.47, but applied within each mark.
    """
    t = np.asarray(times, dtype=float)
    assert 0 < share < 1 and 0 < 2*days <= d <= s
    assert np.isfinite(t).all() and (t>=0).all() and (t<=d).all()
    n = len(t)
    alpha, beta = .25*share, .1*share
    width = 2*days
    r, h = 2+math.log1p(d/.05), 35+width
    logcoef = np.zeros(1)
    for age in t[t > d-width]:
        logcoef = np.logaddexp(np.append(logcoef, -np.inf),
                              np.r_[-np.inf, logcoef+math.log(age+.05)])
    k = np.arange(len(logcoef)-1, dtype=float)
    steps = np.log(r*(beta+k)/(h*(n+alpha-1-k)))
    logmass = logcoef+np.r_[0.,np.cumsum(steps)]-beta*math.log1p(width/35)
    bf = np.logaddexp.reduce(logmass)
    a = math.log1p(math.log1p(days/(s+.05))/r)
    b = math.log1p(days/h)
    j = np.arange(len(logmass))
    # Work with log Laplace transforms to avoid underflow on active sequences.
    base = -(n+alpha)*a
    local = np.logaddexp.reduce(logmass-bf-(n+alpha-j)*a-(j+beta)*b)
    return bf, base, local


def forecast(times,n4,d,s,mc,days,marked4):
    times=np.asarray(times,float)
    marks=np.asarray(marked4)
    if marks.shape != times.shape or marks.dtype != bool or marks.sum()!=n4:
        raise ValueError("Mark/time alignment")
    # Prior b=1 implies a fraction 0.1 above M4 among M3+ events.
    low=marked_class(times[~marks],d,s,days,.9)
    high=marked_class(times[marks],d,s,days,.1)
    log_bf=low[0]+high[0]
    logw=-np.logaddexp(0.,-log_bf)
    log1w=-np.logaddexp(0.,log_bf)
    base=np.array([low[1]+high[1],high[1]])
    local=np.array([low[2]+high[2],high[2]])
    split=-np.expm1(np.logaddexp(log1w+base,logw+local))
    old=prior(times,n4,d,s,mc,days)
    return dict(candidate=.5*old["candidate"]+.5*split, mixture=old["candidate"],
                split_marks=split, forced_mark_local=-np.expm1(local),
                forced_mark_decay=-np.expm1(base), always_local=old["always_local"],
                slope=old["slope"], split=old["split"])
