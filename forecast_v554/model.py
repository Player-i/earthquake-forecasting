"""Small-shock timing evidence for the released V5.47 two-rate model.

Only the conditional recent/older allocation of M2.45--2.95 reports
is used, never their absolute number. Freeze a reliability mixture:
with probability 1/2 the small-event timing is governed by the
same local/declining rate ratio, and with probability 1/2 it follows
an independent uniform Beta timing fraction. Incompleteness or
insufficient exposure disables all auxiliary evidence.
"""
import math

import numpy as np
from scipy.integrate import quad_vec
from scipy.special import betaln, betaincinv, roots_jacobi, xlogy, xlog1py

from forecast_v547.model import forecast as v547


def allocation(small_times, d, mc, days):
    """Count small reports in the last two and preceding two horizons."""
    t = np.asarray(small_times, dtype=float)
    if t.ndim != 1 or not np.isfinite(t).all() or not ((0 < t) & (t <= d)).all():
        raise ValueError("Invalid small-event released history")
    if d < 4*days or mc > 2.5:
        return 0, 0
    return int(np.sum(t > d-2*days)), int(np.sum(t > d-4*days))


def reliability(p, k, m, robust=True):
    """Conditional timing likelihood relative to common Beta(1,1) mass.

    The combinatorial term cancels in all comparisons. The stable ratio
    is nonnegative and at most m+1, including for m large.
    """
    p = np.clip(p, 0, 1)
    ratio = np.exp(xlogy(k,p)+xlog1py(m-k,-p)-betaln(k+1,m-k+1))
    return (1+ratio)*.5 if robust else ratio


def _expect(alpha, beta, fn, order):
    """Integrate against a normalized Beta distribution."""
    if alpha+beta < 256:
        x,w = roots_jacobi(order,beta-1,alpha-1)
        if np.isfinite(w).all() and w.sum() > 0:
            return (w/w.sum()) @ fn((x+1)/2)
    # Large-shape Jacobi weights can overflow; integrate on uniform
    # probability coordinates instead, eliminating endpoint singularities.
    val,error = quad_vec(lambda p:fn(np.atleast_1d(betaincinv(alpha,beta,p)))[0],
                         0.,1.,epsabs=1e-10,epsrel=1e-9)
    if not np.isfinite(val).all() or error>1e-7*max(1,np.linalg.norm(val)):
        raise ValueError("Auxiliary integral failed")
    return val


def _mix(times,n4,d,s,mc,days,k,m,robust):
    t = np.asarray(times,dtype=float)
    n=len(t)
    r=2+math.log1p(d/.05)
    h=35+2*days
    old_exposure=math.log((d-2*days+.05)/(d-4*days+.05))
    recent_exposure=math.log((d+.05)/(d-2*days+.05))
    past=old_exposure+recent_exposure
    # Relative to all-declining history, the original local hypothesis
    # assigns any subset of recent M3+ reports to a constant rate B.
    logcoef=np.zeros(1)
    for age in t[t>d-2*days]:
        logcoef=np.logaddexp(np.r_[logcoef,-np.inf],
                             np.r_[-np.inf,logcoef+math.log(age+.05)])
    j=np.arange(len(logcoef)-1,dtype=float)
    steps=np.log(r*(.1+j)/(h*(n-.75-j)))
    logmass=logcoef+np.r_[0.,np.cumsum(steps)]-.1*math.log1p(2*days/35)
    shift=max(0.,float(np.max(logmass)))
    w=np.exp(logmass-shift)
    q=np.array([1.,(n4+.1+10.**np.clip(mc-4,-1,0))/(n+2)])
    future=math.log1p(days/(s+.05))
    # Posterior X=r A and Y=h B are independent unit-rate Gamma
    # variables within each local assignment count j. U=Y/(X+Y)
    # is Beta(j+.1,n-j+.25), independent of V=X+Y~Gamma(n+.35,1).
    # The auxiliary timing likelihood depends only on U, so V can
    # still be integrated analytically for zero-event probability.
    base_weight=math.exp(-shift)*reliability(recent_exposure/past,k,m,robust)
    base_prob=-np.expm1(-(n+.25)*np.log1p(q*future/r))
    numerator=base_weight*base_prob
    denominator=base_weight

    def integrand(u):
        aa=(1-u)/r
        bb=u/h
        p=(recent_exposure*aa+2*days*bb)/(past*aa+2*days*bb)
        lik=reliability(p,k,m,robust)
        pred=-np.expm1(-(n+.35)*np.log1p(
            (future*aa+days*bb)[:,None]*q))
        return np.c_[lik,lik[:,None]*pred]

    order=max(64,math.ceil(8*math.sqrt(m+1)))
    for j,weight in enumerate(w):
        if weight==0:
            continue
        result=_expect(j+.1,n-j+.25,integrand,order)
        denominator+=weight*result[0]
        numerator+=weight*result[1:]
    if not 0<denominator<math.inf:
        raise ValueError("Zero auxiliary evidence")
    return numerator/denominator


def forecast(times,n4,d,s,mc,days,small_times=()):
    """Nested P(M3+), P(M4+); all ages originate in the attached catalog."""
    old=v547(times,n4,d,s,mc,days)
    k,m=allocation(small_times,d,mc,days)
    baseline=old["candidate"]
    if m==0:
        return dict(candidate=baseline.copy(),no_small=baseline.copy(),
                    full_signal=baseline.copy(),always_local=old["always_local"])
    candidate=_mix(times,n4,d,s,mc,days,k,m,True)
    signal=_mix(times,n4,d,s,mc,days,k,m,False)
    return dict(candidate=candidate,no_small=baseline.copy(),full_signal=signal,
                always_local=old["always_local"])
