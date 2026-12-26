"""V5.60: exact Gamma mixture for Omori immigrants with Hawkes offspring.

Only released M3+ event times and M4 count enter. The offspring kernel is
unmarked; target M4 events are recovered by independent thinning of the
full branching process (including descendants of unmarked target events).
"""
import math
import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import gammaln, logsumexp

from forecast_v547.model import forecast as previous

ALPHA = .25
BETA = 2.
C = .05
TAU = 7.
BRANCH = np.array([0., .25, .5])
PRIOR = np.array([.5, .25, .25])


def _validate(times,n4,d,s,mc,days):
    t = np.sort(np.asarray(times,dtype=float))
    if (t.ndim != 1 or not np.isfinite([n4,d,s,mc,days]).all()
            or not 0 < 2*days <= d <= s or int(n4)!=n4
            or not 0 <= n4 <= len(t) or not ((0<t)&(t<=d)).all()):
        raise ValueError("Invalid released history or horizon")
    return t


def _released_excitation(t, d):
    """Strictly earlier reports, grouping identical clock ticks."""
    parents = np.zeros(len(t))
    state = 0.
    old = 0.
    i = 0
    while i < len(t):
        age = t[i]
        j = i+1
        while j < len(t) and t[j] == age:
            j += 1
        state *= math.exp(-(age-old)/TAU)
        parents[i:j] = state
        state += j-i
        old = age
        i = j
    at_cut = state * math.exp(-(d-old)/TAU)
    exposure = -np.expm1(-(d-t)/TAU).sum()
    return parents, at_cut, exposure


def _posterior(t, d, parents, exposure, kappa):
    """Gamma mixture and log evidence with common constants removed.

    Polynomial product_i[A + kappa S_i (t_i+C)/TAU] has nonnegative
    coefficients. A term A^k corresponds to k immigrant assignments.
    Conditional likelihood uses each released report exactly once.
    """
    n = len(t)
    rate = BETA + math.log1p(d/C)
    if kappa == 0:
        shapes = np.array([n+ALPHA])
        return shapes, np.array([0.]), float(gammaln(shapes[0])-shapes[0]*math.log(rate)), rate
    logs = np.zeros(1)
    for u in kappa * parents * (t+C) / TAU:
        # First report cannot be an offspring. Exact zeros stay -inf.
        lu = math.log(u) if u>0 else -np.inf
        logs = np.logaddexp(np.r_[logs+lu,-np.inf], np.r_[-np.inf,logs])
    shapes = ALPHA + np.arange(n+1)
    mass = logs+gammaln(shapes)-shapes*math.log(rate)
    evidence = float(logsumexp(mass))
    return shapes, mass-evidence, evidence-kappa*exposure, rate


def _risk(d,s,days,share):
    """Effective immigrant exposure J and residual-parent kernel H(d).

    Reverse-time ODE for root at t and offspring no-hit function g(t):
       g(t) = w(t) exp(-k H(t))
       H(t) = int_t^end exp(-(u-t)/TAU)/TAU * (1-g(u)) du
       J(t) = int_t^end (1-g(u))/(u+C) du.
    w=1-q during target, 1 in unobserved release-to-start gap.
    Solve independently on two continuous pieces, vectorized over marks
    and nonzero branch factors to integrate all future generations.
    """
    q = np.array([1.,share])
    k = BRANCH[1:,None]
    end = s+days
    zeros = np.zeros((2,2))
    y0 = np.r_[zeros.ravel(),zeros.ravel()]
    def integrate(l,r,y,w):
        if l==r:
            return y
        def rhs(t,z):
            H = z[:4].reshape(2,2)
            # 1-w*exp(-kH), accurate near zero.
            fail = (1-w)-w*np.expm1(-k*H)
            return np.r_[((H-fail)/TAU).ravel(), (-fail/(t+C)).ravel()]
        sol = solve_ivp(rhs,(r,l),y,method="DOP853",rtol=1e-9,atol=1e-11)
        if not sol.success or not np.isfinite(sol.y).all():
            raise ArithmeticError("No-hit ODE failed")
        return sol.y[:,-1]
    z=integrate(s,end,y0,1-q)
    z=integrate(d,s,z,np.ones(2))
    H=np.r_[zeros[:1],z[:4].reshape(2,2)]
    J=np.r_[q[None,:]*math.log1p(days/(s+C)),z[4:].reshape(2,2)]
    if (H < -1e-9).any() or (H > 1+1e-9).any() or (J < -1e-9).any():
        raise ArithmeticError("Invalid no-hit integration")
    return np.maximum(H,0.),np.maximum(J,0.)


def forecast(times,n4,d,s,mc,days):
    t=_validate(times,n4,d,s,mc,days)
    parents,at_cut,exposure=_released_excitation(t,d)
    share=(n4+.1+10.**(min(4.,max(3.,mc))-4))/(len(t)+2)
    H,J=_risk(d,s,days,share)
    # Gap omitted from *observation* likelihood but included in cluster risk.
    evidences=[]
    hits=[]
    for a,kappa in enumerate(BRANCH):
        shapes,logmass,loge,rate=_posterior(t,d,parents,exposure,kappa)
        lzero=logsumexp(logmass[:,None]-shapes[:,None]*np.log1p(J[a]/rate),axis=0)
        lzero-=kappa*at_cut*H[a]
        hits.append(-np.expm1(np.minimum(0.,lzero)))
        evidences.append(loge)
    hit=np.stack(hits)
    lw=np.log(PRIOR)+np.array(evidences)
    weighted=np.exp(lw-logsumexp(lw)) @ hit
    previous_result=previous(t,n4,d,s,mc,days)
    unchanged=previous_result["candidate"]
    return dict(candidate=.5*unchanged+.5*weighted,
                mixture=unchanged, branching=weighted, branch25=hit[1],
                branch50=hit[2], fixed_branch=PRIOR@hit, zero_branch=hit[0],
                always_local=previous_result["always_local"],
                slope=previous_result["slope"],split=previous_result["split"])
