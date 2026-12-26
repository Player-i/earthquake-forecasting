"""Exact V5.47 posterior with a fixed multi-decade productivity prior."""
import math
import numpy as np
from scipy.special import gammaln, logsumexp

from forecast_v547.model import forecast as reference
from forecast_v545.horizon import controls

ALPHA=.25
RATES=np.array([2.,.2,.02,.002])
PRIOR=np.array([.5,1/6,1/6,1/6])
B_ALPHA=.1
B_RATE=35.
C=.05


def _validate(times,n4,d,s,mc,days):
    t=np.sort(np.asarray(times,dtype=float))
    if (t.ndim!=1 or not np.isfinite([n4,d,s,mc,days]).all()
            or not 0<2*days<=d<=s or int(n4)!=n4
            or not 0<=n4<=len(t) or not ((0<t)&(t<=d)).all()):
        raise ValueError('Invalid released history or horizon')
    return t


def _assignments(t,d,width):
    """Log coefficients of product over recent reports (A + B*(t+c))."""
    logcoef=np.zeros(1)
    for age in t[t>d-width]:
        logcoef=np.logaddexp(np.r_[logcoef,-np.inf],np.r_[-np.inf,logcoef+math.log(age+C)])
    return logcoef


def _component(t,d,s,days,rate,q,logcoef):
    """Masses and conditional no-hit probabilities under one Gamma rate.

    Terms omit only a common product of Omori kernel factors. Each local
    assignment has shape n+alpha-j for A and beta+j for B. The nonlocal
    hypothesis carries no B exposure or count. Prior weights of each
    hypothesis are applied in the caller, not in these masses.
    """
    width=2*days
    n=len(t)
    r=rate+math.log1p(d/C)
    h=B_RATE+width
    j=np.arange(len(logcoef),dtype=float)
    a=n+ALPHA-j
    b=B_ALPHA+j
    lp=ALPHA*math.log(rate)-gammaln(ALPHA)+gammaln(a)-a*math.log(r)
    log_base=lp[0]
    log_local=logcoef+lp+B_ALPHA*math.log(B_RATE)-gammaln(B_ALPHA)+gammaln(b)-b*math.log(h)
    f=math.log1p(days/(s+C))
    u=np.log1p(q*f/r)
    v=np.log1p(q*days/h)
    no_hit_base=-(n+ALPHA)*u
    no_hit_local=-a[:,None]*u-b[:,None]*v
    return np.r_[log_base,log_local],np.vstack([no_hit_base,no_hit_local])


def _hit(logmass,logno):
    z=logsumexp(logmass)
    logzero=logsumexp(logmass[:,None]+logno,axis=0)-z
    # Roundoff can put a mathematically nonpositive log probability above zero.
    return -np.expm1(np.minimum(logzero,0.))


def _predict(t,n4,d,s,mc,days,rates=RATES,prior=PRIOR):
    q=np.array([1.,(n4+.1+10.**(min(4.,max(3.,mc))-4))/(len(t)+2)])
    coef=_assignments(t,d,2*days)
    components=[_component(t,d,s,days,rate,q,coef) for rate in rates]
    masses=np.stack([m for m,_ in components])+np.log(prior)[:,None]-math.log(2.)
    zeros=np.stack([z for _,z in components])
    candidate=_hit(masses.ravel(),zeros.reshape(-1,2))
    no_background=_hit(masses[:,0],zeros[:,0])
    posterior_rate=np.exp(logsumexp(masses,axis=1)-logsumexp(masses))
    fixed_weights=np.sum(np.array([_hit(m,z) for m,z in components])*prior[:,None],axis=0)
    original=_hit(components[0][0],components[0][1])
    return dict(candidate=candidate,no_background=no_background,fixed_weights=fixed_weights,
                posterior_rate=posterior_rate,original=original)


def forecast(times,n4,d,s,mc,days):
    t=_validate(times,n4,d,s,mc,days)
    x=_predict(t,n4,d,s,mc,days)
    original=reference(t,n4,d,s,mc,days)['candidate']
    nested=controls(t,n4,d,s,mc,days)['nested']
    # Equality enforced independently in unit tests, not post hoc tuning.
    return dict(candidate=x['candidate'],mixture=original,zero_branch=nested,
                no_background=x['no_background'],fixed_weights=x['fixed_weights'])
