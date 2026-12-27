"""Explicit allowlists. Issued agency probabilities and future marks never enter predictors."""
import numpy as np
import pandas as pd
from .panel import DAY,LEVELS,PS,check
BASIC='mag depth radius age start n3 n4 n5 n6 n7'.split()
ARMS=('history','counts')
def eligibility(f):
    return np.column_stack([(f.mag<k-.05)&f[f'n{k}'].eq(0) for k in LEVELS])
def prior(f):
    def exposure(lo,hi):
        return ((lo+.02)**(-.1)-(hi+.02)**(-.1))/.1
    mean=2*10**(.9*(f.mag.values-6))
    rate=.6/mean+exposure(0,f.age.values)/exposure(0,2.)
    horizon=exposure(f.start.values,f.start.values+7)/exposure(0,2.)
    ratios=(horizon/rate)[:,None]*np.array([1,.1,.01])
    return np.clip(-np.expm1(-(.6+f.n4.values[:,None])*np.log1p(ratios)),1e-8,1-1e-8)
def features(f,h=None):
    x=f[BASIC].copy().reset_index(drop=True)
    x[PS]=prior(x)
    if h is not None:
        check(h.ms.between(1,2*DAY).all() and h.mag.ge(2.95).all() and h.r.between(0,1).all(),
            'History outside cutoff')
        u=h.ms/DAY
        a=h.assign(recent=np.exp((u-2)/.25),last6=(u>1.75),last=u,d1=u<=1,
                   d1_4=(u<=1)&(h.mag>=3.95),energy=10**np.minimum(.7*(h.mag-4),3.),outer=h.r>.5)
        z=a.groupby('id',sort=False).agg(n=('mag','size'),recent=('recent','sum'),last6=('last6','sum'),
            last=('last','max'),d1=('d1','sum'),d1_4=('d1_4','sum'),maxmag=('mag','max'),
            avgmag=('mag','mean'),energy=('energy','sum'),radial=('r','mean'),outer=('outer','mean'))
        z=z.loc[f.id].reset_index(drop=True)
        check(np.array_equal(z.pop('n'),x.n3),'History count')
        x=x.join(z)
    check(np.isfinite(x.to_numpy()).all() and x.n3.ge(1).all(),'Feature validity')
    return x
def valid(p,n,*,interior=True):
    p=np.asarray(p,dtype=float)
    check(p.shape==(n,3) and np.isfinite(p).all() and (p>=0).all() and (p<=1).all()
          and (not interior or ((p>0).all() and (p<1).all()))
          and (np.diff(p,axis=1)<=0).all(),'Invalid forecast')
    return p
def loss(y,p):
    p=np.clip(p,1e-6,1-1e-6)
    return np.where(y,-np.log(p),-np.log1p(-p))
