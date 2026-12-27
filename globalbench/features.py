"""Define every allowed input. No outcomes, event IDs, absolute dates or locations enter a candidate."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit,logit
from .catalog import HERE,OUT,DAY,load,save,sha,check
from . import physics,plate
from training_week.r01 import forecast as omori

COMMON='mag depth radius age start n3 n4 n5 n6 n7'.split()
SPATIAL='border subduction transform spreading'.split()
MOTION='speed convergence shear'.split()
ARMS={'A':'A','B':'B','C':'C','D':'A','E':'A','F':'C','K':None}

def geodata(mode,folder):
    p=folder/'geophysics/PB2002_steps.dat.txt'
    check(sha(p)==(HERE/'sources.sha256').read_text().splitlines()[-1].split()[0],'Wrong map')
    x=load(mode+'.csv')
    z=plate.enrich(x[['lat','lon']],p)
    save(mode+'_plate.csv',pd.concat([x[['id']],z[SPATIAL+MOTION]],axis=1))

def counts(f):
    x=f[COMMON].reset_index(drop=True).copy()
    x['omori']=omori(x)
    return x

def build(mode):
    x=load(mode+'.csv')
    geo=load(mode+'_plate.csv')
    check(x.id.equals(geo.id),'Plate rows misaligned')
    h=load(mode+'_history.csv')
    check(set(h.id)==set(x.id) and h.ms.between(1,2*DAY).all() and h.r.between(0,1).all(),'History outside cutoff')
    frames={}
    base=counts(x)
    for key,cut in physics.CUTS.items():
        a=h[h.mag>=cut].copy()
        a['day']=a.ms/DAY
        a['d1']=a.day.le(1)
        a['d1_3']=a.d1&a.mag.ge(2.95)
        a['d1_4']=a.d1&a.mag.ge(3.95)
        a['last6']=a.day.gt(1.75)
        a['outer']=a.r.gt(.5)
        a['recent']=np.exp((a.day-2)/.25)
        a['energy']=10.**np.minimum(.7*(a.mag-4),3.)
        z=a.groupby('id').agg(n=('mag','size'),d1=('d1','sum'),d1_3=('d1_3','sum'),d1_4=('d1_4','sum'),
              last6=('last6','sum'),last=('day','max'),first=('day','min'),maxmag=('mag','max'),
              avgmag=('mag','mean'),radial=('r','mean'),outer=('outer','mean'),recent=('recent','sum'),
              energy=('energy','sum')).loc[x.id].reset_index(drop=True)
        check((z.n>=x.n3).all() and (z.d1_4<=x.n4).all(),'Non-nested history')
        frames[key]=pd.concat([base,z.assign(cut=cut)],axis=1)
    check((frames['A'].n==x.n3).all() and (frames['C'].n>=frames['B'].n).all(),'Bad counts')
    for key in 'DEF':
        cols={'D':SPATIAL,'E':MOTION,'F':SPATIAL+MOTION}[key]
        frames[key]=pd.concat([frames[ARMS[key]],geo[cols]],axis=1)
    frames['K']=base
    for key,z in frames.items():
        check(len(z)==len(x) and np.isfinite(z.values).all(),'Bad inputs '+key)
    return frames

def adjusted(fit,y,test):
    """Ridge calibration of reference log odds and any available static covariates."""
    def parts(x):
        offset=logit(np.clip(x.base.to_numpy(float),1e-6,1-1e-6))
        cols=[offset]+[np.log1p(x[k]) if k=='border' else x[k] for k in SPATIAL+MOTION if k in x]
        return offset,np.column_stack(cols)
    off,x=parts(fit)
    pred,z=parts(test)
    scale=x.std(axis=0).clip(1e-5)
    means=x.mean(axis=0)
    x=np.column_stack([np.ones(len(x)),(x-means)/scale])
    z=np.column_stack([np.ones(len(z)),(z-means)/scale])
    def loss(b):
        logodds=off+x@b
        reg=16*b
        return (np.logaddexp(0.,logodds)-y*logodds).sum()+.5*b@reg,x.T@(expit(logodds)-y)+reg
    fit=minimize(loss,np.zeros(x.shape[1]),method='L-BFGS-B',jac=True)
    check(fit.success,'Failed reference adjustment')
    return expit(pred+z@fit.x)
