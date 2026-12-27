"""Frozen-parent development predictions and a restricted, outcome-free inference interface."""
from importlib import import_module
import numpy as np
import pandas as pd
from scipy.special import expit,logit
from globalbench.search import verify_weights
from .common import check,load,read,merge,weights
from .fields import INPUT

MODELS=[f'r{i:02}' for i in range(1,10)]

def development(arm):
    check(arm in ('A','K'),'Unknown arm')
    w=verify_weights()['weights'][arm]
    z=merge(load('train.csv'),read('development_fields.csv'))
    z=z[z.year>=2009].reset_index(drop=True)
    f=load('forward.csv')
    f=f[f.arm==arm].reset_index(drop=True)
    check(f.id.equals(z.id) and len(z)==2331 and ((z.year-f.fold).between(0,1)).all(),'Forward alignment')
    z['p']=sum(f[k]*a for k,a in w.items() if a)
    z['etas']=f.base
    return z

def matrix(x):
    z=x[INPUT].reset_index(drop=True).copy()
    check(np.isfinite(z.to_numpy()).all() and z.p.between(0,1).all(),'Invalid features')
    z.p=z.p.clip(1e-6,1-1e-6)
    return z

def proposals(t,y,v,keys):
    check(list(t)==list(v)==INPUT,'Unapproved columns')
    result=dict(parent=v.p.to_numpy())
    for name in keys:
        fn=import_module('mechanics.'+name).predict
        p=np.asarray(fn(t.copy(),y.copy(),v.copy()),float)
        check(p.shape==(len(v),) and np.isfinite(p).all() and ((0<=p)&(p<=1)).all(),name)
        result[name]=p
    return pd.DataFrame(result)

def ridge(t,y,v,group):
    """Fixed family diagnostics, penalized logit offset without free recalibration."""
    def design(x):
        block=dict(fault=[np.log1p(x.fm_dist),x.fm_ok,x.fm_thrust,x.fm_normal,x.fm_strike,x.fm_coherence],
             GPS=[np.log1p(x.gps_distance),x.gps_ok,np.log1p(x.gps_shear),np.arcsinh(x.gps_dilation),
                  np.log1p(x.gps_misfit),x.grid_ok,np.log1p(x.grid_shear),np.arcsinh(x.grid_dilation)],
             stress=[np.log1p(x.stress_count),np.arcsinh(x.stress_signed),np.log1p(x.stress_abs),x.stress_positive])
        return np.column_stack(sum(block.values(),[]) if group=='all' else block[group])
    a=design(t)
    mu,sd=a.mean(0),a.std(0)
    def scale(d):
        return np.clip((d-mu)/np.maximum(sd,1e-6),-3,3)*(sd>1e-6)
    x=scale(a)
    b=np.zeros(x.shape[1])
    for i in range(10):
        q=expit(logit(t.p.to_numpy())+x@b)
        H=x.T@((q*(1-q))[:,None]*x)+100*np.eye(len(b))
        b-=np.linalg.solve(H,x.T@(q-y)+100*b)
    return expit(logit(v.p.to_numpy())+np.clip(scale(design(v))@b,-.75,.75))

def forecast(arm,frame):
    """frame requires INPUT plus 'etas' on A only. Accept no outcomes."""
    check(list(frame)==INPUT+(['etas'] if arm=='A' else []),'Unexpected input')
    w=weights()[arm]
    z=development(arm)
    t,v=matrix(z),matrix(frame)
    y=z.y.to_numpy(float)
    parts=proposals(t,y,v,[k for k in MODELS if w.get(k,0)])
    out=pd.DataFrame(dict(parent=parts.parent,selected=sum(parts[k]*a for k,a in w.items())))
    for group in ['fault','GPS','stress','all']:
        out[group]=ridge(t,y,v,group)
    if arm=='A':
        out['enhanced_ETAS']=ridge(matrix(z.assign(p=z.etas)),y,matrix(frame.assign(p=frame.etas)),'all')
    return out
