"""Issue-by-issue predictions in the fixed rolling-origin development folds."""
from concurrent.futures import ProcessPoolExecutor
from importlib import import_module
import json,sys,traceback
import numpy as np
import pandas as pd
from scipy.special import expit,logit
from scipy.optimize import minimize
from .data import (DEV,HERE,FOLDS,ARMS,old,valid,PS,epoch,DAY,binary,inputs,
                   check,load,save,sha)
ROUNDS=tuple(f'r{i:02d}' for i in range(1,13))
def baseline(x,maximum,z):
    """Fixed ridge calibration with Omori offsets. One fit per threshold."""
    def feat(f):
        return np.column_stack([np.ones(len(f)),f.mag-5,np.log(f.age/20),np.log1p(f.n3),
                np.log1p(f.n4),np.log1p(f.n5),(f.lag>0).astype(float),np.log1p(f.inc3),
                np.log1p(f.inc4),np.log1p(f.inc5),np.log1p(f.lag)])
    a,b=feat(x),feat(z)
    offset=logit(x[PS].values)
    post=logit(z[PS].values)
    penalty=np.r_[.5,np.full(a.shape[1]-1,16.)]
    for j,y in enumerate(binary(maximum).T):
        def obj(coef):
            s=offset[:,j]+a@coef
            return (np.logaddexp(0,s)-s*y).sum()+.5*(penalty*coef)@coef,a.T@(expit(s)-y)+coef*penalty
        fit=minimize(obj,np.zeros(a.shape[1]),jac=True,method='L-BFGS-B')
        check(fit.success,'Omori calibration')
        post[:,j]+=b@fit.x
    return np.minimum.accumulate(expit(post),axis=1)
def propose(name,x,y,z,verify=False):
    fn=baseline if name=='base' else import_module('renewal.'+name).predict
    def run(w):
        p=fn(x.copy().reset_index(drop=True),y.copy(),w.copy().reset_index(drop=True))
        return valid(p,len(w))
    p=run(z)
    if verify:
        idx=np.linspace(len(z)-1,0,min(len(z),11),dtype=int)
        check(np.allclose(run(z.iloc[idx]),p[idx],rtol=1e-6,atol=1e-8),'Batch-dependent proposal')
    return p
def masks(f,lo,hi):
    group=f.event if 'event' in f else f.id
    end=f.t1.groupby(group).transform('max')
    tr=end.le(epoch(lo)-28*DAY).values
    te=f.year.between(lo,hi-1).values
    check(f.t1[tr].max()+28*DAY<=f.ms_time[te].min() and not set(group[tr])&set(group[te]),'Group leak')
    return tr,te
def rolling(name,arm):
    f,x,m=inputs(arm)
    if name=='base' and arm=='early':
        a=load(old.DEV/'path.csv')
        check(a.id.equals(f.id[f.year>=2007].reset_index(drop=True)),'Early base')
        return a[['history_chosen4','history_chosen5','history_chosen6']].values
    parts=[]
    for lo,hi in FOLDS:
        tr,te=masks(f,lo,hi)
        parts.append(propose(name,x[tr],m[tr],x[te],lo==2007))
    return np.vstack(parts)
def paths(name):
    return [DEV/'forward'/(name+suffix) for suffix in ('.json','_early.npy','_late.npy')]
def forward(name):
    stamp,*dest=paths(name)
    source=HERE/('forward.py' if name=='base' else name+'.py')
    digest=sha(source)
    if stamp.exists():
        info=json.loads(stamp.read_text())
        check(info['source']==digest and (not info['ok'] or info['files']==[sha(f) for f in dest]),name)
        return name,info['ok']
    try:
        data=[rolling(name,arm) for arm in ARMS]
    except Exception:
        save(stamp,dict(source=digest,ok=False,trace=traceback.format_exc()))
        return name,False
    check(sha(source)==digest,'Proposal changed')
    stamp.parent.mkdir(parents=True,exist_ok=True)
    for f,p in zip(dest,data):
        if not f.exists():
            with f.open('xb') as d: np.save(d,p)
        check(np.array_equal(np.load(f),p),'Predictions changed')
    save(stamp,dict(source=digest,ok=True,files=[sha(f) for f in dest]))
    return name,True
if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:
        for info in pool.map(forward,sys.argv[1:] or ('base',*ROUNDS)): print(info,flush=True)
