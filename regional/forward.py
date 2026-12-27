"""Chronological candidate forecasts using regional training rows only."""
from concurrent.futures import ProcessPoolExecutor
from importlib import import_module
import json,sys,traceback
import numpy as np
import pandas as pd
from escalation.forward import mixture
from escalation.climb import verify_lock as previous
from .panel import DEV,HERE,get,check,sha,save,load,DAY,epoch,LEVELS,FOLDS,valid,binary
from .reference import forward as temporal
NAMES=tuple('r%02d'%i for i in range(1,10))
def refit(x,y,z,tp):
    # Preserve the prior feature set and weights. Only refit on regional catalog rows.
    weights=previous()['weights']['history']
    return mixture(weights,tp,x.loc[:,:'outer'],binary(y),z.loc[:,:'outer'])
def propose(name,x,y,z,verify=False):
    fn=import_module('regional.'+name).predict
    def run(a):
        return valid(fn(x.copy().reset_index(drop=True),y.copy(),a.copy().reset_index(drop=True)),len(a))
    p=run(z)
    if verify:
        ii=np.linspace(len(z)-1,0,13,dtype=int)
        check(np.allclose(run(z.iloc[ii]),p[ii],rtol=1e-6,atol=1e-9),'Batch-dependent forecast')
    return p
def parts(name):
    return [DEV/'forward'/(name+s) for s in ('.json','.csv')]
def rolling(name):
    stamp,dest=parts(name)
    src=HERE/('forward.py' if name=='base' else name+'.py')
    pin=sha(src)
    if stamp.exists():
        item=json.loads(stamp.read_text())
        check(item['source']==pin and (not item['ok'] or sha(dest)==item['forecast']),name+' changed')
        return name,item['ok']
    f,h,a,x,y=get()
    idx=f.year.ge(2007)
    out=f.loc[idx,['id']].copy()
    if name=='base':
        t=temporal(f[idx].reset_index(drop=True))
        raw=np.full((len(f),3),np.nan)
        raw[idx]=t
    p=np.full((len(f),3),np.nan)
    try:
        for lo,hi in FOLDS:
            tr=f.t1.le(epoch(lo)-28*DAY).values
            te=f.year.between(lo,hi-1).values
            check(f.t1[tr].max()+28*DAY<=f.ms_time[te].min(),'Chronology')
            if name=='base':
                p[te]=refit(x[tr],y[tr],x[te],raw[te])
            else:
                p[te]=propose(name,x[tr],y[tr],x[te],lo==2007)
        out[['p4','p5','p6']]=valid(p[idx],len(out),interior=False)
    except Exception:
        save(stamp,dict(source=pin,ok=False,error=traceback.format_exc()))
        return name,False
    check(pin==sha(src),'Proposal changed')
    save(dest,out)
    save(stamp,dict(source=pin,ok=True,forecast=sha(dest)))
    return name,True
if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:
        for result in pool.map(rolling,sys.argv[1:] or ('base',*NAMES)): print(result,flush=True)
