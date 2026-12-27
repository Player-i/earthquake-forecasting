"""Causal first-stage forecasts for learning how to calibrate the existing model."""
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from .data import (NETS,NEW,DEV,DAY,epoch,get,FOLDS,load,save,valid,check,old,earlier)
from escalation import temporal
from regional.forward import refit
from regional.search import verify_model as previous
from . import parent01,parent02,parent03
Q=['q4','q5','q6']
T=['et4','et5','et6']
def baseline(x,y,z,tp):
    weights=previous()['weights']
    w=weights['base']*refit(x,y,z,tp)
    for key,mod in [('r01',parent01),('r02',parent02),('r03',parent03)]:
        w+=weights[key]*mod.predict(x,y,z)
    return valid(w,len(z))
def local(net):
    f,h,a,x,y=get()
    sub=f[f.region==net]
    check(sub.ms_time.is_monotonic_increasing,'Sort')
    rec=temporal.records(sub,h,a)
    params={}
    out=[]
    for lo,hi in FOLDS+((2017,None),):
        if net=="Indonesia" and lo<2013: continue
        count=int((sub.t1<=epoch(lo)-28*DAY).sum())
        info=temporal.fit(rec[:count])
        params[str(lo)]=info
        if hi:
            new=sub[sub.year.between(lo,hi-1)]
            p=new[['id']].copy()
            p[['t4','t5','t6']]=valid(temporal.predict(new,h,info),len(new),interior=False)
            out.append(p)
        print(net,lo,count,info['events'],flush=True)
    save(DEV/(net+'.json'),params)
    save(DEV/(net+'.csv'),pd.concat(out,ignore_index=True))
def base():
    f,h,a,x,y=get()
    idx=f.year.ge(2007) & (~f.region.eq("Indonesia")|f.year.ge(2013))
    t=pd.concat([load((DEV if n in NEW else earlier.DEV if n in earlier.NEW else old.DEV)/(n+'.csv')) for n in NETS],ignore_index=True)
    check(t.id.equals(f.id[idx].reset_index(drop=True)),'ETAS alignment')
    v=np.zeros((len(f),3)); v[idx]=t[['t4','t5','t6']].values
    prob=np.zeros_like(v)
    for lo,hi in FOLDS:
        train=f.t1.le(epoch(lo)-28*DAY).values
        test=f.year.between(lo,hi-1).values & idx.values
        check(f.t1[train].max()+28*DAY<=f.ms_time[test].min(),'Split')
        prob[test]=baseline(x[train],y[train],x[test],v[test])
        print('forward predictions',lo,test.sum(),flush=True)
    z=f.loc[idx,['id']].reset_index(drop=True)
    z[Q]=valid(prob[idx],len(z))
    z[T]=valid(v[idx],len(z),interior=False)
    save(DEV/'forward.csv',z)
def cases():
    f,h,a,x,y=get()
    use=(f.year.ge(2007)&(~f.region.eq('Indonesia')|f.year.ge(2013))).values
    z=load(DEV/'forward.csv')
    check(z.id.equals(f.id[use].reset_index(drop=True)),'Row order')
    return f[use].reset_index(drop=True),x[use].reset_index(drop=True).join(z[Q+T]),y[use]
def issue(f,h,z):
    tr,obs,after,x,y=get()
    check(f.id.is_unique and not f.id.isin(tr.id).any() and tr.t1.max()+28*DAY<=f.ms_time.min(),'Split')
    out=np.zeros((len(f),3))
    for net,ii in f.groupby('region').indices.items():
        check(net in NEW,'Region')
        info=json.loads((DEV/(net+'.json')).read_text())['2017']
        out[ii]=temporal.predict(f.iloc[ii],h,info)
    z=z.copy()
    z[T]=valid(out,len(f),interior=False)
    z[Q]=baseline(x,y,z,out)
    return z
if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool: list(pool.map(local,NEW))
    base()
