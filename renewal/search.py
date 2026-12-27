"""One ordered selection pass over locked development forecasts."""
import json,sys
import numpy as np
import pandas as pd
from escalation.climb import hashes,verify,verify_lock as original,LOCK as PARENT
from .data import (DEV,HERE,ROOT,ARMS,LEVELS,FOLDS,check,load,save,sha,inputs,binary,loss,
                   eligibility,valid)
from .forward import ROUNDS,paths,forward,propose
PLAN=DEV/'plan.json'
LOCK=DEV/'selection.json'
def plan():
    original()
    check(not LOCK.exists(),'Already selected')
    good=[]
    for name in ('base',*ROUNDS):
        result=forward(name)
        if result[1] and name!='base': good.append(name)
        if name=='base': check(result[1],'Baseline missing')
    files=[HERE/'AGENT.md',HERE/'PROTOCOL.md',PARENT,DEV/'late.csv',ROOT/'m4/panels.py']
    files+=list((DEV/'forward').glob('*'))+list(HERE.glob('*.py'))
    save(PLAN,dict(rounds=good,hashes=hashes(files)))
def locked():
    original()
    verify(PLAN)
    return verify(LOCK)
def groups(f):
    key=f.event if 'event' in f else f.id
    return pd.factorize(key)[0]
def scale_weights(y,at,base):
    # Sum of row contributions = mean of component losses relative to their initial losses.
    h=loss(y,base)
    parts=[]
    for j in range(3):
        for use in [np.ones(len(y),bool),at[:,j]]:
            if y[use,j].sum()>=20:
                w=np.zeros_like(base)
                w[use,j]=1/h[use,j].sum()
                parts.append(w)
    return np.mean(parts,axis=0)
def climb(f,arm,at,y,base,candidates):
    yrs=f.year.values
    g=groups(f)
    weights={'base':1.}
    w=scale_weights(y,at,base)
    logs=[]
    current=base
    for name,p in candidates:
        old=loss(y,current)
        win=None
        for step in (.125,.25,.5):
            q=current+step*(p-current)
            new=loss(y,q)
            delta=((old-new)*w).sum(axis=1)
            byfold=[delta[(yrs>=a)&(yrs<b)].sum() for a,b in FOLDS]
            gain=delta.sum()
            trim=gain-np.bincount(g,weights=delta).max()
            cross=((old-new)*at).sum()/at.sum()
            brier=((y-current)**2-(y-q)**2).mean()
            ok=(gain>.0005 and trim>0 and cross>0 and brier>=0 and sum(i>0 for i in byfold)>=3
                and (new.mean(axis=0)<=1.02*old.mean(axis=0)).all())
            row=dict(arm=arm,proposal=name,step=step,gain=gain,without_seed=trim,cross_nats=cross,
                brier_gain=brier,**{f'fold{a}':v for (a,_),v in zip(FOLDS,byfold)},
                **{f'loss{k}':v for k,v in zip(LEVELS,new.mean(axis=0))},ok=ok,chosen=False)
            logs.append(row)
            if ok and (win is None or gain>win[0]['gain']): win=row,q
        if win:
            row,current=win
            row['chosen']=True
            step=row['step']
            weights={k:v*(1-step) for k,v in weights.items()}
            weights[name]=step
    check(abs(sum(weights.values())-1)<1e-12,'Mass')
    return weights,logs,current
def select():
    plan=verify(PLAN)
    check(not LOCK.exists(),'Already selected')
    logs=[]; weights={}; summary=[]
    for j,arm in enumerate(ARMS):
        f,x,m=inputs(arm)
        mask=f.year.ge(2007).values
        f=f[mask]; y=binary(m[mask]); at=eligibility(x[mask])
        def get(name):
            return valid(np.load(paths(name)[j+1]),len(y),interior=False)
        base=get('base')
        weights[arm],log,q=climb(f,arm,at,y,base,((name,get(name)) for name in plan['rounds']))
        logs+=log
        for name,z in [('base',base),('selected',q)]:
            for col,k in enumerate(LEVELS):
                for task,use in [('any',np.ones(len(f),bool)),('cross',at[:,col])]:
                    if not use.any(): continue
                    v=y[use,col]
                    summary.append(dict(arm=arm,model=name,task=task,k=k,n=len(v),hits=v.sum(),
                         loss=loss(v,z[use,col]).mean(),brier=np.mean((v-z[use,col])**2),optimized=v.sum()>=20))
    save(DEV/'rounds.csv',pd.DataFrame(logs))
    save(DEV/'metrics.csv',pd.DataFrame(summary))
    save(LOCK,dict(weights=weights,hashes=hashes([PLAN,DEV/'rounds.csv',DEV/'metrics.csv'])))
    print(weights)
def final(weights,x,m,z,base=None):
    if base is None: base=propose('base',x,m,z)
    p=weights['base']*base
    for key,v in weights.items():
        if key!='base': p+=v*propose(key,x,m,z)
    return valid(p,len(z),interior=False)
if __name__=='__main__': {'plan':plan,'select':select}[sys.argv[1]]()
