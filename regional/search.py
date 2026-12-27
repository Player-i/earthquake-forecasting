"""One forward-only selection pass. A shared recipe across networks and magnitudes."""
import sys,json
import numpy as np
import pandas as pd
from scipy.special import expit,logit
from scipy.optimize import minimize
from escalation.climb import hashes,verify,verify_lock as previous,LOCK as PARENT
from .panel import (DEV,HERE,ROOT,FOLDS,REGIONS,PS,LEVELS,valid,binary,get,loss,
                    eligibility,save,sha,check,load)
from .forward import NAMES,rolling,parts,propose
from . import reference
PLAN=DEV/'plan.json'
LOCK=DEV/'selection.json'
def plan():
    previous()
    check(not LOCK.exists(),'Already selected')
    good=[]
    for name in ('base',*NAMES):
        ok=rolling(name)[1]
        if name=='base': check(ok,'Base failed')
        elif ok: good.append(name)
    files=[HERE/'AGENT.md',HERE/'PROTOCOL.md',PARENT,ROOT/'renewal/data.py']
    files+=list((DEV/'forward').glob('*'))+list(HERE.glob('*.py'))
    files+=[DEV/f'{n}.csv' for n in ('train','history','after','outcomes',*REGIONS)]
    files+=[DEV/f'{n}.json' for n in ('sources',*REGIONS)]
    save(PLAN,dict(rounds=good,hashes=hashes(files)))
def verify_model():
    previous()
    verify(PLAN)
    return verify(LOCK)
def design(p,x):
    net=np.eye(len(REGIONS))[x.net.to_numpy(int)]
    return np.column_stack([np.ones(len(p)),logit(np.clip(p,1e-6,1-1e-6)),net])
def calibration(x,y,p):
    # Fit only on out-of-time development ETAS forecasts. Region effects shrink to zero.
    params=[]
    for j in range(3):
        d=design(p[:,j],x)
        start=np.r_[0.,1.,np.zeros(len(REGIONS))]
        penalty=np.r_[.1,1.,np.full(len(REGIONS),6.)]
        def obj(w):
            s=d@w
            diff=w-start
            return (np.logaddexp(0,s)-s*y[:,j]).sum()+.5*(penalty*diff)@diff,d.T@(expit(s)-y[:,j])+penalty*diff
        res=minimize(obj,start,jac=True,method='L-BFGS-B',bounds=[(None,None),(0,5)]+[(None,None)]*len(REGIONS))
        check(res.success,'Calibration')
        params.append(res.x.tolist())
    return params
def calibrated(p,x,params):
    v=np.column_stack([expit(design(p[:,j],x)@np.array(b)) for j,b in enumerate(params)])
    return np.minimum.accumulate(v,axis=1)
def scale(y,p,at):
    tasks=[]
    for j in range(3):
        for use in (at[:,j],np.ones(len(y),bool)):
            if y[use,j].sum()>=20:
                w=np.zeros_like(p)
                w[use,j]=1/loss(y[use,j],p[use,j]).sum()
                tasks.append(w)
    return np.mean(tasks,axis=0)
def climb(f,y,at,base,proposals):
    q=base
    weights={'base':1.}
    logs=[]
    factor=scale(y,q,at)
    for name,p in proposals:
        best=None
        old=loss(y,q)
        for step in (.125,.25,.5):
            r=q+step*(p-q)
            new=loss(y,r)
            delta=((old-new)*factor).sum(axis=1)
            bynet={k:delta[f.region.eq(k).values].sum() for k in REGIONS}
            bytime={a:delta[f.year.between(a,b-1).values].sum() for a,b in FOLDS}
            gain=delta.sum()
            trim=gain-delta.max()
            brier=((y-q)**2-(y-r)**2).mean()
            cross=((old-new)*at).sum()/at.sum()
            ok=(gain>.0005 and trim>0 and brier>=0 and cross>0
                and sum(v>0 for v in bynet.values())>=3 and sum(v>0 for v in bytime.values())>=3
                and (new.mean(axis=0)<=1.02*old.mean(axis=0)).all())
            row=dict(proposal=name,step=step,gain=gain,without_best=trim,brier_gain=brier,cross_gain=cross,
                     **bynet,**{f'fold{a}':v for a,v in bytime.items()},ok=ok,chosen=False)
            logs.append(row)
            if ok and (not best or gain>best[0]['gain']): best=row,r
        if best:
            row,q=best
            row['chosen']=True
            weights={k:v*(1-row['step']) for k,v in weights.items()}
            weights[name]=row['step']
    check(abs(sum(weights.values())-1)<1e-12,'Mixture')
    return weights,logs,q
def select():
    info=verify(PLAN)
    check(not LOCK.exists(),'Already selected')
    f,h,a,x,m=get()
    use=f.year.ge(2007)
    y=binary(m[use.values])
    f=f[use].reset_index(drop=True)
    x=x[use].reset_index(drop=True)
    at=eligibility(x)
    def get_p(name):
        s=load(parts(name)[1])
        check(s.id.equals(f.id),'Order')
        return valid(s[PS].values,len(f),interior=False)
    base=get_p('base')
    weights,log,q=climb(f,y,at,base,((n,get_p(n)) for n in info['rounds']))
    tp=reference.forward(f)
    coef=calibration(x,y,tp)
    summary=[]
    for model,p in [('temporal',tp),('base',base),('selected',q)]:
        for j,k in enumerate(LEVELS):
            for task,keep in [('cross',at[:,j]),('any',np.ones(len(y),bool))]:
                v=y[keep,j]
                summary.append(dict(model=model,task=task,k=k,n=len(v),hits=v.sum(),
                      mean_loss=loss(v,p[keep,j]).mean(),brier=np.mean((v-p[keep,j])**2),optimized=v.sum()>=20))
    save(DEV/'rounds.csv',pd.DataFrame(log))
    save(DEV/'metrics.csv',pd.DataFrame(summary))
    save(LOCK,dict(weights=weights,calibration=coef,hashes=hashes([PLAN,DEV/'rounds.csv',DEV/'metrics.csv'])))
    print(weights)
def mix(base,x,y,z,weights):
    a=weights['base']*base
    for name,w in weights.items():
        if name!='base': a+=w*propose(name,x,y,z)
    return valid(a,len(z),interior=False)
if __name__=='__main__': {'plan':plan,'select':select}[sys.argv[1]]()
