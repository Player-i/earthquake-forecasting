"""A fixed-order, budgeted walk on out-of-time development forecasts."""
import json,sys
import numpy as np
import pandas as pd
from scipy.special import expit,logit
from scipy.optimize import minimize
from .panel import DEV,HERE,ROOT,save,load,check,sha,PS,LEVELS,PIN
from .features import ARMS,eligibility,loss,valid
from .forward import ROUNDS,inputs
from .temporal import FOLDS
PLAN=DEV/'plan.json'
LOCK=DEV/'selection.json'
def hashes(paths):
    return {str(p.relative_to(ROOT)):sha(p) for p in sorted(paths)}
def verify(path):
    d=json.loads(path.read_text())
    for k,v in d['hashes'].items():
        check(sha(ROOT/k)==v,'Hash mismatch '+k)
    return d
def verify_lock():
    recipe=verify(LOCK)
    verify(PLAN)
    return recipe
def plan():
    check(not LOCK.exists(),'Already selected')
    usable=[]
    for name in ROUNDS:
        meta=json.loads((DEV/'forward'/(name+'.json')).read_text())
        check(meta['source']==sha(HERE/(name+'.py')),'Source changed')
        if meta['ok']:
            check(meta['predictions']==sha(DEV/'forward'/(name+'.csv')),'Predictions changed')
            usable.append(name)
    deps=[ROOT/p for p in ('globalbench/catalog.py','globalbench/etas.py','oaf/transfer.py','oaf/panel.py',
            'oaf/controls.py','stockman/panel.py','results/stockman/fits/30_2014.json')]
    deps+=[ROOT/'forecast_v4/npp/npp.py',ROOT/'forecast_v4/npp/npp.c',ROOT/'etasfast/build.sh']
    deps+=list((ROOT/'etasfast/csrc').glob('*.c'))+list((ROOT/'etasfast/etasfast').glob('*.py'))
    deps+=list((ROOT/'stockman').glob('*.py'))
    files=list(HERE.glob('*.py'))+[HERE/'AGENT.md',HERE/'PROTOCOL.md']+deps+list((DEV/'forward').glob('*'))
    files+=[DEV/(n+'.csv') for n in ['train','history','outcomes','after']+[f'temporal_{a}' for a,_ in FOLDS]]
    files.append(DEV/'etas.json')
    save(PLAN,dict(rounds=usable,catalog=PIN,hashes=hashes(files)))
def recalibration(y,raw):
    params=[]
    for k in range(3):
        design=np.column_stack([np.ones(len(y)),logit(np.clip(raw[:,k],1e-6,1-1e-6))])
        def objective(b):
            scores=design@b
            penalty=np.array([.05,.5])*(b-[0,1])
            return (np.logaddexp(0,scores)-y[:,k]*scores).sum()+penalty@(b-[0,1])/2,design.T@(expit(scores)-y[:,k])+penalty
        result=minimize(objective,[0.,1.],jac=True,method='L-BFGS-B',bounds=[(None,None),(0,5)])
        check(result.success,'Recalibration fit')
        params.append(result.x.tolist())
    return params
def calibrated(p,params):
    a,b=np.asarray(params).T
    return np.minimum.accumulate(expit(a+b*logit(np.clip(p,1e-6,1-1e-6))),axis=1)
def metrics(y,p,at):
    ll=loss(y,p)
    return (ll*(1+at.astype(float))/2).mean(axis=1), (ll*at).sum(axis=1),ll.mean(axis=0),np.mean((y-p)**2)
def climb(arm,base,y,at,years,pred):
    weights={'base':1.}
    logs=[]
    best=base
    for name,q in pred.items():
        old,cross,old_loss,brier=metrics(y,best,at)
        win=None
        for step in [.125,.25,.5]:
            z=(1-step)*best+step*q
            new,newcross,new_loss,bs=metrics(y,z,at)
            delta=old-new
            gains=[delta[(years>=a)&(years<b)].mean() for a,b in FOLDS]
            pooled=(cross-newcross).sum()/at.sum()
            trim=(delta.sum()-delta.max())/(len(delta)-1)
            ok=(delta.mean()>.00005 and trim>0 and (np.array(gains)>0).sum()>=3 and pooled>0
                and bs<=brier and (new_loss<=1.02*old_loss).all())
            row=dict(arm=arm,proposal=name,step=step,gain=delta.mean(),without_best=trim,cross_gain=pooled,
                     brier_gain=brier-bs,**{f'gain_{a}':v for (a,_),v in zip(FOLDS,gains)},
                     **{f'loss{k}':v for k,v in zip(LEVELS,new_loss)},eligible=ok,chosen=False)
            logs.append(row)
            if ok and (win is None or row['gain']>win[0]['gain']):
                win=row,z
        if win:
            row,best=win
            row['chosen']=True
            step=row['step']
            weights={k:v*(1-step) for k,v in weights.items()}
            weights[name]=step
    check(abs(sum(weights.values())-1)<1e-12,'Mixture sum')
    return weights,logs,best
def select():
    plan=verify(PLAN)
    check(not LOCK.exists(),'Already selected')
    f,_,counts,y=inputs()
    idx=f.year.ge(FOLDS[0][0]).values
    f,y=f[idx],y[idx]
    at=eligibility(f)
    t=pd.concat([load(DEV/f'temporal_{a}.csv') for a,_ in FOLDS],ignore_index=True)
    check(t.id.equals(f.id.reset_index(drop=True)),'ETAS order')
    tp=valid(t[['t4','t5','t6']].values,len(f),interior=False)
    rows=[]; weights={}; summary=[]
    out=f[['id']].copy()
    pred={name:load(DEV/'forward'/(name+'.csv')) for name in plan['rounds']}
    for arm,base in zip(ARMS,(tp,counts.loc[idx,PS].values)):
        q={}
        for name,p in pred.items():
            check(p.id.equals(t.id),'Sequence alignment')
            q[name]=valid(p[[arm+str(k) for k in LEVELS]].values,len(f))
        weights[arm],logs,best=climb(arm,base,y,at,f.year.values,q)
        rows+=logs
        for which,p in [('base',base),('chosen',best)]:
            out[[arm+'_'+which+str(k) for k in LEVELS]]=p
            for k,v in enumerate(LEVELS):
                for target,mask in [('cross',at[:,k]),('any',np.ones(len(f),bool))]:
                    summary.append(dict(arm=arm,model=which,threshold=v,target=target,n=mask.sum(),
                        hits=y[mask,k].sum(),mean_loss=loss(y[mask,k],p[mask,k]).mean()))
    save(DEV/'rounds.csv',pd.DataFrame(rows))
    save(DEV/'development_scores.csv',pd.DataFrame(summary))
    save(DEV/'path.csv',out)
    save(LOCK,dict(weights=weights,calibration=recalibration(y,tp),hashes=hashes([PLAN,DEV/'rounds.csv',
                      DEV/'development_scores.csv',DEV/'path.csv'])))
    print(weights)
if __name__=='__main__': {'plan':plan,'select':select}[sys.argv[1]]()
