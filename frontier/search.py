"""Fit a second-stage correction on strictly earlier, cross-fitted probabilities."""
import sys,json,traceback
from concurrent.futures import ProcessPoolExecutor
from importlib import import_module
import numpy as np
import pandas as pd
from escalation.climb import hashes,verify
from regional.search import scale
from adaptive.search import LOCK as PARENT, verify_model as parent
from .blend import initial
from .data import (DEV,HERE,NEW,NETS,FOLDS,DAY,PS,LEVELS,epoch,binary,eligibility,
                   load,save,valid,check,sha,loss)
from .forward import Q,cases
ROUNDS=('anchor',)+tuple(f'b{i:02d}' for i in range(1,7))
PLAN=DEV/'plan.json'
LOCK=DEV/'selection.json'
def proposal(name,x,m,z,inspect=False):
    fun=initial if name=='anchor' else import_module('frontier.'+name).predict
    def run(test):
        return valid(fun(x.copy().reset_index(drop=True),m.copy(),test.copy().reset_index(drop=True)),len(test))
    out=run(z)
    if inspect:
        for ii in [np.linspace(len(z)-1,0,13,dtype=int),np.array([0])]:
            check(np.allclose(run(z.iloc[ii]),out[ii],rtol=1e-6,atol=1e-9),'Batch-dependent')
    return out
def fold(name):
    src=HERE/('blend.py' if name=='anchor' else name+'.py')
    dest=DEV/'proposals'/(name+'.csv')
    stamp=dest.with_suffix('.json')
    tag=sha(src)
    if stamp.exists():
        item=json.loads(stamp.read_text())
        check(tag==item['source'] and (not item['ok'] or item['forecast']==sha(dest)),'Proposal changed')
        return name,item['ok']
    f,x,m=cases()
    p=np.zeros((len(x),3))
    try:
        for lo,hi in FOLDS[1:]:
            tr=f.t1.le(epoch(lo)-28*DAY).values
            te=f.year.between(lo,hi-1).values
            check(f.t1[tr].max()+28*DAY<=f.ms_time[te].min(),'Temporal leak')
            p[te]=proposal(name,x[tr],m[tr],x[te],lo==2010)
        use=f.year.ge(2010)
        out=f.loc[use,['id']].copy()
        out[PS]=valid(p[use],len(out))
    except Exception:
        save(stamp,dict(source=tag,ok=False,why=traceback.format_exc()))
        return name,False
    check(tag==sha(src),'Changing code')
    save(dest,out)
    save(stamp,dict(source=tag,ok=True,forecast=sha(dest)))
    return name,True
def proposals():
    with ProcessPoolExecutor(3) as pool:
        for k in pool.map(fold,ROUNDS): print(k,flush=True)
def plan():
    parent()
    check(not LOCK.exists(),'Already selected')
    names=[n for n in ROUNDS if fold(n)[1]]
    check('anchor' in names,'Missing anchor')
    names.remove('anchor')
    files=[PARENT,HERE/'AGENT.md',HERE/'PROTOCOL.md']+list(HERE.glob('*.py'))
    files+=list((DEV/'proposals').glob('*'))+list(DEV.glob('*.csv'))
    files+=[DEV/(k+'.json') for k in ('sources',*NEW)]
    save(PLAN,dict(rounds=names,hashes=hashes(files)))
def verify_model():
    parent();verify(PLAN)
    return verify(LOCK)
def select():
    items=verify(PLAN)
    check(not LOCK.exists(),'Already selected')
    f,x,m=cases()
    keep=f.year.ge(2010)
    y=binary(m[keep.values])
    x=x[keep].reset_index(drop=True)
    f=f[keep].reset_index(drop=True)
    at=eligibility(f)
    start=load(DEV/'proposals/anchor.csv')
    check(start.id.equals(f.id),'Wrong anchor')
    base=valid(start[PS].values,len(x))
    factor=scale(y,base,at)
    q=base
    weights={'parent':1.}
    log=[]
    for name in items['rounds']:
        pred=load(DEV/'proposals'/(name+'.csv'))
        check(pred.id.equals(f.id),'Mismatch')
        p=valid(pred[PS].values,len(x))
        old=loss(y,q)
        best=None
        for step in [.125,.25,.5]:
            r=q+step*(p-q)
            new=loss(y,r)
            delta=((old-new)*factor).sum(1)
            gain=delta.sum()
            without=gain-delta.max()
            bynet={n:delta[f.region.eq(n).values].sum() for n in NETS}
            bytime={f'fold{a}':delta[f.year.between(a,b-1).values].sum() for a,b in FOLDS[1:]}
            brier=((y-q)**2-(y-r)**2).mean()
            cross=(old-new)[at].mean()
            ok=(gain>.0005 and without>0 and cross>0 and brier>=0 and
                sum(v>0 for v in bynet.values())>=6 and sum(v>0 for v in bytime.values())>=2 and
                sum(bynet[n] for n in NEW)>0 and (new.mean(0)<=1.02*old.mean(0)).all())
            row=dict(proposal=name,step=step,gain=gain,without_best=without,cross_gain=cross,
                     brier_gain=brier,**bynet,**bytime,ok=ok,chosen=False)
            log.append(row)
            if ok and (not best or gain>best[0]['gain']): best=row,r
        if best:
            item,q=best
            item['chosen']=True
            step=item['step']
            weights={k:v*(1-step) for k,v in weights.items()}
            weights[name]=step
    stats=[]
    for label,p in [('parent',base),('model',q)]:
        for j,k in enumerate(LEVELS):
            for task,take in [('cross',at[:,j]),('any',np.ones(len(f),dtype=bool))]:
                stats.append(dict(model=label,k=k,task=task,n=take.sum(),hits=y[take,j].sum(),
                    loss=loss(y[take,j],p[take,j]).mean(),brier=((y[take,j]-p[take,j])**2).mean()))
    save(DEV/'rounds.csv',pd.DataFrame(log))
    save(DEV/'metrics.csv',pd.DataFrame(stats))
    save(LOCK,dict(weights=weights,hashes=hashes([PLAN,DEV/'rounds.csv',DEV/'metrics.csv'])))
    print(weights)
def predict(z):
    weights=verify_model()['weights']
    f,x,y=cases()
    out=initial(x,y,z)*weights['parent']
    for name,w in weights.items():
        if name!='parent': out+=proposal(name,x,y,z)*w
    return valid(out,len(z))
if __name__=='__main__': {'proposals':proposals,'plan':plan,'select':select}[sys.argv[1]]()
