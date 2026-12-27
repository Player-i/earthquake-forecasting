"""Blind forward calibration with a second region-exclusion check and rank guards."""
import json,sys,traceback
from concurrent.futures import ProcessPoolExecutor
from importlib import import_module
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from escalation.climb import hashes,verify
from regional.search import scale
from frontier.search import LOCK as PARENT
from .data import (DEV,HERE,NETS,NEW,RS,PS,DAY,LEVELS,cases,epoch,binary,eligibility,prev,
                   load,save,valid,check,sha,loss,verify_prior)
PERIODS=((2013,2015),(2015,2016),(2016,2017))
NAMES=tuple(f's{i:02d}' for i in range(1,9))
PLAN=DEV/'plan.json'
LOCK=DEV/'selection.json'
def proposal(name,x,y,z,inspect=False):
    fn=import_module('switch.'+name).predict
    def run(v): return valid(fn(x.copy().reset_index(drop=True),y.copy(),v.copy().reset_index(drop=True)),len(v))
    out=run(z)
    if inspect:
        for ii in [np.linspace(len(z)-1,0,11,dtype=int),np.array([0])]:
            check(np.allclose(run(z.iloc[ii]),out[ii],rtol=1e-6,atol=1e-9),'Forecast depends on other rows')
    return out
def fold(name):
    src=HERE/(name+'.py')
    dest=DEV/'proposals'/(name+'.csv')
    stamp=dest.with_suffix('.json')
    tag=sha(src)
    if stamp.exists():
        item=json.loads(stamp.read_text())
        check(tag==item['source'] and (not item['ok'] or item['forecast']==sha(dest)),'Modified proposal')
        return name,item['ok']
    f,x,m=cases()
    p=np.zeros((len(x),3)); alt=p.copy()
    try:
        for lo,hi in PERIODS:
            tr=f.t1.le(epoch(lo)-28*DAY).values
            te=f.year.between(lo,hi-1).values
            check(f.t1[tr].max()+28*DAY<=f.ms_time[te].min(),'Chronology')
            p[te]=proposal(name,x[tr],m[tr],x[te],lo==2013)
            # Alternating network codes split the two largest and the two latest sources.
            for part in [0,1]:
                a=tr&((x.net.values%2)!=part)
                b=te&((x.net.values%2)==part)
                check(set(x.net[a]).isdisjoint(x.net[b]),'Region split')
                alt[b]=proposal(name,x[a],m[a],x[b])
        use=f.year.ge(2013)
        out=f.loc[use,['id']].copy()
        out[PS]=valid(p[use],len(out))
        out[RS]=valid(alt[use],len(out))
    except Exception:
        save(stamp,dict(source=tag,ok=False,why=traceback.format_exc()))
        return name,False
    check(tag==sha(src),'Code changed')
    save(dest,out)
    save(stamp,dict(source=tag,ok=True,forecast=sha(dest)))
    return name,True
def proposals():
    with ProcessPoolExecutor(3) as pool:
        for k in pool.map(fold,NAMES): print(k,flush=True)
def plan():
    verify_prior()
    check(not LOCK.exists(),'Already selected')
    good=[n for n in NAMES if fold(n)[1]]
    files=[PARENT,HERE/'AGENT.md',HERE/'PROTOCOL.md']+list(HERE.glob('*.py'))+list((DEV/'proposals').glob('*'))
    files+=[DEV/'evidence.csv',prev.DEV/'forward.csv',DEV.parent.parent/'ranking/dev/dynamic.csv']+list((HERE/'sources').rglob('*.py'))+list((HERE/'sources').rglob('*.json'))+list(DEV.glob('*_sources.json'))+[DEV/(k+'.json') for k in ('sources',*NEW)]
    files+=[HERE.parent/'ranking'/n for n in ('data.py','controls.py','bayes.py')]
    save(PLAN,dict(rounds=good,hashes=hashes(files)))
def verify_model():
    verify_prior()
    verify(PLAN)
    return verify(LOCK)
def concordance(p,y,at,net):
    # AUROC pooled only over pairs sharing a network.
    a=[]
    for j in range(2):
        correct=total=0
        for n in np.unique(net):
            use=(net==n)&at[:,j]
            pos=y[use,j].astype(bool)
            yes=pos.sum()
            pairs=yes*(len(pos)-yes)
            if pairs:
                total+=pairs
                correct+=rankdata(p[use,j])[pos].sum()-yes*(yes+1)/2.
        check(total>0,'No ranking pairs')
        a.append(correct/total)
    return np.asarray(a)
def select():
    items=verify(PLAN)
    check(not LOCK.exists(),'Already selected')
    f,x,m=cases()
    keep=f.year.ge(2013)
    y=binary(m[keep.values])
    x=x[keep].reset_index(drop=True)
    f=f[keep].reset_index(drop=True)
    at=eligibility(f)
    base=x[RS].values
    factor=scale(y,base,at)
    q=base; qa=base
    weights={'parent':1.}
    log=[]
    for name in items['rounds']:
        pred=load(DEV/'proposals'/(name+'.csv'))
        check(pred.id.equals(f.id),'Row order')
        p,pa=pred[PS].values,pred[RS].values
        old=loss(y,q); oa=loss(y,qa)
        rank=concordance(q,y,at,x.net.values)
        ra=concordance(qa,y,at,x.net.values)
        best=None
        for step in [.125,.25,.5]:
            w=q+step*(p-q);wa=qa+step*(pa-qa)
            new=loss(y,w)
            delta=((old-new)*factor).sum(1)
            gain=delta.sum()
            outgain=((oa-loss(y,wa))*factor).sum()
            auc=concordance(w,y,at,x.net.values)-rank
            outauc=concordance(wa,y,at,x.net.values)-ra
            bynet={n:delta[f.region.eq(n).values].sum() for n in NETS}
            bytime={f'fold{a}':delta[f.year.between(a,b-1).values].sum() for a,b in PERIODS}
            brier=((y-q)**2-(y-w)**2).mean()
            cross=(old-new)[at].mean()
            m5 = at[:,1]
            primary = (old-new)[m5,1].mean()
            general = (oa-loss(y,wa))[m5,1].mean()
            score=gain+.5*auc.mean()
            ok=(gain>.0002 and gain>delta.max() and outgain>0 and cross>0 and brier>=0
                and auc.mean()>0 and auc.min()>-.002 and outauc.mean()>0 and auc[1]>0
                and primary>0 and general>0 and outauc[1]>0
                and sum(v>0 for v in bynet.values())>=5 and sum(v>0 for v in bytime.values())>=2
                and (new.mean(0)<=1.02*old.mean(0)).all())
            row=dict(proposal=name,step=step,gain=gain,score=score,without_best=gain-delta.max(),
                     excluded_gain=outgain,rank4=auc[0],rank5=auc[1],excluded_rank=outauc.mean(),
                     cross_gain=cross,brier_gain=brier,m5_gain=primary,m5_excluded_gain=general,**bynet,**bytime,ok=ok,chosen=False)
            log.append(row)
            if ok and (not best or score>best[0]['score']): best=row,w,wa
        if best:
            item,q,qa=best
            item['chosen']=True
            step=item['step']
            weights={k:v*(1-step) for k,v in weights.items()}
            weights[name]=step
    stats=[]
    for label,p in [('parent',base),('model',q),('excluded',qa)]:
        rank=concordance(p,y,at,x.net.values)
        for j,k in enumerate(LEVELS):
            for task,take in [('cross',at[:,j]),('any',np.ones(len(f),dtype=bool))]:
                stats.append(dict(model=label,k=k,task=task,n=take.sum(),hits=y[take,j].sum(),
                    loss=loss(y[take,j],p[take,j]).mean(),brier=((y[take,j]-p[take,j])**2).mean(),
                    within_auc=rank[j] if task=='cross' and j<2 else None))
    save(DEV/'rounds.csv',pd.DataFrame(log))
    save(DEV/'metrics.csv',pd.DataFrame(stats))
    save(LOCK,dict(weights=weights,hashes=hashes([PLAN,DEV/'rounds.csv',DEV/'metrics.csv'])))
    print(weights,flush=True)
def predict(z):
    weights=verify_model()['weights']
    _,x,y=cases()
    p=z[RS].values*weights['parent']
    for name,w in weights.items():
        if name!='parent': p+=proposal(name,x,y,z)*w
    return valid(p,len(z))
def fixed(z):
    names=verify(PLAN)['rounds']
    _,x,y=cases()
    p=np.mean([proposal(n,x,y,z) for n in names],axis=0)
    return valid(p,len(z))
if __name__=='__main__': {'proposals':proposals,'plan':plan,'select':select}[sys.argv[1]]()
