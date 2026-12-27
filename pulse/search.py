"""Nested expansion of the upgraded ETAS benchmark with forward-only selection."""
import numpy as np
import pandas as pd
import sys
from limits.optimize import solve,certificate
from limits.search import objective
from switch.search import concordance
from escalation.climb import hashes,verify
from .data import (DEV,HERE,ROOT,NEW,DAY,epoch,load,save,check,eligibility,loss,verify_prior)
from .model import NAMES,FAMILIES
from .forward import YEARS,samples
PLAN=DEV/'plan.json'
LOCK=DEV/'selection.json'

def plan():
    verify_prior()
    check(not LOCK.exists(),'Already selected')
    files=[HERE/'AGENT.md',HERE/'PROTOCOL.md',DEV/'activity.csv']
    for pkg in ('pulse','limits','switch','ranking'):
        files+=list((ROOT/pkg).glob('*.py'))
    for rel in ['limits/dev/availability.csv','switch/dev/evidence.csv','ranking/dev/dynamic.csv',
                'frontier/dev/selection.json','frontier/dev/forward.csv','limits/dev/sources.json']:
        files.append(ROOT/'results'/rel)
    files+=[DEV/(n+'.json') for n in ('sources',*NEW)]
    save(PLAN,dict(names=NAMES,hashes=hashes(files)))
def verify_model():
    verify_prior()
    verify(PLAN)
    return verify(LOCK)
def panel():
    f,x,y=samples()
    keep=f.year.ge(YEARS[0]).values
    f=f[keep].reset_index(drop=True)
    net=x.net.values[keep]
    prob=[]
    for name in NAMES:
        p=load(DEV/'streams'/(name+'.csv'))
        check(p.id.equals(f.id),'Forecast identity')
        prob.append(p.drop(columns='id').values)
    cubes=np.stack(prob,axis=-1)
    check(np.isfinite(cubes).all() and (cubes>=0).all() and (cubes<=1).all(),'Invalid bank')
    cubes=np.clip(cubes,1e-6,1-1e-6)
    return f,y[keep],eligibility(f),net,[cubes[:,:3,:],cubes[:,3:,:]]
def prepare():
    f,y,e,net,banks=panel()
    fit=f.t1.le(epoch(2016)-28*DAY).values
    check(f.t1[fit].max()+28*DAY<=f.ms_time[f.year.ge(2016)].min(),'Embargo')
    # Use the earlier benchmark objective with a lighter penalty on this
    # much smaller change (added features, no new model architecture).
    fun=objective([np.clip(q[fit],1.e-6,1-1e-6) for q in banks],y[fit],e[fit],net[fit])
    base=np.eye(1,len(NAMES))[0]
    penalty=np.full(len(NAMES),.0005)
    penalty[0]=.0001
    def score(w):
        v,g=fun(w)
        d=w-base
        return v+((penalty-.01)*d)@d,g+2*(penalty-.01)*d
    return score,(f,y,e,net,banks,fit)
def select():
    verify(PLAN)
    check(not LOCK.exists(),'Model already selected')
    score,(f,y,e,net,banks,fit)=prepare()
    rows=[];traces=[];stats=[]
    state=np.array([1.])
    for i,name in enumerate(NAMES):
        def partial(u):
            val,g=score(np.pad(u,(0,len(NAMES)-len(u))))
            return val,g[:len(u)]
        w,trace=solve(partial,state,1e-8)
        rows.append(dict(added=name,steps=len(trace)-1,objective=trace[-1][0],upper_bound=trace[-1][1],
                         **dict(zip(NAMES,w))))
        traces.extend(dict(added=name,step=j,objective=v,gap=b) for j,(v,b) in enumerate(trace))
        state=np.r_[w,0.]
    # Choose one stand-alone family before looking at outcomes on any new region.
    lead=max(FAMILIES,key=lambda name:w[NAMES.index(name)])
    for split,take in [('fit',fit),('check2016',f.year.eq(2016).values)]:
        for arm,bank in zip(('time','transfer'),banks):
            for name,p in list(zip(NAMES,np.moveaxis(bank,-1,0)))+[('model',bank@w)]:
                rank=concordance(p[take],y[take],e[take],net[take])
                for j,k in enumerate([4,5]):
                    use=take&e[:,j]
                    L=loss(y[use,j],p[use,j])
                    other=loss(y[use,j],bank[use,j,0])
                    stats.append(dict(split=split,arm=arm,model=name,k=k,n=int(use.sum()),hits=y[use,j].sum(),
                            expected=p[use,j].sum(),loss=L.mean(),reduction_pct=100*(1-L.mean()/other.mean()),
                            within_auc=rank[j]))
    logs=[]
    for label,v in [('path',rows),('iterations',traces),('metrics',stats)]:
        path=DEV/(label+'.csv')
        logs.append(path)
        save(path,pd.DataFrame(v))
    files=[PLAN]+logs+list((DEV/'streams').glob('*.csv'))
    save(LOCK,dict(weights=dict(zip(NAMES,w)),lead=lead,hashes=hashes(files)))
    print('Frozen',lead,dict(zip(NAMES,np.round(w,5))),trace[-1],flush=True)
def audit():
    item=verify_model()
    fun,_=prepare()
    for i,r in load(DEV/'path.csv').iterrows():
        w=np.array([float(r[n] or 0.) for n in NAMES])
        check(abs(w.sum()-1)<1e-12 and w.min()>=0 and (w[i+1:]==0).all(),'Simplex')
        v,g=fun(w)
        gap=certificate(w[:i+1],g[:i+1])
        check(gap<=1.001e-8 and abs(gap-r.upper_bound)<1e-12 and abs(v-r.objective)<1e-12,'Gap')
    check(all(item['weights'][n]==u for n,u in zip(NAMES,w)),'Selection')
    check(item['lead']==max(FAMILIES,key=lambda k:item['weights'][k]),'Leader')
    print('Verified all nested solves. Final gap',gap)
if __name__=='__main__':{'plan':plan,'select':select,'audit':audit}[sys.argv[1]]()
