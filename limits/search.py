"""Blind forward calibration with a second region-exclusion check and rank guards."""
import json,sys,traceback
from concurrent.futures import ProcessPoolExecutor
from importlib import import_module
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from escalation.climb import hashes,verify
from .optimize import solve
from scipy.special import expit
from switch.search import concordance
from frontier.search import LOCK as PARENT
from .data import (DEV,HERE,NETS,NEW,RS,PS,DAY,LEVELS,cases,epoch,binary,eligibility,prev,
                   load,save,valid,check,sha,loss,verify_prior)
PERIODS=tuple((y,y+1) for y in range(2013,2017))
NAMES=tuple(f'e{i:02d}' for i in range(1,11))
PLAN=DEV/'plan.json'
LOCK=DEV/'selection.json'
def proposal(name,x,y,z,inspect=False):
    fn=import_module('limits.'+name).predict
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
    files=[PARENT,HERE/'AGENT.md',HERE/'POINT.md',HERE/'PROTOCOL.md']+list(HERE.glob('*.py'))+list((DEV/'proposals').glob('*'))
    files+=[DEV/'availability.csv',prev.DEV/'forward.csv',DEV.parent.parent/'ranking/dev/dynamic.csv',DEV.parent.parent/'switch/dev/evidence.csv']
    files+=list((HERE/'sources').rglob('*.py'))+[DEV/(k+'.json') for k in ('sources',*NEW)]
    for pkg in ('ranking','switch'):
        files+=list((HERE.parent/pkg).glob('*.py'))
    files+=[DEV.parent.parent/'switch/dev/selection.json']
    files+=[DEV.parent.parent/'seven/dev'/n for n in ('blocks.csv','targets.csv','inputs.json')]
    save(PLAN,dict(rounds=good,hashes=hashes(files)))

def verify_model():
    verify_prior()
    verify(PLAN)
    return verify(LOCK)

def objective(banks,y,mask,net):
    """Two chronological prediction streams. All denominators are fixed before optimization."""
    rng=np.random.default_rng(830159)
    terms=[];pairs=[]
    for bank in banks:
        for j in (0,1):
            use=mask[:,j]
            outcome=y[use,j].astype(bool)
            pred=bank[use,j,:]
            reg=net[use]
            # Equal tradeoff between case weights and square-root population weighting.
            _,inv,ct=np.unique(reg,return_inverse=True,return_counts=True)
            root=1/np.sqrt(ct[inv])
            weight=.5/len(pred)+.5*root/root.sum()
            prob=np.where(outcome[:,None],pred,1-pred)
            denom=weight@(-np.log(prob[:,0]))
            check(denom>0,'Null loss')
            terms.append((prob,weight/denom))
            # Same-network pairs. Keep each crossing, sample up to 64 quiet cases per crossing.
            diffs=[]
            for name in np.unique(reg):
                below=np.flatnonzero((reg==name)&~outcome)
                if not len(below):continue
                for hit in np.flatnonzero((reg==name)&outcome):
                    q=rng.choice(below,min(64,len(below)),replace=False)
                    diffs.append((pred[q]-pred[hit])/(.10 if j==0 else .025))
            pairs.append(np.vstack(diffs))
    anchor=np.eye(1,banks[0].shape[2])[0]
    def fun(w):
        value=.01*((w-anchor)@(w-anchor));g=.02*(w-anchor)
        for (p,a),d in zip(terms,pairs):
            z=p@w
            # SLSQP transient trial coordinates can be outside the simplex.
            safe=np.maximum(z,1e-15)
            value-=.95/len(terms)*(a@np.log(safe))
            g-=.95/len(terms)*((a/safe)@p)
            margin=d@w
            value+=.05/len(pairs)*np.logaddexp(0.,margin).mean()
            g+=.05/len(pairs)*(expit(margin)@d)/len(d)
        return value,g
    return fun

def arrays(names):
    f,x,m=cases()
    use=f.year.ge(2013)
    y=binary(m[use.values])
    x=x[use].reset_index(drop=True)
    f=f[use].reset_index(drop=True)
    prior=x[RS].values
    banks=[[prior],[prior]]
    for n in names:
        q=load(DEV/'proposals'/(n+'.csv'))
        check(q.id.equals(f.id),'ID')
        for cols,parts in zip((PS,RS),banks):
            parts.append(.4*prior+.6*q[cols].values)
    return f,y,eligibility(f),x.net.values,[np.clip(np.stack(p,axis=-1),1e-6,1-1e-6) for p in banks]

def select():
    info=verify(PLAN)
    check(not LOCK.exists(),'Already selected')
    f,y,mask,net,banks=arrays(info['rounds'])
    # Exclude targets near the start of 2016 and reserve 2016 as a development diagnostic.
    optimize=f.t1.le(epoch(2016)-28*DAY).values
    check(f.ms_time[f.year.ge(2016)].min()-f.t1[optimize].max()>=28*DAY,'Boundary')
    objective_fn=objective([p[optimize] for p in banks],y[optimize],mask[optimize],net[optimize])
    path=[];states=[]
    names=['parent']+info['rounds']
    state=np.array([1.])
    for j,name in enumerate(names):
        def partial(v):
            val,g=objective_fn(np.pad(v,(0,len(names)-len(v))))
            return val,g[:len(v)]
        w,hist=solve(partial,state,1.e-8)
        path.append(dict(added=name,steps=len(hist)-1,initial=hist[0][0],objective=hist[-1][0],
                         upper_bound=hist[-1][1],**dict(zip(names,w))))
        for k,(value,gap) in enumerate(hist): states.append(dict(added=name,step=k,objective=value,gap=gap))
        state=np.r_[w,0.]
    stats=[]
    for split,take in [('fit',optimize),('check2016',f.year.eq(2016).values)]:
        for arm,bank in zip(('time','excluded'),banks):
            for label,q in [('parent',bank[:,:,0]),('model',bank@w)]:
                auc=concordance(q[take],y[take],mask[take],net[take])
                for j,k in enumerate(LEVELS):
                    a=mask[:,j]&take
                    L=loss(y[a,j],q[a,j])
                    stats.append(dict(split=split,arm=arm,model=label,k=k,n=a.sum(),hits=y[a,j].sum(),expected=q[a,j].sum(),
                                loss=L.mean(),brier=np.mean((q[a,j]-y[a,j])**2),auc=auc[j] if j<2 else None))
    for key,rows in [('path',path),('iterations',states),('metrics',stats)]:save(DEV/(key+'.csv'),pd.DataFrame(rows))
    weights=dict(zip(names,.6*w))
    weights['parent']+=.4
    save(LOCK,dict(weights=weights,simplex=dict(zip(names,w)),hashes=hashes([PLAN,DEV/'path.csv',DEV/'iterations.csv',DEV/'metrics.csv'])))
    print('Final loss objective and optimization bound',hist[-1],'weights',weights,flush=True)

def predict(z):
    weights=verify_model()['simplex']
    _,x,y=cases()
    prior=z[RS].values
    p=np.clip(prior,1e-6,1-1e-6)*weights['parent']
    for name,w in weights.items():
        if name!='parent' and w>0:p+=np.clip(.4*prior+.6*proposal(name,x,y,z),1e-6,1-1e-6)*w
    return valid(p,len(z))

if __name__=='__main__':{'proposals':proposals,'plan':plan,'select':select}[sys.argv[1]]()
