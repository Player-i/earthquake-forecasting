"""Frozen synthetic-only stress test; no catalog or official forecast access."""
import argparse
import math
from pathlib import Path
import numpy as np
import pandas as pd
from .model import forecast

SEED=56220261218
N=500
SCENARIOS=('rare_omori','broad_omori','episodic_background','variable_branching','nonuniform_dropout')
MODELS=('candidate','mixture','zero_branch','no_background','fixed_weights')
REFERENCES=('mixture','zero_branch')


def generate(rng,scenario):
    d=float(rng.choice([65,105,210,330])); s=d+float(rng.choice([0.,.5,1.5])); L=30.; end=s+L
    # The rare null uses the V5.47 productivity prior exactly. All other
    # DGPs use a lognormal, not the candidate's gamma mixture.
    A=rng.gamma(.25,.5) if scenario=='rare_omori' else np.clip(rng.lognormal(math.log(.8),1.9),.002,75.)
    q=rng.beta(1.4,12.6)
    exposure=math.log1p(end/.05)
    events=(.05*np.expm1(rng.uniform(0.,exposure,rng.poisson(A*exposure)))).tolist()
    if scenario=='episodic_background':
        start=max(0.,d-rng.uniform(15.,70.)); stop=min(end,d+rng.uniform(12.,70.))
        B=rng.gamma(1.5,.035)
        events.extend(rng.uniform(start,stop,rng.poisson(B*(stop-start))).tolist())
    if scenario=='variable_branching':
        kappa=rng.uniform(.15,.65)
        i=0
        while i<len(events):
            n=rng.poisson(kappa)
            children=events[i]+rng.gamma(2.,3.5,n)
            events.extend(children[children<end].tolist())
            i+=1
    t=np.sort(np.asarray(events,dtype=float)); mark=rng.random(len(t))<q
    observed=(t<=d)&(t>0)
    if scenario=='nonuniform_dropout':
        # Unobserved incompleteness affects historical input only, not targets.
        drop=np.where(t<7.,np.where(mark,.15,.7),np.where(t>d-10.,np.where(mark,.1,.35),0.))
        observed &= ~(rng.random(len(t))<drop)
    future=(t>=s)&(t<end)
    y=int(future.any())+int((future&mark).any())
    return t[observed],int(mark[observed].sum()),d,s,3.,L,y


def class_prob(p):
    p=np.asarray(p)
    # Allow only floating-point roundoff on closed probability bounds.
    # The high-activity stress run exposed an unchanged V5.47 sum
    # 4.663e-15 above one; do not loosen substantive nesting checks.
    tol=1e-12
    if (not np.isfinite(p).all() or (p < -tol).any() or
            (p > 1+tol).any() or (p[:,1] > p[:,0]+tol).any()):
        raise ArithmeticError('Incoherent nested probabilities')
    p=np.clip(p,0.,1.)
    p[:,1]=np.minimum(p[:,1],p[:,0])
    a=np.column_stack([1-p[:,0],p[:,0]-p[:,1],p[:,1]])
    a=np.maximum(a,1e-6)
    return a/a.sum(axis=1,keepdims=True)


def paired(run,labels,draws,scenario):
    y=np.asarray(labels,dtype=int)
    probs={k:np.stack([r[k] for r in run]) for k in MODELS}
    for endpoint,truth in [('joint',y),('M3',y>0),('M4',y==2)]:
        log={}; brier={}
        for name,p in probs.items():
            if endpoint=='joint':
                a=class_prob(p)
                log[name]=np.log(a[np.arange(len(y)),truth])
                brier[name]=np.square(a-np.eye(3)[truth]).sum(axis=1)
            else:
                a=np.clip(p[:,0 if endpoint=='M3' else 1],1e-6,1-1e-6)
                log[name]=np.where(truth,np.log(a),np.log1p(-a))
                brier[name]=np.square(a-truth)
        for name in MODELS:
            for ref in REFERENCES:
                if name==ref: continue
                delta=log[name]-log[ref]
                sample=delta[draws].mean(axis=1)
                lo,hi=np.quantile(sample,[.025,.975]); la,ha=np.quantile(sample,[.0025,.9975])
                yield dict(scenario=scenario,endpoint=endpoint,model=name,reference=ref,decisions=len(y),
                    M3_hits=int((y>0).sum()),M4_hits=int((y==2).sum()),mean_nats=float(delta.mean()),
                    low95_nats=float(lo),high95_nats=float(hi),low_adj_nats=float(la),high_adj_nats=float(ha),
                    active_nats=float(delta[y>0].sum()),quiet_nats=float(delta[y==0].sum()),
                    M4_event_nats=float(delta[y==2].sum()),brier_diff=float((brier[name]-brier[ref]).mean()))


def stress():
    rows=[]
    for i,scenario in enumerate(SCENARIOS):
        rng=np.random.default_rng(np.random.SeedSequence([SEED,i]))
        run=[]; labels=[]
        for _ in range(N):
            *inputs,y=generate(rng,scenario)
            run.append(forecast(*inputs)); labels.append(y)
        draws=np.random.default_rng(np.random.SeedSequence([562529,i])).integers(N,size=(10000,N),dtype=np.int32)
        rows.extend(paired(run,labels,draws,scenario))
    return pd.DataFrame(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['write','verify'])
    a=p.parse_args()
    path=Path(__file__).resolve().parents[1]/'results/v5.62/synthetic_summary.csv'
    table=stress()
    if a.action=='write':
        path.parent.mkdir(parents=True,exist_ok=True)
        table.to_csv(path,mode='x',index=False)
    pd.testing.assert_frame_equal(table,pd.read_csv(path),atol=1e-10,rtol=1e-10)
    primary=table.query("endpoint=='joint' and model=='candidate'")
    m4=table.query("endpoint=='M4' and model=='candidate'")
    broad=primary.scenario.eq('broad_omori')
    screen=bool((primary[broad].low_adj_nats>0).all() and
                (primary[~broad].mean_nats>=0).all() and
                (primary.active_nats>=0).all() and (m4.mean_nats>=0).all() and
                (primary.M3_hits>0).all() and (primary.M4_hits>0).all())
    print('Synthetic mechanism screen:',screen)
    print(primary[['scenario','reference','M3_hits','M4_hits','mean_nats','low95_nats',
                   'high95_nats','low_adj_nats','active_nats','quiet_nats']].to_string(index=False))


if __name__=='__main__':
    main()
