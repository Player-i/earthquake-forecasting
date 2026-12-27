"""Frozen synthetic-only stress experiment. Never accesses an archive or USGS labels."""
import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

from .model import forecast

SEED=56020261218
N=1000
SCENARIOS=("omori_null","short_hawkes","dual_hawkes","new_background","report_dropout")
MODELS=("candidate","mixture","zero_branch","branching","branch25","branch50","fixed_branch")
REFERENCES=("mixture","zero_branch")


def generate(rng, scenario):
    """Independent full process; no realizations condition model choices."""
    d=float(rng.choice([60,90,180,270]))
    s=d+float(rng.choice([0.,.25,2.]))
    days=30.
    end=s+days
    A=rng.gamma(2.,1.5)
    q=rng.beta(2.,18.)
    base=.05*np.expm1(rng.uniform(0.,math.log1p(end/.05),rng.poisson(A*math.log1p(end/.05))))
    events=base.tolist()
    if scenario=="new_background":
        start=d-45.
        B=rng.gamma(1.,.03)
        events.extend(rng.uniform(start,end,rng.poisson(B*(end-start))).tolist())
    if scenario in ("short_hawkes","dual_hawkes","report_dropout"):
        kappa=.65 if scenario=="dual_hawkes" else .4
        i=0
        while i<len(events):
            t=events[i]
            n=rng.poisson(kappa)
            tau=rng.choice([1.,21.],n,p=[.4,.6]) if scenario=="dual_hawkes" else 7.
            child=t+rng.exponential(tau,size=n)
            events.extend(child[child<end].tolist())
            i+=1
    t=np.sort(np.asarray(events,float))
    mark=rng.random(len(t))<q
    observed=t<=d
    if scenario=="report_dropout":
        vulnerable=(t<3.)|(t>d-14.)
        drop=rng.random(len(t))<np.where(mark,.1,.5)
        observed &= ~(vulnerable&drop)
    future=(t>=s)&(t<end)
    y=int(future.any())+int((future&mark).any())
    return t[observed],int(mark[observed].sum()),d,s,3.,days,y


def class_prob(p):
    p=np.asarray(p)
    a=np.column_stack([1-p[:,0],p[:,0]-p[:,1],p[:,1]])
    if not np.isfinite(a).all() or (a<0).any():
        raise ArithmeticError("Incoherent maximum class probability")
    a=np.maximum(a,1e-6)
    return a/a.sum(axis=1,keepdims=True)


def paired_scores(run, labels, draws, scenario):
    y=np.array(labels,dtype=int)
    probs={k:np.stack([r[k] for r in run]) for k in MODELS}
    for endpoint,truth in (("joint",y),("M3",y>0),("M4",y==2)):
        log={}; brier={}
        for key,p in probs.items():
            if endpoint=="joint":
                a=class_prob(p)
                log[key]=np.log(a[np.arange(len(y)),truth])
                brier[key]=((a-np.eye(3)[truth])**2).sum(axis=1)
            else:
                a=np.clip(p[:,0 if endpoint=="M3" else 1],1e-6,1-1e-6)
                log[key]=np.where(truth,np.log(a),np.log1p(-a))
                brier[key]=(a-truth)**2
        for model in MODELS:
            for ref in REFERENCES:
                if model==ref:
                    continue
                delta=log[model]-log[ref]
                sampled=delta[draws].mean(axis=1)
                lo,hi=np.quantile(sampled,[.025,.975])
                lo_adj,hi_adj=np.quantile(sampled,[.0025,.9975])
                yield dict(scenario=scenario,endpoint=endpoint,model=model,reference=ref,
                           decisions=len(y),M3_hits=int((y>0).sum()),M4_hits=int((y==2).sum()),
                           mean_nats=float(delta.mean()),low95_nats=float(lo),high95_nats=float(hi),
                           low_adj_nats=float(lo_adj),high_adj_nats=float(hi_adj),
                           active_nats=float(delta[y>0].sum()),quiet_nats=float(delta[y==0].sum()),
                           M4_event_nats=float(delta[y==2].sum()),brier_diff=float((brier[model]-brier[ref]).mean()))


def stress():
    rows=[]
    for i,scenario in enumerate(SCENARIOS):
        rng=np.random.default_rng(np.random.SeedSequence([SEED,i]))
        samples=[]
        ys=[]
        for _ in range(N):
            *inputs,y=generate(rng,scenario)
            samples.append(forecast(*inputs))
            ys.append(y)
        draws=np.random.default_rng(np.random.SeedSequence([529,i])).integers(N,size=(10000,N),dtype=np.int32)
        rows.extend(paired_scores(samples,ys,draws,scenario))
    return pd.DataFrame(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["write","verify"])
    a=p.parse_args()
    path=Path(__file__).resolve().parents[1]/"results/v5.60/synthetic_summary.csv"
    table=stress()
    if a.action=="write":
        path.parent.mkdir(parents=True,exist_ok=True)
        table.to_csv(path,mode="x",index=False)
    pd.testing.assert_frame_equal(table,pd.read_csv(path),atol=1e-10,rtol=1e-10)
    primary=table.query("endpoint=='joint' and model=='candidate'")
    m4=table.query("endpoint=='M4' and model=='candidate'")
    hawkes=primary.scenario.isin(["short_hawkes","dual_hawkes"])
    promising=bool((primary[hawkes].low_adj_nats>0).all() and
                   (primary[~hawkes].mean_nats>=0).all() and
                   (m4.mean_nats>=0).all() and (primary.active_nats>=0).all())
    print("Synthetic mechanism screen:",promising)
    print(primary[["scenario","reference","M3_hits","M4_hits","mean_nats","low95_nats","high95_nats","low_adj_nats","active_nats","quiet_nats"]].to_string(index=False))


if __name__=="__main__":
    main()
