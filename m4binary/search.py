"""Binary M4+ development. Only the original historical release IDs are admissible."""
from importlib import import_module
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from scipy.special import logit, expit
from m4 import freeze, model
from m4.search import digest, ROOT
from oaf import score

SOURCE="9dbd4bbb910e47d00bc93dc5899e348359689e0b1fd077ef89e7532474821ba5"
HERE=Path(__file__).resolve().parent
OUT=ROOT/"results/m4binary"
GRID=np.array([.25,.50,.75,1.])
FIELDS=[c for c in model.KEYS if c not in ("reg_lat","reg_lon","lat","lon")]
EPS=score.EPS


def history():
    if digest(freeze.OUT/"lock.json")!=SOURCE:
        raise ValueError("Unrecognized starting model")
    freeze.verify_original()
    lock=freeze.verify()
    x=freeze.frame("history")
    old=freeze.read("history_predictions")
    pd.testing.assert_series_equal(x.id,old.id)
    p=score.pair(old,"selected")
    np.testing.assert_array_equal(p,freeze.search.predict(x,freeze.read("parameters"),lock["weights"]))
    sel=x.n3.to_numpy()>=1
    a=x[sel].reset_index(drop=True)
    y=score.outcomes(a)[:,1]
    u=score.reference(a)[:,1]
    early=a.split.eq("dev").to_numpy()
    if (len(a),int(y.sum()),int(early.sum()),int(y[early].sum()))!=(47,8,25,3):
        raise ValueError("Historical cohorts changed")
    return a,early,y,u,p[sel,1]


def logscore(p,y):
    z=np.clip(p,EPS,1-EPS)
    return np.where(y,np.log(z),np.log1p(-z))


def move(i,x,p):
    module=import_module(f"m4binary.r{i:02}")
    f=module.shift
    q=np.asarray(f(x[FIELDS].copy().reset_index(drop=True),p.copy()),float)
    if q.shape!=p.shape or not np.isfinite(q).all():
        raise ValueError(f"Bad probability shift in round {i}")
    z=logit(np.clip(p,1e-12,1-1e-12))
    return z,np.clip(q,-3.,3.),(f.__doc__ or module.__doc__).strip().splitlines()[0]


def predict(x,start,weights):
    """Only update the binary part of each active probability pair."""
    p=start.copy()
    a=x.n3.to_numpy()>=1
    if a.any():
        b=p[a,1]
        for i,w in enumerate(weights,1):
            if w:
                z,d,_=move(i,x[a],b)
                b=expit(z+w*d)
        p[a]=model.combine(model.separate(p[a])[0],b)
    score.validate(p,len(x))
    return p


def run(dataset,n,train=None):
    x,early,y,u,p=dataset
    replay=train is not None
    if train is None:
        train=np.ones_like(y,dtype=bool)
    periods=[g for g in (train & early,train & ~early) if g.any()]
    ref=logscore(u,y)
    def gain(v,mask=train):
        return np.exp((logscore(v,y)-ref)[mask].mean())
    rows=[]
    for i in range(1,n+1):
        if gain(p)>=1.30:
            if replay:
                break
            raise ValueError("First development crossing already reached")
        z,d,label=move(i,x,p)
        candidates=expit(z+GRID[:,None]*d)
        benefit=logscore(candidates,y)-logscore(p,y)
        avg=benefit[:,train].mean(1)
        admissible=(avg>=.0005)
        for group in periods:
            admissible &= benefit[:,group].mean(1)>=-.01
        best=int(np.argmax(np.where(admissible,avg,-np.inf)))
        w=0.
        step=0.
        if admissible.any():
            w=GRID[best]
            p=candidates[best]
            step=avg[best]
        if not replay:
            rows.append(dict(round=i,agent=f"binary{i:02}",change=label,weight=w,
                delta_nats=step,gain=gain(p),early=gain(p,early),recent=gain(p,~early),
                full_step_gain=gain(candidates[-1]),expected=p.sum(),brier=((p-y)**2).mean(),
                sha256=digest(HERE/f"r{i:02}.py")))
    return pd.DataFrame(rows),p


def ledger(n):
    data=history()
    a,early,y,u,p=data
    print("frozen",np.exp((logscore(p,y)-logscore(u,y)).mean()),"ceiling",np.exp(-logscore(u,y).mean()))
    if not n:
        return
    f=OUT/"rounds.csv"
    table,final=run(data,n)
    if f.exists():
        old=pd.read_csv(f,float_precision="round_trip")
        pd.testing.assert_frame_equal(table.iloc[:len(old)],old,check_exact=True,check_dtype=False)
    np.testing.assert_array_equal(predict(a,np.column_stack((np.ones_like(p),p)),table.weight)[:,1],final)
    table.to_csv(f,index=False)
    print(table[["round","weight","gain","early","recent","full_step_gain","expected","brier"]].tail(4).round(6).to_string(index=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("rounds",type=int)
    ledger(parser.parse_args().rounds)
