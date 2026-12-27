"""Split development from all additional panels. Apply fresh agent moves sequentially."""
import argparse
from importlib import import_module
from pathlib import Path
from hashlib import sha256

import numpy as np
import pandas as pd
from oaf import score
from . import model

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT/"results/m4"
WEIGHT = (0.25,0.5,0.75,1.)
METRICS = ["joint","m4","early_joint","early_m4","recent_joint","recent_m4"]


def digest(file):
    return sha256(file.read_bytes()).hexdigest()


def training():
    x = score.read("issues").merge(score.read("base"),on="id",validate="one_to_one")
    if len(x)!=152 or (x.n3>0).sum()!=47:
        raise ValueError("Incorrect training panel")
    return x,score.outcomes(x),score.reference(x)


def propose(i,frame,p):
    agent = import_module(f"m4.r{i:02}")
    q = np.asarray(agent.propose(frame[model.KEYS].reset_index(drop=True).copy(),p.copy()),float)
    score.validate(q,len(frame))
    return q,(agent.__doc__ or agent.propose.__doc__).splitlines()[0]


def predict(x,path,weights):
    p = model.correct(x,path)
    active = x.n3.to_numpy()>0
    if active.any():
        for i,w in enumerate(weights,1):
            if w:
                q,_ = propose(i,x[active],p[active])
                p[active] = (1-w)*p[active]+w*q
    score.validate(p,len(x))
    np.testing.assert_array_equal(p[~active],score.pair(x,"climbed")[~active])
    return p


def admissible(change):
    return (change[:2].mean()>=.0005 and min(change[:2])>=-.002
            and min(change[2:])>=-.01)


def search(n):
    x,y,u=training()
    path=model.prior_path(x,y[:,1])
    m=(x.n3>0).to_numpy()
    early=x.split.to_numpy()[m]=="dev"
    ref=score.scores(u[m],y[m])[0][:,[0,2]]
    def gains(p):
        d=score.scores(p,y[m])[0][:,[0,2]]-ref
        return np.r_[d.mean(0),d[early].mean(0),d[~early].mean(0)]
    p=model.correct(x,path)[m]
    old=gains(p)
    baselines=pd.DataFrame([dict(model=k,**dict(zip(METRICS,np.exp(gains(a)))))
                for k,a in (("climbed",score.pair(x,"climbed")[m]),("m4",p))])
    logs=[]
    for i in range(1,n+1):
        if len(logs)>=6 and not any(d["weight"] for d in logs[-6:]):
            raise ValueError("Development plateau reached")
        if np.exp(old[0])>=1.3 and old[1]>=0:
            raise ValueError("Development goal reached")
        q,label=propose(i,x[m],p)
        choices=[]
        for w in WEIGHT:
            z=(1-w)*p+w*q
            g=gains(z)
            if admissible(g-old):
                choices.append((g[:2].mean(),w,g,z))
        if choices:
            _,w,new,p=max(choices,key=lambda a:a[0])
        else:
            w,new=0.,old
        log=dict(round=i,agent=f"m4r{i:02}",change=label,weight=w,
                 step_nats=(new[:2]-old[:2]).mean(),sha256=digest(HERE/f"r{i:02}.py"))
        log.update(zip(METRICS,np.exp(new)))
        log.update(zip(["proposal_"+k for k in METRICS],np.exp(gains(q))))
        logs.append(log)
        old=new
    return baselines,pd.DataFrame(logs),path


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("n",type=int)
    args=parser.parse_args()
    base,log,path=search(args.n)
    for name,df in (("baseline",base),("parameters",path),("rounds",log)):
        f=OUT/(name+".csv")
        if df.empty:
            continue
        if f.exists():
            prev=pd.read_csv(f,float_precision="round_trip")
            pd.testing.assert_frame_equal(df.iloc[:len(prev)],prev,check_exact=True)
        df.to_csv(f,index=False)
    if log.empty:
        print(base.to_string(index=False))
    else:
        print(log[["round","weight","step_nats",*METRICS]].tail(4).round(5).to_string(index=False))
