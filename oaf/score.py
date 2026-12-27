"""Paired weekly V5.30 joint score, binary marginals and attribution."""
from pathlib import Path
import numpy as np
import pandas as pd
from .uncertainty import components, ci

OUT = Path(__file__).resolve().parents[1]/"results/oaf"
BASE = ["etas","v3","climbed","v529"]
EPS = 1e-6


def read(name):
    return pd.read_csv(OUT/(name+".csv"),float_precision="round_trip")


def inputs(split,base="base"):
    x = read("issues")
    x = x[x.split == split].copy()
    for field in (base,"earlier"):
        x = x.merge(read(field),on="id",validate="one_to_one")
    if len(x) != {"dev":85,"test":67}[split]:
        raise ValueError("Incomplete panel")
    return x


def aligned(x,name):
    f = read(name).set_index("id")
    if not f.index.is_unique:
        raise ValueError("Repeated issue in "+name)
    return f.loc[x.id]


def reference(x):
    return aligned(x,"controls")[["p3","p4"]].to_numpy()


def outcomes(x):
    y = aligned(x,"labels")[["y3","y4"]].to_numpy(int)
    if (y[:,1]>y[:,0]).any() or not np.isin(y,[0,1]).all():
        raise ValueError("Invalid verification")
    return y


def pair(x,name):
    return x[[name+"3",name+"4"]].to_numpy(float)


def validate(p,n):
    if (p.shape!=(n,2) or not np.isfinite(p).all() or (p<0).any() or (p>1).any()
            or (p[:,0]<p[:,1]).any()):
        raise ValueError("Invalid nested forecast")


def scores(p,y):
    validate(p,len(y))
    p3,p4 = p.T
    q = np.maximum(np.column_stack([1-p3,p3-p4,p4]),EPS)
    q /= q.sum(axis=1,keepdims=True)
    idx = y.sum(axis=1)
    log = np.log(q[np.arange(len(y)),idx])
    brier = ((q-np.eye(3)[idx])**2).sum(axis=1)
    z = np.clip(p,EPS,1-EPS)
    return (np.column_stack([log,np.where(y,np.log(z),np.log1p(-z))]),
            np.column_stack([brier,(z-y)**2]))


def objective(delta,mask):
    return np.array([delta[:,0].mean(),delta[mask,0].mean(),
                     delta[:,2].mean(),delta[mask,2].mean()])


def compare(x,y,models,detail=True):
    groups = components(x)
    u = reference(x)
    ref,ref_brier = scores(u,y)
    strata = dict(all=np.ones(len(x),bool),active=x.n3.to_numpy()>=1)
    if detail:
        strata.update(no_prior=x.n3.to_numpy()==0,lag48=(x.creation_time-x.ms_time).to_numpy()==172800000,
                      lead300=(x.t0-x.index_time).to_numpy()>=300000,
                      quiet=y[:,0]==0,hit3=y[:,0]==1,hit3only=y.sum(axis=1)==1,hit4=y[:,1]==1)
    out = []
    for name,p in models.items():
        val,br = scores(p,y)
        for stratum,m in strata.items():
            if not m.any():
                continue
            for i,metric in enumerate(["joint","M3","M4"]):
                delta = (val-ref)[m,i]
                bounds = ci(delta,groups[m]) if detail else [np.nan]*2
                out.append(dict(panel=x.split.iat[0],model=name,stratum=stratum,target=metric,
                    n=int(m.sum()),groups=len(np.unique(groups[m])),hits3=y[m,0].sum(),hits4=y[m,1].sum(),
                    expected3=p[m,0].sum(),expected4=p[m,1].sum(),usgs3=u[m,0].sum(),usgs4=u[m,1].sum(),
                    logscore=val[m,i].mean(),usgs_logscore=ref[m,i].mean(),nats=delta.sum(),
                    gain=np.exp(delta.mean()),lo=bounds[0],hi=bounds[1],
                    ceiling=np.exp(-ref[m,i].mean()),brier=br[m,i].mean(),usgs_brier=ref_brier[m,i].mean()))
    return pd.DataFrame(out)


if __name__ == "__main__":
    x = inputs("dev")
    y = outcomes(x)
    table = compare(x,y,{name:pair(x,name) for name in BASE},False)
    table.to_csv(OUT/"baseline_dev.csv",index=False)
    print(table.query("target!='M3'")[["model","stratum","target","n","hits3","hits4","gain","ceiling","brier","usgs_brier"]].to_string(index=False))
