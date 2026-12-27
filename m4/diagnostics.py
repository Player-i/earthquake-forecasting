"""Decompose active scores. Realized outcome strata are never selection metrics."""
import numpy as np
import pandas as pd
from oaf import score
from oaf.uncertainty import components
from .freeze import verify,read,NAMES,OUT


def diagnostics(panel,f):
    d=f.loc[f.n3>0].reset_index(drop=True)
    y=d[["y3","y4"]].to_numpy(int)
    u=score.pair(d,"usgs")
    g=components(d)
    ref=score.scores(u,y)[0]
    for name in NAMES:
        p=score.pair(d,name)
        delta=score.scores(p,y)[0]-ref
        for i,target in enumerate(["joint","M3","M4"]):
            loo=np.array([np.exp(delta[g!=k,i].mean()) for k in np.unique(g)])
            row=dict(panel=panel,model=name,target=target,n=len(y),groups=len(loo),
                     min_delete=loo.min(),max_delete=loo.max())
            for j,label in enumerate(("quiet","small","large")):
                h=y.sum(1)==j
                row[label+"_n"]=int(h.sum())
                row[label+"_nats"]=delta[h,i].sum()
                row[label+"_gain"]=np.exp(delta[h,i].mean()) if h.any() else np.nan
            yield row


if __name__=="__main__":
    verify()
    f=read("paired")
    rows=[]
    for panel in ["history","early","recent","late"]:
        rows.extend(diagnostics(panel,f[(f.panel==panel)|(f.period==panel)]))
    pd.DataFrame(rows).to_csv(OUT/"diagnostics.csv",index=False)
