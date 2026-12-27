"""Matched changes when replacing the learned component or removing snapshots."""
import numpy as np
import pandas as pd
from .score import OUT, read, pair, scores, outcomes, inputs, components, ci
from .assess import verify


def effects(split):
    x = inputs(split)
    f = read("predictions_"+split)
    pd.testing.assert_series_equal(x.id,f.id)
    groups = components(x)
    y = outcomes(x)
    for model,base in (("v3","etas"),("climbed","etas"),("selected","climbed"),
                       ("selected","no_learning"),("selected","count_only"),("selected","v529"),
                       ("selected","single"),("refined","selected")):
        d = scores(pair(f,model),y)[0]-scores(pair(f,base),y)[0]
        for stratum,m in (("all",np.ones(len(f),bool)),("active",x.n3.to_numpy()>=1)):
            for i,target in enumerate(("joint","M3","M4")):
                v = d[m,i]
                lo,hi = ci(v,groups[m])
                yield dict(panel=split,model=model,reference=base,stratum=stratum,target=target,
                           n=len(v),nats=v.sum(),gain=np.exp(v.mean()),lo=lo,hi=hi)


if __name__ == "__main__":
    verify()
    df = pd.DataFrame([row for split in ("dev","test") for row in effects(split)])
    df.to_csv(OUT/"effects.csv",index=False)
