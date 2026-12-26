"""Score late monthly releases with paired whole-mainshock resampling."""
import math
import numpy as np
import pandas as pd

from forecast_v523.replay import check
from forecast_v530.joint import categories, compare, scores
from forecast_v536.score import scalar
from forecast_v539.replay import adjusted, attach
from forecast_v544.cohort import ROOT
from forecast_v544.replay import options, save
from forecast_v545.study import issue, verify
from .panel import connected, lock
from .model import forecast

DEST = ROOT/"v5.47"


def summarize(d,keys):
    check(not d.empty and d.vid.is_unique and (d.y4<=d.y3).all(),"bad labels")
    g = connected(d)
    y3,y4 = d.y3.to_numpy(int),d.y4.to_numpy(int)
    refs = ["usgs","half"]+sorted(set(keys)-{"candidate"})
    pred = {}
    for k in ["candidate"]+refs:
        a,b = (d[k+str(m)].to_numpy(float) for m in (3,4))
        pred[k] = dict(joint=categories(a,b),M3=a,M4=b)
    for target,y in (("joint",y3+y4),("M3",y3),("M4",y4)):
        for model,ref in ([("candidate",r) for r in refs]+[(r,"usgs") for r in refs if r!="usgs"]):
            a,b = pred[model][target],pred[ref][target]
            row, = compare({"blend":a,ref:b},y,g)
            diff = scores(a,y)[0]-scores(b,y)[0]
            if target=="joint":
                def logs(k):
                    return [scalar(u,v,w) for u,v,w in zip(d[k+"3"],d[k+"4"],y,strict=True)]
                np.testing.assert_allclose(diff,np.subtract(logs(model),logs(ref)),atol=1e-12,rtol=0)
            lo,hi = adjusted(diff,g)
            leave = [math.exp(diff[g!=i].mean()) for i in np.unique(g) if (g!=i).any()]
            macro = pd.Series(diff).groupby(d.event.to_numpy()).mean().mean()
            # V5.30 names the row count sequences. Here each row is a decision.
            decisions = row.pop("sequences")
            yield dict(panel="all",target=target,model=model,sequences=d.event.nunique(),
                       decisions=decisions,equal_sequence_gain=math.exp(macro),
                       m3_hits=y3.sum(),m4_hits=y4.sum(),ceiling=math.exp(-row["reference_mean_log"]),
                       active_nats=diff[y>0].sum(),quiet_nats=diff[y==0].sum(),
                       adjusted_low=lo,adjusted_high=hi,drop_low=min(leave,default=np.nan),
                       drop_high=max(leave,default=np.nan),**row)


def run():
    data,work,action = options()
    meta = lock(data,work)
    path = DEST/"manifest.csv"
    if action=="lock":
        meta.to_csv(path,index=False,mode="x")
        print(meta.status.value_counts())
        return
    pd.testing.assert_frame_equal(meta,pd.read_csv(path,keep_default_na=False))
    valid = meta[meta.status=="ok"].reset_index(drop=True)
    cases = [issue(r,work/"raw",forecast) for r in valid.itertuples()]
    frame = attach(pd.DataFrame([a for a,b in cases]),[b for a,b in cases])
    check(frame.vid.equals(valid.vid),"wrong order")
    frame["event"] = valid.event
    verify(data,valid,frame)
    result = pd.DataFrame(summarize(frame,cases[0][1]))
    save(result,DEST,action)


if __name__=="__main__":
    run()
