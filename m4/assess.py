"""Read the late panel only after verifying all frozen predictions."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from oaf import score
from oaf.uncertainty import components, ci
from . import freeze
from .search import OUT


def join(name,y,u):
    f=freeze.read(name+"_predictions")
    f["panel"]=name
    f["period"]=np.where(f.t0<1767225600000,"early","recent") if name=="history" else "late"
    for table in (y,u):
        if not table.id.is_unique or set(table.id)!=set(f.id):
            raise ValueError("Prediction and verification IDs differ")
        f=f.merge(table,on="id",validate="one_to_one")
    return f.rename(columns={"p3":"usgs3","p4":"usgs4"})


def estimates(f,panel):
    y=f[["y3","y4"]].to_numpy(int)
    u=score.pair(f,"usgs")
    groups=components(f)
    ref,ref_b=score.scores(u,y)
    base=score.scores(score.pair(f,"climbed"),y)[0]
    for name in freeze.NAMES:
        p=score.pair(f,name)
        lp,b=score.scores(p,y)
        for label,mask in (("all",np.ones(len(f),bool)),("active",f.n3.to_numpy()>0)):
            g=groups[mask]
            for i,target in enumerate(("joint","M3","M4")):
                d=(lp-ref)[mask,i]
                d0=(lp-base)[mask,i]
                lo,hi=ci(d,g)
                hits=y[mask,1]==1
                yield dict(panel=panel,stratum=label,model=name,target=target,n=len(d),
                           groups=len(np.unique(g)),hits3=y[mask,0].sum(),hits4=hits.sum(),
                           gain=np.exp(d.mean()),lo=lo,hi=hi,nats=d.sum(),
                           ceiling=np.exp(-ref[mask,i].mean()),vs_start=np.exp(d0.mean()),
                           brier=b[mask,i].mean(),usgs_brier=ref_b[mask,i].mean(),
                           expected4=p[mask,1].sum(),usgs_expected4=u[mask,1].sum(),
                           m4_hit_nats=d[hits].sum(),other_nats=d[~hits].sum())


def evaluate(folder=None):
    freeze.verify()
    if folder:
        from .panels import verify_late
        y,u=verify_late(folder)
        y.to_csv(OUT/"late_labels.csv",index=False)
        u.to_csv(OUT/"late_controls.csv",index=False)
    h=join("history",score.read("labels"),score.read("controls"))
    l=join("late",freeze.read("late_labels"),freeze.read("late_controls"))
    pd.concat([h,l],ignore_index=True).to_csv(OUT/"paired.csv",index=False)
    panels=dict(history=h,early=h[h.period=="early"],recent=h[h.period=="recent"],late=l)
    totals=pd.DataFrame([r for name,frame in panels.items() for r in estimates(frame,name)])
    totals.to_csv(OUT/"scores.csv",index=False)
    print(totals.query("stratum=='active' and target!='M3'")[
        ["panel","model","target","n","hits4","gain","lo","hi","ceiling","vs_start",
         "expected4","usgs_expected4"]].round(4).to_string(index=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--data",type=Path)
    evaluate(parser.parse_args().data)
