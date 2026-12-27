"""Bind recipes and issue-only predictions before evaluating the stress panel."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from oaf import score
from oaf.assess import verify as verify_original
from . import model,search
from .search import ROOT,HERE,OUT,digest

NAMES = ("climbed","corrected","selected")


def read(name):
    return pd.read_csv(OUT/(name+".csv"),float_precision="round_trip")


def frame(name):
    if name=="history":
        return score.read("issues").merge(score.read("base"),on="id",validate="one_to_one")
    x=read(name+"_issues").merge(read(name+"_base"),on="id",validate="one_to_one")
    if len(x)!={"late":26,"autumn":11}[name]:
        raise ValueError("Missing external predictions")
    return x


def forecasts(x,path,weights):
    out=x[["id","ms_time","cat_end","index_time","t0","t1","n3","n4","radius",
           "reg_lat","reg_lon","min_depth","max_depth"]].copy()
    out["active"]=x.n3>=1
    ix=np.searchsorted(path.eligible_ms.to_numpy(),x.cat_end.to_numpy(),side="right")-1
    for key in ("eligible_ms","training_n","training_hits"):
        out[key]=path[key].to_numpy()[ix]
    out[["climbed3","climbed4"]]=score.pair(x,"climbed")
    out[["corrected3","corrected4"]]=model.correct(x,path)
    out[["selected3","selected4"]]=search.predict(x,path,weights)
    if not (out.eligible_ms<=out.cat_end).all():
        raise ValueError("Late training decision")
    return out


def freeze():
    verify_original()
    table=read("rounds")
    baselines,rounds,path=search.search(len(table))
    for record,name in ((baselines,"baseline"),(rounds,"rounds"),(path,"parameters")):
        pd.testing.assert_frame_equal(record,read(name),check_exact=True)
    latest=table.iloc[-1]
    if latest.joint>=1.30 and latest.m4>=1.:
        reason="development target"
    elif len(table)>=6 and not table.weight.tail(6).any():
        reason="six consecutive rejections"
    else:
        raise ValueError("Search unfinished")
    seen=set()
    for name in ("history","late","autumn"):
        x=frame(name)
        if not x.id.is_unique or not seen.isdisjoint(x.id):
            raise ValueError("Duplicate mainshock")
        seen.update(x.id)
        out=forecasts(x,path,table.weight)
        alone=np.vstack([search.predict(x.iloc[[i]],path,table.weight) for i in range(len(x))])
        np.testing.assert_allclose(alone,score.pair(out,"selected"),rtol=0,atol=1e-12)
        out.to_csv(OUT/(name+"_predictions.csv"),index=False)
    files = [HERE/"PROTOCOL.md",*sorted(HERE.glob("*.py"))]
    names = ["parameters","rounds","baseline","availability","late_manifest","autumn_manifest"]
    for name in ("late","autumn"):
        names.extend([name+"_issues",name+"_base"])
    names.extend([s+"_predictions" for s in ("history","late","autumn")])
    files.extend(OUT/(f+".csv") for f in names)
    files.extend([OUT/"availability_audit.json",score.OUT/"labels.csv",score.OUT/"lock.json"])
    lock=dict(rounds=len(table),weights=table.weight.tolist(),reason=reason,
              hashes={str(p.relative_to(ROOT)):digest(p) for p in files})
    dest=OUT/"lock.json"
    doc=json.dumps(lock,indent=2)+"\n"
    if dest.exists() and dest.read_text()!=doc:
        raise ValueError("A different freeze exists")
    dest.write_text(doc)
    print(reason,digest(dest))


def verify():
    lock=json.loads((OUT/"lock.json").read_text())
    for name,value in lock["hashes"].items():
        if digest(ROOT/name)!=value:
            raise ValueError("Changed frozen file: "+name)
    if lock["weights"]!=read("rounds").weight.tolist():
        raise ValueError("Changed weights")
    return lock


if __name__=="__main__":
    freeze()
