"""Give each candidate a five-minute release deadline on day 49."""
from hashlib import sha256

import numpy as np
import pandas as pd

from forecast_v523.replay import check
from forecast_v531.cohort import aliases
from forecast_v531.replay import features
from forecast_v536.replay import source, evaluate
from forecast_v538.replay import inputs
from forecast_v539.replay import attach
from forecast_v544.replay import ROOT, options, save, window
from forecast_v545.horizon import controls
from forecast_v547.audit import probabilities
from forecast_v547.model import forecast
from forecast_v547.replay import summarize
from .cohort import screen, FIELDS

DEST = ROOT/"v5.49"
PIN = "d480be0885017a84f0c61e4c61ca450050497de6877f505064702f7e13e593c9"


def deadline(update,index,start):
    if not update <= index < start:
        return "late_index"
    return "ok" if start-index>=300000 else "short_lead"


def lock(data,work):
    picks = screen(data)
    check(sha256(picks.to_csv(index=False).encode()).hexdigest()==PIN,"changed age-49 cohort")
    meta = pd.read_csv(work/"idx49.csv",keep_default_na=False)
    pd.testing.assert_frame_equal(meta[FIELDS],picks[FIELDS])
    check(meta.status.eq("ok").all(), "missing metadata")
    meta = meta.drop(columns=["forecast_url","data_url"])
    meta[["t1","age"]] = picks[["t1","age"]]
    v = source(data)
    seen = set()
    for r in meta.itertuples():
        status = deadline(r.update_time,r.index_time,r.t0)
        meta.loc[r.Index,"status"] = status
        if status=="late_index":
            continue
        version = v.loc[r.vid]
        ids = aliases(version)
        check(seen.isdisjoint(ids) and version.event==r.event,"repeated mainshock")
        seen.update(ids)
        a,b = features(r,version,work/"raw")
        check(a["lag"]==49 and r.t1-r.t0==604800000,"wrong window")
        window(r,work/"raw","1 Week")
    return meta


def predict(r,raw):
    args = (*inputs(r,raw),7)
    out = {**controls(*args),**forecast(*args)}
    direct = probabilities(*args)
    np.testing.assert_allclose(direct,[out[k] for k in ("candidate","always_local","nested")],
                               rtol=0,atol=1e-9)
    return out


def run():
    data,work,action = options()
    meta = lock(data,work)
    path = DEST/"manifest.csv"
    if action=="lock":
        meta.to_csv(path,index=False,mode="x")
        print(meta.status.value_counts())
        return
    pd.testing.assert_frame_equal(meta,pd.read_csv(path,keep_default_na=False))
    valid = meta[meta.status!="late_index"].reset_index(drop=True)
    estimates = [predict(r,work/"raw") for r in valid.itertuples()]
    frame = attach(evaluate(data,work,valid,True),estimates)
    check(frame.vid.equals(valid.vid),"wrong order")
    frame["event"] = valid.event
    frame["t1"] = valid.t1
    keys = list(estimates[0])+["adaptive"]
    primary = frame.loc[valid.status=="ok"].reset_index(drop=True)
    check(len(primary)>1,"insufficient releases")
    rows = list(summarize(primary,keys))
    for row in summarize(frame,keys):
        row["panel"] = "any_prestart"
        rows.append(row)
    save(pd.DataFrame(rows),DEST,action)


if __name__=="__main__":
    run()
