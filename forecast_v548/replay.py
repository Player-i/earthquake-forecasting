"""Hold out the V5.31 monthly windows for the V5.47 ablation."""
from hashlib import sha256

import numpy as np
import pandas as pd

from forecast_v523.replay import check
from forecast_v536.replay import source
from forecast_v539.cohort import FIELDS
from forecast_v539.replay import attach, decision
from forecast_v544.replay import ROOT, options, save
from forecast_v545.study import issue, verify
from forecast_v547.audit import load
from forecast_v547.model import forecast as mixture
from forecast_v547.panel import validate
from forecast_v547.replay import summarize
from .cohort import screen

DEST = ROOT/"v5.48"
PIN = "723cc9a27bd8b1ded55e38d3505017f703d34b0d8c6e7f01cff25bf948ec0e31"
REFS = ("usgs", "nested", "mixture")


def forecast(*args):
    out = mixture(*args)
    out["mixture"] = out["candidate"]
    out["candidate"] = out.pop("always_local")
    return out


def lock(data, work):
    picks = screen(data)
    check(sha256(picks.to_csv(index=False).encode()).hexdigest()==PIN,"changed cohort")
    meta = pd.read_csv(work/"idx48.csv",keep_default_na=False)
    pd.testing.assert_frame_equal(meta[FIELDS],picks[FIELDS])
    check(meta.status.eq("ok").all(), "missing metadata")
    meta = meta.drop(columns=["forecast_url","data_url"])
    meta[["t1","age"]] = picks[["t1","age"]]
    versions = source(data)
    for r in meta.itertuples():
        if not r.update_time<=r.index_time<r.t0:
            meta.loc[r.Index,"status"] = "late_index"
            continue
        validate(r,versions.loc[r.vid],work/"raw")
    return meta


def panel(frame, keys):
    yield from summarize(frame,keys)
    early = frame[frame.lead>=300].reset_index(drop=True)
    if early.event.nunique()>=2:
        for row in summarize(early,keys):
            row["panel"] = "lead_300s"
            yield row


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
    frame["lead"] = (valid.t0-valid.index_time)/1000
    for i,r in enumerate(valid.astype(str).to_dict("records")):
        alt,_ = load(r,work/"raw")
        values = cases[i][1]
        np.testing.assert_allclose(alt[:3],[values[k] for k in ("mixture","candidate","nested")],
                                   atol=1e-9,rtol=0)
    verify(data,valid,frame)
    table = pd.DataFrame(panel(frame,cases[0][1]))
    print("Three-reference decision", decision(table,REFS))
    # The common writer also prints the legacy two-reference diagnostic.
    save(table,DEST,action)


if __name__=="__main__":
    run()
