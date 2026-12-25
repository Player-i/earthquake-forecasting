"""Verified weekly releases and fresh, separately hashed direct targets."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from subprocess import check_output
from urllib.parse import urlencode
import argparse
import json

import numpy as np
import pandas as pd

from forecast_v523.fetch import API
from forecast_v523.replay import check
from forecast_v524.verify import iso
from forecast_v547.replay import summarize
from forecast_v564.study import validate_payload, fingerprint, outcomes
from forecast_v567.study import lock,report
from .cohort import screen, ROOT

DEST=ROOT/"results/v5.68"
PIN="56f22594e255ef9be1c1c8f093f54ccefc561a776470f5ede275f2f7aba5203a"


def collect(m,work):
    def get(row):
        folder=work/"targets"/str(row.update_time)
        folder.mkdir(exist_ok=True,parents=True)
        path=folder/(row.event+".targets")
        if not path.exists():
            query=urlencode(dict(format="geojson",starttime=iso(row.t0),endtime=iso(row.t1-1000)[:-1]+".999Z",
                                latitude=round(row.reg_lat,6),longitude=round(row.reg_lon,6),
                                maxradiuskm=round(1.005*row.reg_radius+.01,3),minmagnitude=2.95,
                                eventtype="earthquake",orderby="time-asc"))
            raw=check_output(["curl","-fsSL","--proto","=https","--max-time","45","--retry","2",
                              API+"?"+query])
            validate_payload(json.loads(raw),row)
            path.write_bytes(raw)
        raw=path.read_bytes()
        validate_payload(json.loads(raw),row)
        return dict(vid=row.vid,content_sha256=fingerprint(json.loads(raw),row))
    with ThreadPoolExecutor(5) as pool:
        result=list(pool.map(get,m.itertuples()))
    # On independent retrieval, never overwrite the committed ledger.
    path=DEST/"responses.csv"
    if not path.exists():
        pd.DataFrame(result).to_csv(path,index=False,mode="x")
    pd.testing.assert_frame_equal(pd.DataFrame(result),pd.read_csv(path),check_exact=True)


def run():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("data","work"):
        p.add_argument(key,type=Path)
    p.add_argument("action",choices=["lock","collect","write","verify"])
    a=p.parse_args()
    m,frame,keys=lock(a.data,a.work,screen(a.data,a.work/"raw"),DEST,PIN)
    check(len(m)==48 and m.status.eq("ok").all() and ((m.t1%1000==0)&(m.t0%1000==0)).all(),"panel changed")
    if a.action=="lock":
        m.to_csv(DEST/"manifest.csv",index=False,mode="x")
        return
    pd.testing.assert_frame_equal(m,pd.read_csv(DEST/"manifest.csv",float_precision="round_trip"),
                                  check_exact=True)
    if a.action=="collect":
        collect(m,a.work)
        return
    pins=pd.read_csv(DEST/"responses.csv").set_index("vid",verify_integrity=True)
    check(set(pins.index)==set(m.vid),"missing direct targets")
    result=[]
    for r in m.itertuples():
        path=a.work/"targets"/str(r.update_time)/(r.event+".targets")
        payload=json.loads(path.read_bytes())
        check(fingerprint(payload,r)==pins.loc[r.vid,"content_sha256"],"changed target content")
        result.append(outcomes(payload,r))
    frame[["y3","y4"]]=np.asarray(result)
    report(frame,keys,DEST,a.action)
    interior=frame[~frame.event.isin(["us7000rms9","us7000s2bn","us7000tgb6","us7000tesi"])].reset_index(drop=True)
    check(len(interior)==44,"changed sensitivity panel")
    table=pd.DataFrame(summarize(interior,keys)).assign(panel="interior")
    path=DEST/"sensitivity.csv"
    if a.action=="write":
        table.to_csv(path,index=False,mode="x")
    pd.testing.assert_frame_equal(table,pd.read_csv(path),atol=1e-10,rtol=1e-10)


if __name__=="__main__":
    run()
