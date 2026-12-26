"""Fresh direct autumn replay. Pin responses before scoring and keep them external."""
import json
import math
from hashlib import sha256
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from forecast_v523.cohort import DAY
from forecast_v523.decoder import read
from forecast_v523.labels import angle
from forecast_v523.replay import read_file,check
from forecast_v524.verify import get_labels
from forecast_v539.replay import attach,decision
from forecast_v542.labels import outcomes
from forecast_v544.replay import options
from forecast_v547.replay import summarize
from forecast_v551.verify import issue
from .cohort import START,END,MIN_LEAD,geom,overlap,SEALED_CENTER,SEALED_RADIUS
from .model import forecast

DEST=Path(__file__).resolve().parents[1]/"results/v5.55"
PIN="d6ca6ca2aa40a05c8810e980972d4e510c81f37634234bf9c278f76b25eb2054"
REFS=("usgs","nested","mixture")
WEEK=7*DAY


def inputs(row,work):
    folder=work/"raw"/str(row.update_time)
    f=read_file(folder/"forecast.json",row.forecast_sha256)
    fd=read_file(folder/"forecast_data.json",row.data_sha256)
    origin=fd["mainshock"]["mainshock_time"]
    cutoff=fd["results"]["catalog_end_time"]
    check(row.status=="ok" and START<=row.t0<row.t1<=END and row.t1-row.t0==WEEK and
          origin+2*WEEK<=cutoff<=f["creationTime"]<=row.update_time<=row.index_time<=row.t0-MIN_LEAD,
          "unverified chronology")
    np.testing.assert_allclose(geom(fd),[row.reg_lat,row.reg_lon,row.reg_radius,row.min_depth,row.max_depth],
                               rtol=0,atol=1e-8)
    check(angle(*SEALED_CENTER,row.reg_lat,row.reg_lon)*111.12>SEALED_RADIUS+row.reg_radius,
          "sealed region")
    ids=set(json.loads(row.mainshock_aliases))
    check(row.event in ids and set(fd["mainshock"]["mainshock_id_list"]).issubset(ids),"changed aliases")
    events=read(fd,f,row.update_time)
    four=[(x.time-origin)/DAY for x in events if x.time>=origin+3 and x.mag>=3.95]
    return fd,ids,four


def manifest(work):
    p=DEST/"manifest.csv"
    check(sha256(p.read_bytes()).hexdigest()==PIN,"changed autumn cohort")
    m=pd.read_csv(p)
    check(len(m)==15 and m.vid.is_unique and m.event.nunique()==7,"changed population")
    known=[]
    for row in m.itertuples():
        fd,ids,_=inputs(row,work)
        new=(row.t0,row.t1,row.reg_lat,row.reg_lon,row.reg_radius)
        check(not any(overlap(new,b) or (ids&other and new[0]<b[1] and b[0]<new[1])
                      for b,other in known),"target overlap")
        known.append((new,ids))
    return m


def collect(m,work):
    """Keep one separately keyed direct query per issue. No scores here."""
    folder=work/"targets"
    folder.mkdir(exist_ok=True,parents=True)
    def fetch(row):
        fd,_,_=inputs(row,work)
        p=folder/str(row.update_time)
        p.mkdir(exist_ok=True)
        _,digest=get_labels(p,row.event,row.t0,fd["parameters"]["aftershock_search_region"])
        return dict(vid=row.vid,response_sha256=digest)
    with ThreadPoolExecutor(4) as pool:
        rows=list(pool.map(fetch,m.itertuples()))
    pd.DataFrame(rows).to_csv(DEST/"responses.csv",index=False,mode="x")


def scalar_count(payload,row,ids):
    """Independent scalar recount against original circle/depth and clock."""
    seen=set()
    n3=n4=0
    for item in payload["features"]:
        event=item["id"]
        check(event not in seen and event,"ambiguous event")
        seen.add(event)
        props=item["properties"]
        if event in ids or props["type"]!="earthquake" or not row.t0<=props["time"]<row.t1:
            continue
        x,y,z=item["geometry"]["coordinates"]
        m=props["mag"]
        check(np.isfinite([x,y,z,m]).all(),"invalid event")
        lat1,lat2=math.radians(row.reg_lat),math.radians(y)
        hav=math.sin((lat2-lat1)/2)**2+math.cos(lat1)*math.cos(lat2)*math.sin(math.radians(x-row.reg_lon)/2)**2
        dist=2*111.12*math.degrees(math.asin(math.sqrt(min(1.,max(0.,hav)))))
        if dist<=row.reg_radius and row.min_depth<=z<=row.max_depth:
            n3+=m>=2.95
            n4+=m>=3.95
    return int(n3>0),int(n4>0)


def replay(m,work,action):
    pins=pd.read_csv(DEST/"responses.csv").set_index("vid",verify_integrity=True)
    check(set(pins.index)==set(m.vid),"missing response")
    cases=[]
    for row in m.itertuples():
        fd,ids,four=inputs(row,work)
        cases.append(issue(row,work/"raw",lambda *args:forecast(*args,four)))
    frame=attach(pd.DataFrame([row for row,_ in cases]),[p for _,p in cases])
    check(frame.vid.equals(m.vid),"issue order")
    result=[]
    for row in m.itertuples():
        fd,ids,_=inputs(row,work)
        b=work/"targets"/str(row.update_time)/(row.event+".targets")
        payload=read_file(b,pins.loc[row.vid,"response_sha256"])
        y=outcomes(payload,fd["parameters"],(row.t0,row.reg_lat,row.reg_lon,row.reg_radius),ids)
        check(y==scalar_count(payload,row,ids),"independent recount disagreement")
        result.append(y)
    frame[["y3","y4"]]=np.asarray(result)
    rows=list(summarize(frame,cases[0][1]))
    # us6000tx38 had pre-autumn released forecasts assessed; all other selected
    # sequences are distinct from the earlier archive, but had V5.24/42 studies.
    sub=frame[frame.event!="us6000tx38"].reset_index(drop=True)
    check(len(sub)==11 and sub.event.nunique()==6,"changed alias subset")
    for row in summarize(sub,cases[0][1]):
        row["panel"]="outside_early_archive"
        rows.append(row)
    table=pd.DataFrame(rows)
    dst=DEST/"summary.csv"
    if action=="write":
        table.to_csv(dst,index=False,mode="x")
    pd.testing.assert_frame_equal(table,pd.read_csv(dst),atol=1e-10,rtol=1e-10)
    passed,_=decision(table,REFS)
    main=table.query("panel=='all' and model=='candidate' and target=='joint'")
    us=main.loc[main.reference=="usgs"].iloc[0]
    print("pass,1.3-point,1.3-confident",passed,us.gain>=1.3,bool(passed and us.adjusted_low>=1.3))
    print(main[["reference","decisions","groups","gain","low","high","adjusted_low","active_nats","quiet_nats","ceiling"]].to_string(index=False))


def run():
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("work",type=Path)
    p.add_argument("action",choices=["check","collect","write","verify"])
    a=p.parse_args()
    m=manifest(a.work)
    if a.action=="check":
        print(len(m),"verified original issues")
    elif a.action=="collect":
        collect(m,a.work)
    else:
        replay(m,a.work,a.action)


if __name__=="__main__":
    run()
