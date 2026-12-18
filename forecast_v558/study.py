"""Verified monthly releases and fresh, separately hashed direct targets."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from subprocess import check_output
from urllib.parse import urlencode
import argparse
import json

import numpy as np
import pandas as pd

from forecast_v523.cohort import DAY
from forecast_v523.decoder import read
from forecast_v523.fetch import API, check as index_product
from forecast_v523.labels import angle
from forecast_v523.replay import check, read_file
from forecast_v524.verify import iso
from forecast_v531.cohort import aliases
from forecast_v536.replay import source
from forecast_v539.replay import attach, decision
from forecast_v547.replay import summarize
from forecast_v551.verify import prepare, issue
from forecast_v555.cohort import geom, overlap
from forecast_v555.study import scalar_count

from .cohort import FIELDS, screen
from .model import forecast

DEST=Path(__file__).resolve().parents[1]/"results/v5.58"
PIN="0b3b6c504102d07751c50d372d440bdaf43df02231d6a2f40b206931161bec0f"
REFS=("usgs","nested","mixture")
MONTH=30*DAY


def lock(data,work,autumn_raw):
    rows=screen(data,autumn_raw)
    # Pinned CSV is authoritative; require exact regeneration.
    check(sha256(rows.to_csv(index=False).encode()).hexdigest()==
          sha256((DEST/"screen.csv").read_bytes()).hexdigest()==PIN,"screen changed")
    rows=rows.reset_index(drop=True)
    check(len(rows)==43 and rows.event.is_unique and not rows.new_mainshock.any() and
          (rows.t1-rows.t0==MONTH).all(),"changed assessment")
    idx=pd.read_csv(work/"idx58.csv",keep_default_na=False)
    m=prepare(rows,idx,work/"raw",data)
    v=source(data)
    sealed=set(pd.read_csv(DEST.parent/"v5.43"/"manifest.csv",usecols=["event"]).event)
    for event in sorted(sealed.copy()):
        detail=json.loads((autumn_raw.parent/"meta"/(event+".json")).read_bytes())
        sealed.update(detail["properties"]["ids"].strip(",").split(","))
        sealed.add(detail["id"])
    occupied=[]
    for r in m.itertuples():
        z=v.loc[r.vid]
        meta=(work/"meta"/(r.event+".json")).read_bytes()
        obj=json.loads(meta)
        items=obj["properties"]["products"]["oaf"]
        original=index_product({k:str(getattr(r,k)) for k in FIELDS},items)
        check(original["status"]=="ok" and int(original["index_time"])==r.index_time and
              original["forecast_sha256"]==r.forecast_sha256 and
              original["data_sha256"]==r.data_sha256,"metadata/index mismatch")
        ids=aliases(z)|set(obj["properties"]["ids"].strip(",").split(","))|{obj["id"],r.event}
        check(not ids&sealed,"current alias intersects sealed mainshock")
        m.loc[r.Index,"metadata_sha256"]=sha256(meta).hexdigest()
        if r.status=="late_index":
            continue
        fd=read_file(work/"raw"/str(r.update_time)/"forecast_data.json",r.data_sha256)
        ids.update(fd["mainshock"]["mainshock_id_list"])
        check(not ids&sealed,"original alias intersects sealed mainshock")
        m.loc[r.Index,"mainshock_aliases"]=json.dumps(sorted(ids),separators=(",",":"))
        check(z.creation_time-z.ms_time==rows.loc[r.Index,"age"]*DAY,"age mismatch")
        lat,lon,rad,min_depth,max_depth=geom(fd)
        np.testing.assert_allclose([lat,lon,rad],rows.loc[r.Index,["reg_lat","reg_lon","reg_radius"]].astype(float),
                                   atol=1e-8,rtol=0)
        cell=(r.t0,r.t1,lat,lon,rad)
        check(not any(ids&prior_ids or overlap(cell,prior_cell)
                      for prior_cell,prior_ids in occupied),"revised alias or overlap")
        occupied.append((cell,ids))
        for key,val in zip(("reg_lat","reg_lon","reg_radius","min_depth","max_depth"),
                           (lat,lon,rad,min_depth,max_depth),strict=True):
            m.loc[r.Index,key]=val
    # All selected rows remain in the lock, but late rows do not score.
    return m


def validate_payload(payload,row):
    meta=payload["metadata"]
    check(meta["status"]==200 and meta["count"]==len(payload["features"])<20000 and
          meta["generated"]>=row.t1+28*DAY,"incomplete or immature direct query")


def collect(m,work):
    def get(row):
        folder=work/"targets"/str(row.update_time)
        folder.mkdir(exist_ok=True,parents=True)
        path=folder/(row.event+".targets")
        if not path.exists():
            query=urlencode(dict(format="geojson",starttime=iso(row.t0),endtime=iso(row.t1),
                                latitude=round(row.reg_lat,6),longitude=round(row.reg_lon,6),
                                maxradiuskm=round(1.02*row.reg_radius+2,3),minmagnitude=2.95,
                                eventtype="earthquake",orderby="time-asc",limit=20000))
            raw=check_output(["curl","-fsSL","--proto","=https","--max-time","45","--retry","2",
                              API+"?"+query])
            validate_payload(json.loads(raw),row)
            path.write_bytes(raw)
        raw=path.read_bytes()
        validate_payload(json.loads(raw),row)
        return dict(vid=row.vid,response_sha256=sha256(raw).hexdigest())
    with ThreadPoolExecutor(5) as pool:
        result=list(pool.map(get,m.itertuples()))
    pd.DataFrame(result).to_csv(DEST/"responses.csv",index=False,mode="x")


def outcomes(payload,row):
    validate_payload(payload,row)
    excluded=set(json.loads(row.mainshock_aliases))
    seen=set()
    mags=[]
    for event in payload["features"]:
        key,p=event["id"],event["properties"]
        check(key and key not in seen,"duplicate event")
        seen.add(key)
        if key in excluded or p["type"]!="earthquake" or not row.t0<=p["time"]<row.t1:
            continue
        x,y,z=event["geometry"]["coordinates"]
        check(np.isfinite([x,y,z,p["mag"]]).all(),"invalid event")
        if row.min_depth<=z<=row.max_depth and 111.12*angle(row.reg_lat,row.reg_lon,y,x)<=row.reg_radius:
            mags.append(p["mag"])
    result=tuple(int(any(x>=cut for x in mags)) for cut in (2.95,3.95))
    check(result==scalar_count(payload,row,excluded),"independent recount disagreement")
    return result


def predict(row,raw):
    f=read_file(raw/str(row.update_time)/"forecast.json",row.forecast_sha256)
    fd=read_file(raw/str(row.update_time)/"forecast_data.json",row.data_sha256)
    origin=fd["mainshock"]["mainshock_time"]
    events=[x for x in read(fd,f,row.update_time) if x.time>=origin+3 and x.mag>=2.95]
    marked4=np.array([x.mag>=3.95 for x in events],dtype=bool)
    times=np.array([(x.time-origin)/DAY for x in events])
    def pred(*args):
        np.testing.assert_array_equal(times,args[0])
        return forecast(*args,marked4)
    return issue(row,raw,pred)


def replay(m,work,action):
    pins=pd.read_csv(DEST/"responses.csv").set_index("vid",verify_integrity=True)
    check(set(pins.index)==set(m.vid),"missing direct targets")
    pairs=[predict(row,work/"raw") for row in m.itertuples()]
    frame=attach(pd.DataFrame([row for row,_ in pairs]),[p for _,p in pairs])
    check(frame.vid.equals(m.vid),"issue order")
    result=[]
    for r in m.itertuples():
        path=work/"targets"/str(r.update_time)/(r.event+".targets")
        payload=read_file(path,pins.loc[r.vid,"response_sha256"])
        result.append(outcomes(payload,r))
    frame[["y3","y4"]]=np.asarray(result)
    rows=list(summarize(frame[m.status=="ok"].reset_index(drop=True),pairs[0][1]))
    for row in summarize(frame,pairs[0][1]):
        row["panel"]="prestart"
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
    print(table.query("panel=='all' and target=='joint' and (model=='candidate' or reference=='usgs')")[
        ["model","reference","decisions","groups","m3_hits","m4_hits","gain","low","high",
         "adjusted_low","active_nats","quiet_nats","ceiling"]].to_string(index=False))


def run():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("data","work","autumn_raw"):
        p.add_argument(key,type=Path)
    p.add_argument("action",choices=["lock","collect","write","verify"])
    a=p.parse_args()
    m=lock(a.data,a.work,a.autumn_raw)
    if a.action=="lock":
        m.to_csv(DEST/"manifest.csv",index=False,mode="x")
        print(m.status.value_counts())
        return
    pd.testing.assert_frame_equal(m,pd.read_csv(DEST/"manifest.csv",float_precision="round_trip"))
    good=m[m.status!="late_index"].reset_index(drop=True)
    if a.action=="collect":
        collect(good,a.work)
    else:
        replay(good,a.work,a.action)


if __name__=="__main__":
    run()
