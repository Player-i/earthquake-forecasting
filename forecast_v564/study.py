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
from forecast_v523.fetch import API, check as index_product
from forecast_v523.labels import angle
from forecast_v523.replay import check, read_file
from forecast_v524.verify import iso
from forecast_v531.cohort import aliases
from forecast_v536.replay import source
from forecast_v547.replay import summarize
from forecast_v563.study import prepare, predict, report
from forecast_v555.cohort import geom, overlap
from forecast_v555.study import scalar_count

from .cohort import FIELDS, screen


DEST=Path(__file__).resolve().parents[1]/"results/v5.64"
PIN="0858ae6c89c33b8fd5605a45365dc038018a91bc83906c15e80ddfabecb335d9"
MONTH=30*DAY


def lock(data,work,autumn_raw):
    rows=screen(data,autumn_raw)
    # Pinned CSV is authoritative; require exact regeneration.
    check(sha256(rows.to_csv(index=False).encode()).hexdigest()==
          sha256((DEST/"screen.csv").read_bytes()).hexdigest()==PIN,"screen changed")
    rows=rows.reset_index(drop=True)
    check(len(rows)==9 and rows.event.is_unique and not rows.new_mainshock.any() and
          (rows.t1-rows.t0==MONTH).all(),"changed assessment")
    idx=pd.read_csv(work/"idx64.csv",keep_default_na=False)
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
        # Full ComCat response has a volatile generation clock.
        m.loc[r.Index,"index_record_sha256"]=sha256(json.dumps(
            original, sort_keys=True, separators=(",",":")).encode()).hexdigest()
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

    return m


def validate_payload(payload,row):
    meta=payload["metadata"]
    check(meta["status"]==200 and meta["count"]==len(payload["features"])<20000 and
          meta["generated"]>=row.t1+28*DAY,"incomplete or immature direct query")


def fingerprint(payload,row):
    """Hash substantive target data, independent of response timestamps and order."""
    validate_payload(payload,row)
    records = sorted((f["id"],f["properties"]["type"],f["properties"]["time"],
                      f["properties"]["mag"],f["geometry"]["coordinates"])
                     for f in payload["features"])
    return sha256(json.dumps([row.vid,records],allow_nan=False,
                             separators=(",",":")).encode()).hexdigest()


def collect(m,work):
    def get(row):
        folder=work/"targets"/str(row.update_time)
        folder.mkdir(exist_ok=True,parents=True)
        path=folder/(row.event+".targets")
        if not path.exists():
            query=urlencode(dict(format="geojson",starttime=iso(row.t0),endtime=iso(row.t1),
                                latitude=round(row.reg_lat,6),longitude=round(row.reg_lon,6),
                                maxradiuskm=round(1.02*row.reg_radius+2,3),minmagnitude=2.95,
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



def run():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("data","work"):
        p.add_argument(key,type=Path)
    p.add_argument("action",choices=["lock","collect","write","verify"])
    a=p.parse_args()
    m=lock(a.data,a.work,a.work/"raw")
    frame,keys=predict(m,a.work/"raw")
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
    interior=frame[~frame.event.isin(["us7000tgb6","us7000te4b"])].reset_index(drop=True)
    check(len(interior)==7,"changed sensitivity panel")
    table=pd.DataFrame(summarize(interior,keys)).assign(panel="interior")
    path=DEST/"sensitivity.csv"
    if a.action=="write":
        table.to_csv(path,index=False,mode="x")
    pd.testing.assert_frame_equal(table,pd.read_csv(path),atol=1e-10,rtol=1e-10)


if __name__=="__main__":
    run()
