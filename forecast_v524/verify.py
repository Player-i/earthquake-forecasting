"""Retrieve and pin fresh autumn labels separately from the earlier archive."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output
from urllib.parse import urlencode

import pandas as pd

from forecast_v523 import replay,decoder,labels
from forecast_v523.fetch import API

DEST = replay.DEST.parent/"v5.24"


def iso(ms):
    return datetime.fromtimestamp(ms/1000, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def get_labels(folder, event, t, bounds):
    path = folder / (event+".targets")
    center = bounds["center"]
    query = urlencode(dict(format="geojson", starttime=iso(t), endtime=iso(t+labels.WEEK),
                           latitude=round(center["lat"],6),longitude=round(center["lon"],6),
                           maxradiuskm=round(1.02*bounds["radius"]+2,3),
                           minmagnitude=2.95, eventtype="earthquake", orderby="time-asc"))
    if not path.exists():
        raw = check_output(["curl","-fsSL","--proto","=https","--max-time","45","--retry","2",
                            API+"?"+query])
        payload = json.loads(raw)
        replay.check(payload["metadata"]["status"]==200,"bad query")
        path.write_bytes(raw)
    payload = json.loads(path.read_bytes())
    meta = payload["metadata"]
    replay.check(meta["count"]==len(payload["features"])<20000 and
                 meta["generated"]>=t+5*labels.WEEK,"immature or incomplete")
    return payload, sha256(path.read_bytes()).hexdigest()


def process(folder,r,prior,score):
    tdir = folder/"products"/str(r.update_time)
    f = replay.read_file(tdir/"forecast.json",r.forecast_sha256)
    fd = replay.read_file(tdir/"forecast_data.json",r.data_sha256)
    w, = [v for v in f["forecast"] if v["label"]=="1 Week"]
    t = w["timeStart"]
    params = fd["parameters"]
    main = fd["mainshock"]
    m = dict(event=r.event,vid=r.vid,code=r.code,update_time=r.update_time,
             index_time=r.index_time,t0=t,forecast_sha256=r.forecast_sha256,
             data_sha256=r.data_sha256,labels_sha256="",status="ok")
    if not "2026-10-01"<=iso(t)[:10]<"2026-11-12":
        m["status"]="outside"
    elif r.event in prior:
        m["status"]="duplicate"
    elif not r.update_time<=r.index_time<t:
        m["status"]="late"
    elif f["creationTime"]-main["mainshock_time"]!=2*replay.DAY:
        m["status"]="wrong_lag"
    if m["status"]!="ok":
        return m,[]
    replay.check(fd["results"]["catalog_end_time"]<=f["creationTime"]<=r.update_time and
                 w["timeEnd"]==t+labels.WEEK, "timing mismatch")
    decoder.read(fd,f,r.update_time)
    bounds = params["aftershock_search_region"]
    replay.check("SphRegionCircle" in bounds and bounds["radius"]>0,"unsupported geometry")
    payload, m["labels_sha256"] = get_labels(folder,r.event,t,bounds)
    if not score:
        return m,[]
    lat,lon = bounds["center"]["lat"],bounds["center"]["lon"]
    original = json.loads((folder/(r.event+".json")).read_text())
    excluded = set(original["properties"]["ids"].strip(",").split(","))
    excluded.update(main["mainshock_id_list"])
    excluded.add(r.event)
    mags = []
    seen = set()
    for item in payload["features"]:
        key, props = item["id"], item["properties"]
        replay.check(key not in seen,"duplicate earthquake")
        seen.add(key)
        if key in excluded or props["type"]!="earthquake" or not t<=props["time"]<t+labels.WEEK:
            continue
        x,y,z = item["geometry"]["coordinates"]
        if (params["min_depth"]<=z<=params["max_depth"] and
                111.12*labels.angle(lat,lon,y,x)<=bounds["radius"]):
            mags.append(props["mag"])
    rows = []
    for level in (3,4):
        p, = [v["probability"] for v in w["bins"] if v["magnitude"]==level]
        n, = [v["count"] for v in f["observations"] if v["magnitude"]==level]
        rows.append(dict(vid=r.vid,t0=t,threshold=level,lat=lat,lon=lon,radius=bounds["radius"],
                         p=p,n=n,mcat=f["model"]["parameters"]["Mcat"],
                         d=(fd["results"]["catalog_end_time"]-main["mainshock_time"])/replay.DAY,
                         s=(t-main["mainshock_time"])/replay.DAY,y=int(any(a>=level-.05 for a in mags))))
    return m,rows


def prepare(folder,score):
    prior = set(pd.read_csv(replay.DEST/"manifest.csv").event)
    index = pd.read_csv(folder/"index.csv")
    replay.check(len(index)==19 and index.event.is_unique,"discovery changed")
    with ThreadPoolExecutor(4) as pool:
        pairs = list(pool.map(lambda r:process(folder,r,prior,score),index.itertuples()))
    return pd.DataFrame([r[0] for r in pairs]),pd.DataFrame([v for r in pairs for v in r[1]])


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    args=p.parse_args()
    meta,_=prepare(args.folder,False)
    meta.to_csv(DEST/"manifest.csv",index=False,mode="x")
    print(meta.status.value_counts())
