"""Direct ComCat recount for V5.31 with all published versions kept fixed."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np
import pandas as pd

from forecast_v523 import labels
from forecast_v523.replay import read_file, check
from forecast_v524.verify import get_labels
from forecast_v529.model import prepare
from forecast_v530.joint import categories, scores
from forecast_v531 import replay
from forecast_v531.score import summarize

DEST = replay.DEST.parent/"v5.32"


def retrieve(cache):
    meta = pd.read_csv(replay.DEST/"manifest.csv")
    check(len(meta)==26 and meta.status.eq("ok").all(),"V5.31 release change")
    def get(r):
        fd = read_file(cache/"products"/str(r.update_time)/"forecast_data.json",r.data_sha256)
        bounds = fd["parameters"]["aftershock_search_region"]
        payload,digest = get_labels(cache,r.event,r.t0,bounds)
        return dict(vid=r.vid,sha256=digest), (r.event,payload,fd)
    with ThreadPoolExecutor(4) as pool:
        items = list(pool.map(get,meta.itertuples()))
    return pd.DataFrame([x for x,_ in items]),dict(zip(meta.vid,[y for _,y in items],strict=True))


def recount(payload, fd, start, exclude):
    params = fd["parameters"]
    bounds = params["aftershock_search_region"]
    center = bounds["center"]
    seen = set()
    found = {}
    for f in payload["features"]:
        key, p = f["id"],f["properties"]
        check(key and key not in seen,"duplicate ID")
        seen.add(key)
        if p["type"]!="earthquake" or not start<=p["time"]<start+labels.WEEK:
            continue
        ids = set((p.get("ids") or "").strip(",").split(",")) | {key}
        if not ids.isdisjoint(exclude):
            continue
        x,y,z = f["geometry"]["coordinates"]
        check(np.isfinite([x,y,z,p["mag"]]).all(),"incomplete record")
        if (params["min_depth"]<=z<=params["max_depth"] and p["mag"]>=2.95 and
                labels.angle(center["lat"],center["lon"],y,x)*111.12<=bounds["radius"]):
            found[key] = p["mag"]
    return found


def sensitivity(frame, prior, unique):
    a,b = [frame[frame.threshold==m].reset_index(drop=True) for m in (3,4)]
    y = a.y.to_numpy()+b.y.to_numpy()
    ref = categories(a.p.to_numpy(),b.p.to_numpy())
    mix = categories(((a.p+a.nested)/2).to_numpy(),((b.p+b.nested)/2).to_numpy())
    delta = scores(mix,y)[0]-scores(ref,y)[0]
    group = a.component.to_numpy()
    drops = [np.exp(delta[group!=g].mean()) for g in np.unique(group)]
    overlap = []
    for r in a.itertuples():
        dist = labels.angle(r.lat,r.lon,prior.reg_lat,prior.reg_lon)*111.12
        overlap.append(((dist<=prior.reg_radius+r.radius) & ((prior.t0-r.t0).abs()<labels.WEEK)).any())
    keep = ~np.asarray(overlap)
    return pd.DataFrame([dict(unique_m3=unique[0], unique_m4=unique[1],
                              decisions=len(a),active=int((y>0).sum()),groups=len(drops),
                              active_nats=delta[y>0].sum(),quiet_nats=delta[y==0].sum(),
                              joint=np.exp(delta.mean()),drop_min=min(drops),drop_max=max(drops),
                              overlap=sum(overlap),without_overlap=np.exp(delta[keep].mean()))])


def run(data,cache,action):
    manifest,inputs = retrieve(cache)
    path = DEST/"manifest.csv"
    if action=="lock":
        DEST.mkdir(parents=True,exist_ok=True)
        manifest.to_csv(path,index=False,mode="x")
        return
    old = pd.read_csv(path)
    check(old.vid.equals(manifest.vid),"cohort mismatch")
    if action!="refresh":
        pd.testing.assert_frame_equal(old,manifest)
    meta,rows,counts = replay.lock(data,cache)
    pd.testing.assert_frame_equal(meta,pd.read_csv(replay.DEST/"manifest.csv"))
    events = {}
    unique3,unique4 = set(),set()
    for r in meta.itertuples():
        event,payload,fd = inputs[r.vid]
        original = json.loads((cache/"meta"/(event+".json")).read_text())
        exclude = set(original["properties"]["ids"].strip(",").split(","))
        exclude.update(fd["mainshock"]["mainshock_id_list"])
        exclude.add(event)
        found = recount(payload,fd,r.t0,exclude)
        unique3.update(found)
        unique4.update(k for k,m in found.items() if m>=3.95)
        events[r.vid] = len(found),sum(m>=3.95 for m in found.values())
    diffs = [k for k in events if counts[k]!=events[k]]
    check(not diffs, f"Changed counts for {diffs}")
    frame = prepare(pd.DataFrame([dict(r,y=int(events[r["vid"]][r["threshold"]-3]>0))
                                  for r in rows]))
    results = summarize(frame)
    pd.testing.assert_frame_equal(results,pd.read_csv(replay.DEST/"summary.csv"),atol=1e-10,rtol=1e-10)
    prior = pd.read_csv(replay.DEST.parent/"v5.23/manifest.csv")
    prior = prior[pd.to_datetime(prior.t0,unit="ms").dt.strftime("%Y-%m")!="2025-12"]
    locations = pd.read_csv(labels.checked(data,"versions_qc.csv.gz"),
                            usecols=["vid","reg_lat","reg_lon","reg_radius"])
    prior = prior.merge(locations,on="vid",validate="one_to_one")
    check(len(prior)==152,"Missing prior comparisons")
    out = sensitivity(frame,prior,(len(unique3),len(unique4)))
    path = DEST/"summary.csv"
    if action=="write":
        out.to_csv(path,index=False,mode="x")
    pd.testing.assert_frame_equal(out,pd.read_csv(path),atol=1e-10,rtol=1e-10)
    print(out.to_string(index=False))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("cache",type=Path)
    p.add_argument("action",choices=["lock","verify","refresh","write"])
    args = p.parse_args()
    run(args.data,args.cache,args.action)
