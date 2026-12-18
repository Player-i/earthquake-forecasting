"""Metadata/issued-input-only fixed autumn week screen. Never queries labels.

Usage from repository root:
PYTHONPATH=$PWD python screen.py DATA WORK OUTPUT
Use WORK outside Git. Same product bytes/hashes required on reproduction.
"""
import csv
import json
from hashlib import sha256
from pathlib import Path
import sys
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
import numpy as np

from forecast_v523.cohort import DAY
from forecast_v523.decoder import read
from forecast_v523.fetch import products, check as index
from forecast_v523.download import fetch
from forecast_v523.replay import read_file
from forecast_v523.labels import checked,angle
from forecast_v551.cohort import PINS,WEEKS,GEO,COLS
from forecast_v526.analyze import pinned

START=int(pd.Timestamp("2026-10-03").value//10**6)  # later than all pre-autumn target weeks
END=int(pd.Timestamp("2026-11-12T08:00:00").value//10**6) # before earliest V5.43 reserve
SEALED_CENTER=(34.5,-118.)
SEALED_RADIUS=600.
SEAL_PATH="results/v5.43/manifest.csv"
AUTUMN_MANIFESTS=("results/v5.24/manifest.csv","results/v5.42/manifest.csv")
WEEK=7*DAY
MIN_LEAD=300000

def geom(fd):
    p=fd["parameters"]
    b=p["aftershock_search_region"]
    if "SphRegionCircle" not in b or not np.isfinite([b["center"]["lat"],b["center"]["lon"],b["radius"],p["min_depth"],p["max_depth"]]).all() or b["radius"]<=0 or p["min_depth"]>p["max_depth"]:
        raise ValueError("unsupported geometry")
    return b["center"]["lat"],b["center"]["lon"],b["radius"],p["min_depth"],p["max_depth"]

def aliases(detail):
    p=detail["properties"]
    return set(p["ids"].strip(",").split(","))|{detail["id"]}

def overlap(a,b):
    return a[0]<b[1] and b[0]<a[1] and (a[2] is None or b[2] is None or
         angle(a[2],a[3],b[2],b[3])*111.12<=a[4]+b[4])

def retrieve(row,raw,kinds):
    """Fetch exact issue pair, or only old technical input for reserve geometry."""
    for kind in kinds:
        want=row["forecast_sha256" if kind=="forecast" else "data_sha256"]
        digest,error=fetch(row,kind,raw)
        if digest!=want or error:
            raise ValueError("unverified "+kind+" "+str(error))
    folder=raw/row["update_time"]
    if len(kinds)==1:
        return read_file(folder/"forecast_data.json",row["data_sha256"])
    return read_file(folder/"forecast.json",row["forecast_sha256"]),read_file(folder/"forecast_data.json",row["data_sha256"])

def run(data,work,out):
    meta,raw=work/"meta",work/"raw"
    meta.mkdir(parents=True,exist_ok=True); raw.mkdir(parents=True,exist_ok=True)
    prev=[pd.read_csv(p,keep_default_na=False) for p in AUTUMN_MANIFESTS]
    prior=pd.concat(prev,ignore_index=True)
    reserved_all=set(pd.read_csv(SEAL_PATH)["event"])
    event_ids=sorted(set(prior.event)-reserved_all)
    failed=[]
    # Alias check all sealed mainshock metadata; never touch their products.
    def detail(e):
        try:
            items=products(e,meta)
            obj=json.loads((meta/(e+".json")).read_bytes())
            return e,(obj,items)
        except (ValueError,OSError,KeyError,TypeError) as exc:
            return e,None
    with ThreadPoolExecutor(8) as pool:
        details=dict(pool.map(detail,sorted(set(event_ids)|reserved_all)))
    if any(details[e] is None for e in reserved_all):
        raise ValueError("sealed aliases not verifiable")
    sealed_ids=set().union(*(aliases(details[e][0]) for e in reserved_all))
    # Include every prior V5.24/42 reservation, not merely scored windows.
    # If exact geometry cannot be authenticated, reserve the whole date range.
    def old(res):
        if res["t0"]=="" or pd.isna(res["t0"]):
            return None
        t=int(float(res["t0"]))
        row={**res,"source":"us","update_time":str(int(float(res["update_time"])))}
        try:
            fd=retrieve(row,raw,["forecast_data"])
            lat,lon,rad,_,_=geom(fd)
            return (t,t+WEEK,lat,lon,rad)
        except (OSError,ValueError,TypeError,KeyError):
            return (t,t+WEEK,None,None,None)
    old_rows=[r for r in prior.to_dict("records") if r["t0"]!="" and not pd.isna(r["t0"]) and int(float(r["t0"]))+WEEK>START]
    unique={r["vid"]:r for r in old_rows}
    with ThreadPoolExecutor(10) as pool:
        occupied=[z for z in pool.map(old,unique.values()) if z is not None]
    # Earlier archive windows end by October 3; assert all end no later than START.
    for v in PINS:
        p=pinned(Path("results")/f"v5.{v}"/"manifest.csv",PINS[v])
        end=p.t0+WEEK if v in WEEKS else p.t1
        if end.max()>START:
            raise ValueError("earlier reservation extends beyond bound")
    for v in (51,53,54):
        if pd.read_csv(Path("results")/f"v5.{v}"/"screen.csv").t1.max()>START:
            raise ValueError("later archived reservation extends beyond bound")
    candidates=[]
    for e in event_ids:
        if details[e] is None:
            failed.append(dict(event=e,status="metadata_unavailable"))
            continue
        obj,items=details[e]
        if aliases(obj)&sealed_ids:
            continue
        origin=int(obj["properties"]["time"])
        # Broad nomination uses current mainshock origin with +/-1d tolerance.
        # Precise age and cell are checked only from original archived issuance.
        for p in items:
            u=p.get("updateTime",0)
            if (p.get("source")=="us" and p.get("status")=="UPDATE" and p.get("type")=="oaf"
                  and u>=origin+13*DAY and u<=END-WEEK and u>=START-DAY
                  and "forecast_data.json" in p["contents"] and "forecast.json" in p["contents"]):
                m=index(dict(event=e,vid=f"{e}/{u}",source="us",code=p["code"],update_time=str(u),t0=""),items)
                if m["status"]=="ok":
                    candidates.append(m)
                else:
                    failed.append(m)
    def possible(m):
        try:
            f,fd=retrieve(m,raw,["forecast","forecast_data"])
            w,=[w for w in f["forecast"] if w["label"]=="1 Week"]
            t=int(w["timeStart"]); end=int(w["timeEnd"]); u=int(m["update_time"]); i=int(m["index_time"])
            cutoff=int(fd["results"]["catalog_end_time"]); orig=int(fd["mainshock"]["mainshock_time"])
            creation=int(f["creationTime"])
            lat,lon,rad,z0,z1=geom(fd)
            ids=aliases(details[m["event"]][0])|set(fd["mainshock"]["mainshock_id_list"])
            keys=[v["magnitude"] for v in w["bins"]]
            if not (START<=t<end<=END and end-t==WEEK and cutoff<=creation<=u<=i<=t-MIN_LEAD and cutoff-orig>=2*WEEK):
                return {**m,"status":"clock_or_exposure"}
            if ids&sealed_ids or 111.12*angle(*SEALED_CENTER,lat,lon)<=SEALED_RADIUS+rad:
                return {**m,"status":"sealed"}
            if keys.count(3)!=1 or keys.count(4)!=1:
                return {**m,"status":"missing_bin"}
            read(fd,f,u)
            return {**m,"status":"eligible","t0":t,"t1":end,"age":(creation-orig)/DAY,
                    "reg_lat":lat,"reg_lon":lon,"reg_radius":rad,"min_depth":z0,"max_depth":z1,
                    "mainshock_aliases":json.dumps(sorted(ids))}
        except (ValueError,KeyError,TypeError,OSError) as exc:
            return {**m,"status":"unverified_input","reason":str(exc)}
    with ThreadPoolExecutor(12) as pool:
        report=list(pool.map(possible,candidates))
    eligible=[m for m in report if m["status"]=="eligible"]
    selected=[]; seen_ids=set()
    # All chronological disjoint weeks, with same-mainshock windows never overlapping.
    own=[]
    for m in sorted(eligible,key=lambda m:(m["t0"],int(m["update_time"]),m["vid"])):
        win=(m["t0"],m["t1"],m["reg_lat"],m["reg_lon"],m["reg_radius"])
        ids=set(json.loads(m["mainshock_aliases"]))
        if any(overlap(win,w) for w in occupied) or any((ids&alias and win[0]<b[1] and b[0]<win[1]) for b,alias in own):
            m["status"]="reserved_overlap"; continue
        selected.append(m); m["status"]="ok"; occupied.append(win); own.append((win,ids))
    keep=["event","vid","source","code","update_time","index_time","forecast_sha256","data_sha256",
          "status","t0","t1","age","reg_lat","reg_lon","reg_radius","min_depth","max_depth","mainshock_aliases"]
    pd.DataFrame(selected,columns=keep).to_csv(out,index=False)
    pd.DataFrame(report+failed).drop(columns=["forecast_url","data_url"],errors="ignore").to_csv(out.with_suffix(".audit.csv"),index=False)
    print(len(event_ids),"mainshocks searched",len(candidates),"candidate products",len(selected),"verified decision windows",len(set(r["event"] for r in selected)),"sequences")
    print(pd.Series([m["status"] for m in report+failed]).value_counts())
    print("sha256",sha256(out.read_bytes()).hexdigest())

if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
