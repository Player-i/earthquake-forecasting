"""Freeze original issues for a new 48-hour panel. Never request targets here."""
import json
from pathlib import Path
import sys
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from forecast_v523.cohort import DAY
from forecast_v523.decoder import read
from forecast_v523.download import download
from forecast_v523.fetch import products
from forecast_v523.replay import check
from forecast_v523.fetch import check as index_check
from forecast_v542.cohort import history, metadata, intersects, ROOT, AUTUMN, pinned

DEST = ROOT/"v5.43"
BEGIN = pd.Timestamp("2026-11-12T00:00:00Z").value//10**6
END = pd.Timestamp("2026-12-11T00:00:00Z").value//10**6


def select(work):
    # Reuse the same archived 2026 event list as V5.42, including the same
    # query cutoff. Screen only origins that could produce these releases.
    folder = work/"meta"
    source = json.loads((folder/"2026.json").read_bytes())
    rows = [r for r in source["features"] if BEGIN-3*DAY<=r["properties"]["time"]<END-DAY]
    check(len(rows)==12 and len({r["id"] for r in rows})==12,"source population changed")

    def one(event):
        group = products(event,folder)
        origin = json.loads((folder/(event+".json")).read_bytes())["properties"]["time"]
        hits = [p for p in group if p["source"]=="us" and p["type"]=="oaf"
                and p["status"]=="UPDATE" and abs(int(p["updateTime"])-origin-2*DAY)<=DAY//24]
        if not hits:
            return dict(event=event,status="no_issue")
        p = min(hits,key=lambda x:int(x["updateTime"]))
        t = str(p["updateTime"])
        out = index_check(dict(event=event,vid=event+"/"+t,code=p["code"],source="us",
                               update_time=t,t0=""),group)
        check(out["status"]=="ok","missing release metadata")
        return out

    with ThreadPoolExecutor(3) as pool:
        return pd.DataFrame(pool.map(one,sorted(r["id"] for r in rows)))


def screen(data, work):
    known, regions = history(data,work)
    m = pinned(ROOT/"v5.42/manifest.csv",
               "1c1c0737ef4a8b9a3c646976ea83bed281a5c13ce64c37260866e84a796468f8")
    prior = pinned(ROOT/"v5.24/manifest.csv", AUTUMN)
    for r in pd.concat([m[m.status=="ok"],prior[prior.status=="ok"]]).itertuples():
        _, _, ids, circle = metadata(r._replace(update_time=int(r.update_time)),work)
        old = json.loads((work/"meta"/(r.event+".json")).read_bytes())
        ids.update(old["properties"]["ids"].strip(",").split(","))
        known.update(ids)
        regions.append(circle)
    out = select(work)
    for r in out.itertuples():
        if r.status!="ok":
            continue
        f,fd,ids,circle = metadata(r,work)
        t = circle[0]
        out.loc[r.Index,"t0"]=str(t)
        meta = json.loads((work/"meta"/(r.event+".json")).read_bytes())
        ids.update(meta["properties"]["ids"].strip(",").split(","))
        origin = fd["mainshock"]["mainshock_time"]
        if not BEGIN<=t<END:
            why="outside"
        elif not int(r.update_time)<=int(r.index_time)<t:
            why="late"
        elif f["creationTime"]-origin!=2*DAY:
            why="wrong_lag"
        elif known.intersection(ids):
            why="duplicate"
        elif any(intersects(circle,b) for b in regions):
            why="overlap"
        else:
            check(origin<fd["results"]["catalog_end_time"]<=f["creationTime"]<=int(r.update_time),
                  "invalid product clock")
            read(fd,f,int(r.update_time))
            known.update(ids)
            why="ok"
        out.loc[r.Index,"status"]=why
    out["index_time"]=out["index_time"].astype("Int64")
    return out.drop(columns=["forecast_url","data_url"])


if __name__=="__main__":
    data,work = map(Path,sys.argv[1:3])
    m = select(work)
    m[m.status=="ok"].to_csv(work/"short.csv",index=False,mode="x")
    download(work/"short.csv",work/"raw",work/"short-hashes.csv")
    final = screen(data,work)
    final.to_csv(work/"short-screen.csv",index=False,mode="x")
    print(final.status.value_counts())
