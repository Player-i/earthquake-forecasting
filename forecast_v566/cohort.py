"""December 2026 original monthly products. Never retrieve verification data."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import pandas as pd

from forecast_v523.decoder import read
from forecast_v523.download import fetch
from forecast_v523.fetch import check as authenticate, products
from forecast_v523.replay import check, read_file
from forecast_v551.cohort import DAY, META, angle, checked
from forecast_v555.cohort import geom, overlap
from forecast_v561.cohort import ms
from forecast_v561.modern import ROOT, discovery, prior_frame
from forecast_v565.screen import ids, known_ids

FIRST, STOP = "2026-10-24", "2026-12-20"
AS_OF = ms(STOP)
START = ms("2026-12-13T04:00")
END = ms("2026-12-18")
LEAD = 300000
HOUR = 3600000


def first(products_, origin):
    rows = [p for p in products_ if p.get("source") == "us"
            and p.get("status") == "UPDATE" and p.get("type") == "oaf"
            and origin + 47*HOUR <= p["updateTime"] <= min(AS_OF, origin + 49*HOUR)]
    if not rows:
        return None
    return min(rows, key=lambda p: (p["updateTime"], p["code"]))


def status(start, end, origin, creation, update, index):
    if start >= END:
        return "protected_v525"
    if start < START:
        return "prior_calendar"
    if end-start != 30*DAY or creation-origin != 2*DAY:
        return "wrong_window_or_lag"
    if not creation <= update <= index <= AS_OF or start-index < LEAD:
        return "late_index"
    return "ok"


def file(row, kind, raw):
    digest, error = fetch(row, kind, raw)
    key = "forecast_sha256" if kind == "forecast" else "data_sha256"
    check(not error and digest == row[key], "unverified original release")
    return read_file(raw/str(row["update_time"])/(kind+".json"), digest)


def examine(f, work, seen):
    e, origin = f["id"], f["properties"]["time"]
    log = dict(event=e, origin=origin, update_time=0, index_time=0, t0=0,
               forecast_sha256="", data_sha256="", status="no_48h_issue_by_cutoff")
    lon, lat, _ = f["geometry"]["coordinates"]
    if 111.12*angle(34.5,-118,lat,lon) <= 600:
        return dict(log, status="protected_origin"), None
    ps = products(e, work/"meta")
    aliases = ids(json.loads((work/"meta"/(e+".json")).read_bytes())) | ids(f)
    if aliases & seen:
        return dict(log, status="prior_alias"), None
    p = first(ps, origin)
    if not p:
        return log, None
    u = p["updateTime"]
    r = authenticate(dict(event=e, vid=f"{e}/{u}", source="us",
                          code=p["code"], update_time=str(u), t0=""), ps)
    check(r["status"] == "ok", "first release unauthenticated")
    issue = file(r, "forecast", work/"raw")
    month, = [b for b in issue["forecast"] if b["label"] == "1 Month"]
    a, b = month["timeStart"], month["timeEnd"]
    i, c = r["index_time"], issue["creationTime"]
    why = status(a,b,origin,c,u,i)
    log.update(update_time=u,index_time=i,t0=a,status=why,
               forecast_sha256=r["forecast_sha256"],data_sha256=r["data_sha256"])
    if why != "ok":
        return log, None
    check(issue["model"]["name"].startswith("Reasenberg-Jones"), "model")
    check(all(sum(x["magnitude"]==k for x in month["bins"])==1 for k in (3,4)), "bins")
    d = file(r, "forecast_data", work/"raw")
    check(origin == d["mainshock"]["mainshock_time"] and
          d["results"]["catalog_start_time"] <= origin+3 and
          d["results"]["catalog_end_time"] == c, "changed release history")
    aliases.update(d["mainshock"]["mainshock_id_list"])
    check(not aliases & seen, "reserved alias")
    lat, lon, radius, low, high = geom(d)
    check(111.12*angle(34.5,-118,lat,lon)>600+radius, "protected circle")
    read(d, issue, u)
    del r["forecast_url"], r["data_url"]
    return log, dict(r,update_time=u,t0=a,t1=b,reg_lat=lat,reg_lon=lon,reg_radius=radius,
                     min_depth=low,max_depth=high,
                     mainshock_aliases=json.dumps(sorted(aliases),separators=(",",":")))


def screen(data, work):
    (work/"meta").mkdir(exist_ok=True,parents=True)
    check(sha256((ROOT/"forecast_v525/PROTOCOL.md").read_bytes()).hexdigest()==
          "9c55a835d0669f63a8e3b451a3accd3e1eea8c154454535b1b3c30976e799021", "V5.25 changed")
    v = pd.read_csv(checked(data,"versions_qc.csv.gz"),usecols=META,low_memory=False)
    seen = known_ids(v)
    prior = prior_frame("results/v5.43/manifest.csv",["event","t0"])
    check(prior.t0.max()+7*DAY == START,"V5.43 calendar drift")
    survey = discovery(work,FIRST,STOP,"discovery.json")
    batch = [f for f in survey if ms(FIRST)<=f["properties"]["time"]<AS_OF]
    for f in batch:
        if ids(f) & seen:
            seen.update(ids(f))
    check(set(prior.event)<=set(f["id"] for f in batch),"missing V5.43 ID in discovery")
    fresh = sorted((f for f in batch if not ids(f)&seen), key=lambda f:f["id"])
    check(len(batch)==25 and len(fresh)==6,"changed discovery")
    with ThreadPoolExecutor(4) as pool:
        pairs = list(pool.map(lambda f:examine(f,work,seen), fresh))
    ledger = pd.DataFrame([r for r,_ in pairs])
    selected = pd.DataFrame([m for _,m in pairs if m is not None])
    check(len(selected)==3,"panel drift")
    selected = selected.sort_values("t0").reset_index(drop=True)
    cells = []
    for row in selected.itertuples():
        aliases = set(json.loads(row.mainshock_aliases))
        cell = (row.t0,row.t1,row.reg_lat,row.reg_lon,row.reg_radius)
        check(not aliases & seen and not any(overlap(cell,q) for q in cells),"dependent decisions")
        seen.update(aliases)
        cells.append(cell)
    check(selected.t1.max()+28*DAY == ms("2027-02-11T02:00"),"changed maturity")
    return ledger, selected


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("data","work","output"):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    ledger,m=screen(a.data,a.work)
    ledger.to_csv(a.output,index=False,mode="x")
    print(ledger.status.value_counts())
