"""V5.65 independent direct OAF discovery for short-history monthly tests.

Metadata-only screen. A positive clock match still requires authentication
of both release files, original geometry and disjoint verification cells.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import pandas as pd
from forecast_v523.fetch import API, check
from forecast_v531.cohort import aliases
from forecast_v551.cohort import DAY, META, angle, checked
from forecast_v561.cohort import cached_products, ms, request
from forecast_v561.modern import ROOT, reservations

NEW_PINS = {
    "v5.63/screen.csv":"a4eed1291eaa8ccaa394a17a3e2ac483c0b222ab9b95615905f62e8e538ae1ac",
    "v5.64/screen.csv":"0858ae6c89c33b8fd5605a45365dc038018a91bc83906c15e80ddfabecb335d9",
    "v5.63/manifest.csv":"2c2517f6e577f9c97b183ff3e4195910ed29b65f3e44f9a36921338b01b7a927",
    "v5.64/manifest.csv":"03fdd66ef898a0cee72140deec989043b2493fee784a0bb0a9beb517f4cd3ece",
}
DISCOVERY = (("2024-12-01","2025-12-01"), ("2026-01-01","2026-10-24"))
END = ms("2026-11-22")
LEAD = 300000


def known_ids(v):
    reserved = reservations()
    for file, pin in NEW_PINS.items():
        path = ROOT / "results" / file
        if sha256(path.read_bytes()).hexdigest()!=pin:
            raise ValueError(f"Reservation drift {file}")
        f = pd.read_csv(path)
        reserved.update(f.event)
        if "mainshock_aliases" in f:
            for ids in f.mainshock_aliases:
                reserved.update(json.loads(ids))
    groups = [aliases(r) for r in v.itertuples()]
    before = -1
    while len(reserved)!=before:
        before = len(reserved)
        for ids in groups:
            if ids & reserved:
                reserved.update(ids)
    return reserved


def ids(feature):
    return {feature["id"]} | (set(feature["properties"]["ids"].strip(",").split(","))-{""})


def discover(work, retrieve):
    features, survey = [], []
    for start,end in DISCOVERY:
        url = f"{API}?format=geojson&producttype=oaf&starttime={start}&endtime={end}"
        path = work/(start+".json")
        obj = request(url,path) if retrieve else json.loads(path.read_bytes())
        batch = [f for f in obj["features"] if ms(start)<=f["properties"]["time"]<ms(end)]
        if obj["metadata"]["count"]!=len(obj["features"]) or len(obj["features"])>=20000:
            raise ValueError("Invalid discovery count")
        features.extend(batch)
        survey.append(dict(url=url, count=len(batch), sha256=sha256(path.read_bytes()).hexdigest()))
    if len({f["id"] for f in features})!=len(features):
        raise ValueError("Repeated discovery ID")
    return features,survey


def clock(index):
    return ((ms("2024-12-01")<=index<=ms("2025-12-01")-30*DAY-LEAD)
            or (ms("2026-01-01")<=index<=END-30*DAY-LEAD))


def collect(feature, known, cache, retrieve):
    event = feature["id"]
    if ids(feature) & known:
        return dict(event=event,status="prior"), []
    lon,lat,_ = feature["geometry"]["coordinates"]
    if 111.12*angle(34.5,-118,lat,lon)<=600:
        return dict(event=event,status="protected_origin"), []
    products, obj, digest = cached_products(event, cache, retrieve)
    if ids(obj)&known:
        return dict(event=event,status="reserved_alias"), []
    rows=[]
    for p in products:
        u,i = p.get("updateTime"),p.get("indexTime")
        if (p.get("source")!="us" or p.get("status")!="UPDATE" or
                type(u)!=int or type(i)!=int or i<u or not clock(i)):
            continue
        row = dict(event=event,source="us",code=p["code"],update_time=str(u),vid=f"{event}/{u}",t0="")
        if check(row,products)["status"]=="ok":
            rows.append((event,p["code"],u,i))
    return dict(event=event,status="checked",sha256=digest,products=len(products),pairs=len(rows)),rows


def matched(data, versions, pairs):
    w = pd.read_csv(checked(data,"scored.csv.gz"),
                    usecols=["vid","kind","label","mag","above_main","t0","t1"])
    w = w[(w.kind=="issued")&(w.label=="1 Month")&~w.above_main&w.mag.isin([3,4])]
    keys = ["vid","t0","t1"]
    windows = w[w.mag==3][keys].merge(w[w.mag==4][keys],on=keys,validate="one_to_one")
    p = pd.DataFrame(pairs,columns=["event","code","update_time","index_time"])
    v = versions[versions.source=="us"].copy()
    rows = p.merge(v,on=["event","code","update_time"],how="left",validate="one_to_one")
    missing = rows[rows.vid.isna()][["event","code","update_time","index_time"]].to_dict("records")
    d = rows[rows.vid.notna()].merge(windows,on="vid",validate="one_to_one")
    age = d.cat_end-d.ms_time
    valid = ((age>0)&(age<60*DAY)&d.has_fd.eq(True)&d.region_filled.eq(False)&
             d.model_name.str.startswith("Reasenberg-Jones",na=False)&
             (d.region_class=="['SphRegionCircle']")&(d.cat_end<=d.creation_time)&
             (d.creation_time<=d.update_time)&(d.t1-d.t0==30*DAY)&
             (d.t0>=ms("2024-12-01"))&(d.t1<=END)&
             ((d.t1<=ms("2025-12-01"))|(d.ms_time>=ms("2026-01-01"))))
    q=d[valid].copy()
    q["lead_ms"]=q.t0-q.index_time
    positive=q[q.lead_ms>=LEAD]
    return dict(unmatched_pairs=missing, original_months=len(d),
                short_months=len(q), sequences=q.event.nunique(),
                min_index_lead_ms=int(q.lead_ms.min()) if len(q) else None,
                max_index_lead_ms=int(q.lead_ms.max()) if len(q) else None,
                positive=int((q.lead_ms>0).sum()),
                five_minutes=positive.vid.tolist())


def run(data, work, retrieve=False):
    work.mkdir(exist_ok=True,parents=True)
    cache=work/"meta"
    cache.mkdir(exist_ok=True)
    v=pd.read_csv(checked(data,"versions_qc.csv.gz"), usecols=META,
                  low_memory=False,float_precision="round_trip")
    known=known_ids(v)
    features,survey=discover(work,retrieve)
    with ThreadPoolExecutor(4) as pool:
        rows=list(pool.map(lambda f:collect(f,known,cache,retrieve),features))
    pairs=[pair for _,group in rows for pair in group]
    detail=[r for r,_ in rows if r["status"]!="prior"]
    return dict(discovery=survey,status=dict(Counter(r["status"] for r,_ in rows)),
                direct_pairs=len(pairs),direct_sequences=len({r[0] for r in pairs}),
                candidates=detail, matched=matched(data,v,pairs))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("work",type=Path)
    p.add_argument("--retrieve",action="store_true")
    a=p.parse_args()
    print(json.dumps(run(a.data,a.work,a.retrieve),indent=2,sort_keys=True))
