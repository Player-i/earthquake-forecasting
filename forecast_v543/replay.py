"""Rebuild pinned inputs, then retrieve mature targets separately from scoring."""
import argparse
from hashlib import sha256
from pathlib import Path
from time import time_ns

import pandas as pd

from forecast_v523.cohort import DAY
from forecast_v523.decoder import read
from forecast_v523.download import download
from forecast_v523.fetch import products
from forecast_v523.replay import check, read_file
from forecast_v524.verify import get_labels
from forecast_v536.model import forecast as adaptive
from forecast_v538.replay import inputs
from forecast_v539.replay import attach, summarize
from forecast_v542.cohort import metadata
from forecast_v542.labels import outcomes
from .cohort import DEST
from .model import forecast

PIN = "53fc07dc11b1ac5b103a38b15a760795694e007e235af8c4322e0c44d3fab327"


def eligible():
    path = DEST/"manifest.csv"
    check(sha256(path.read_bytes()).hexdigest()==PIN,"changed release list")
    df = pd.read_csv(path)
    valid = df[df.status=="ok"].copy()
    check(len(valid)==9 and valid.event.is_unique and (valid.update_time<=valid.index_time).all()
          and (valid.index_time<valid.t0).all(),"incomplete panel")
    return valid


def require_mature(df):
    expected = eligible()
    check(df.equals(expected),"expected entire sealed panel")
    if time_ns()//1_000_000 < int(expected.t0.max())+35*DAY:
        raise ValueError("All labels remain sealed until 2027-01-10 04:00 UTC")


def issue(r,work):
    f,fd,ids,region = metadata(r,work)
    links = DEST/"aliases.csv"
    check(sha256(links.read_bytes()).hexdigest()=="e5d3fe6fe2ff16a42ccc74d58461bf02627fb3ce70a156ad0301c4d77b0d33ad",
          "changed mainshock aliases")
    ids.update(pd.read_csv(links).set_index("vid",verify_integrity=True).loc[r.vid,"aliases"].split("|"))
    origin = fd["mainshock"]["mainshock_time"]
    check(region[0]==r.t0 and f["creationTime"]==origin+2*DAY and
          origin < fd["results"]["catalog_end_time"]<=f["creationTime"]<=r.update_time,
          "inconsistent original clock")
    history = [x for x in read(fd,f,r.update_time) if x.time>=origin+3]
    return f,fd,ids,region,history


def collect(df,work):
    require_mature(df)
    pins = []
    for r in df.itertuples():
        _,fd,_,_,_ = issue(r,work)
        payload,pin = get_labels(work,r.event,r.t0,fd["parameters"]["aftershock_search_region"])
        check(payload["metadata"]["generated"]>=df.t0.max()+35*DAY,"early response")
        folder = work/"aliases"
        folder.mkdir(exist_ok=True)
        products(r.event, folder)
        aliases = (folder/(r.event+".json")).read_bytes()
        pins.append(dict(vid=r.vid,sha256=pin,metadata_sha256=sha256(aliases).hexdigest()))
    pd.DataFrame(pins).to_csv(DEST/"responses.csv",index=False,mode="x")


def score(df,work,write):
    require_mature(df)
    pins = pd.read_csv(DEST/"responses.csv").set_index("vid",verify_integrity=True)
    check(set(pins.index)==set(df.vid),"incomplete response lock")
    records, estimates, observations = [],[],[]
    for r in df.itertuples():
        f,fd,ids,region,history = issue(r,work)
        origin = fd["mainshock"]["mainshock_time"]
        t,lat,lon,radius = region
        week, = [w for w in f["forecast"] if w["label"]=="1 Week"]
        p3,p4 = [next(x["probability"] for x in week["bins"] if x["magnitude"]==m) for m in (3,4)]
        args = inputs(r,work/"raw")
        estimates.append(forecast(*args))
        a,b = adaptive(*args[2:],[(x.time-origin)/DAY for x in history],
                       [x.mag for x in history])["adaptive"]
        records.append(dict(vid=r.vid, t0=t,lat=lat,lon=lon,radius=radius,usgs3=p3,usgs4=p4,
                            adaptive3=a,adaptive4=b))
        response = read_file(work/(r.event+".targets"),pins.loc[r.vid,"sha256"])
        check(response["metadata"]["generated"]>=df.t0.max()+35*DAY,"early response")
        source = read_file(work/"aliases"/(r.event+".json"),pins.loc[r.vid,"metadata_sha256"])
        ids.update(source["properties"]["ids"].strip(",").split(","))
        observations.append(outcomes(response,fd["parameters"],region,ids))
    frame = attach(pd.DataFrame(records),estimates)
    frame["y3"],frame["y4"] = zip(*observations)
    for m in ("3","4"):
        frame["half"+m] = .5*(frame["usgs"+m]+frame["nested"+m])
    result = pd.DataFrame(summarize(frame,"transfer",("previous",)))
    result = result.drop(columns=["adjusted_low","adjusted_high"])
    path = DEST/"summary.csv"
    if write:
        result.to_csv(path,index=False,mode="x")
    pd.testing.assert_frame_equal(result,pd.read_csv(path),rtol=1e-10,atol=1e-10)
    print(result.query("model=='candidate' and target=='joint'").to_string(index=False))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("action", choices=["inputs","check","collect","write","verify"])
    args = parser.parse_args()
    d = eligible()
    if args.action=="inputs":
        args.work.mkdir(exist_ok=True,parents=True)
        download(DEST/"manifest.csv",args.work/"raw",args.work/"digest.csv")
    if args.action in ("inputs","check"):
        for r in d.itertuples():
            issue(r,args.work)
        print("Verified",len(d),"unscored releases")
    elif args.action=="collect":
        collect(d,args.work)
    else:
        score(d,args.work,args.action=="write")
