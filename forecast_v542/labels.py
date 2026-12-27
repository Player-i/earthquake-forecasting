"""Pin direct autumn FDSN responses before inspecting or scoring outcomes."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from forecast_v523.labels import angle, WEEK
from forecast_v523.replay import check
from forecast_v524.verify import get_labels
from .cohort import ROOT, metadata

DEST = ROOT/"v5.42"
PIN = "1c1c0737ef4a8b9a3c646976ea83bed281a5c13ce64c37260866e84a796468f8"


def issues():
    path = DEST/"manifest.csv"
    check(sha256(path.read_bytes()).hexdigest()==PIN,"manifest changed")
    df = pd.read_csv(path, keep_default_na=False)
    df = df[df.status=="ok"].copy()
    for key in ("t0","index_time","update_time"):
        df[key] = df[key].astype("int64")
    check(df.vid.is_unique and len(df)==10,"missing original issues")
    return df


def collect(work):
    def digest(r):
        _, fd, _, circle = metadata(r, work)
        check(circle[0]==r.t0 and r.update_time<=r.index_time<r.t0,"issue clock")
        bounds = fd["parameters"]["aftershock_search_region"]
        _, pin = get_labels(work, r.event, r.t0, bounds)
        return dict(vid=r.vid, response_sha256=pin,
                    metadata_sha256=sha256((work/"meta"/(r.event+".json")).read_bytes()).hexdigest())

    with ThreadPoolExecutor(3) as pool:
        pins = list(pool.map(digest, issues().itertuples()))
    pd.DataFrame(pins).to_csv(DEST/"responses.csv",index=False,mode="x")


def outcomes(payload, params, circle, excluded):
    t, lat, lon, rad = circle
    meta = payload["metadata"]
    check(meta["status"]==200 and meta["count"]==len(payload["features"])<20000
          and meta["generated"]>=t+5*WEEK,"incomplete response")
    seen = set()
    mags = []
    for event in payload["features"]:
        key, props = event["id"], event["properties"]
        check(key and key not in seen,"duplicate report")
        seen.add(key)
        if key in excluded or props["type"]!="earthquake" or not t<=props["time"]<t+WEEK:
            continue
        x,y,z = event["geometry"]["coordinates"]
        check(np.isfinite([x,y,z,props["mag"]]).all(),"missing value")
        if (params["min_depth"]<=z<=params["max_depth"] and angle(lat,lon,y,x)*111.12<=rad):
            mags.append(props["mag"])
    return tuple(int(any(m>=cut for m in mags)) for cut in (2.95,3.95))


def observation(work,r):
    pins = pd.read_csv(DEST/"responses.csv").set_index("vid",verify_integrity=True).loc[r.vid]
    f, fd, excluded, circle = metadata(r,work)
    meta = (work/"meta"/(r.event+".json")).read_bytes()
    response = (work/(r.event+".targets")).read_bytes()
    check(sha256(meta).hexdigest()==pins.metadata_sha256 and
          sha256(response).hexdigest()==pins.response_sha256, "changed direct observation")
    excluded.update(json.loads(meta)["properties"]["ids"].strip(",").split(","))
    return outcomes(json.loads(response),fd["parameters"],circle,excluded)


if __name__=="__main__":
    collect(Path(sys.argv[1]))
