"""Replay original products on the direct autumn transfer."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from forecast_v523.cohort import DAY
from forecast_v523.decoder import read
from forecast_v523.replay import check
from forecast_v536.model import forecast as adaptive
from forecast_v538.replay import inputs
from forecast_v539.replay import attach, summarize
from .cohort import metadata
from .labels import DEST, issues, observation


def original(work, r):
    f, fd, _, circle = metadata(r,work)
    t, lat, lon, radius = circle
    origin = fd["mainshock"]["mainshock_time"]
    check(t==r.t0 and r.update_time<=r.index_time<t and f["creationTime"]-origin==10*DAY,
          "wrong issue or window")
    week, = [w for w in f["forecast"] if w["label"]=="1 Week"]
    p3,p4 = [next(b["probability"] for b in week["bins"] if b["magnitude"]==m) for m in (3,4)]
    check(0<=p4<=p3<=1,"invalid published probabilities")
    rows = [x for x in read(fd,f,r.update_time) if x.time>=origin+3]
    args = inputs(r,work/"raw")
    a3,a4 = adaptive(args[2],args[3],args[4],[(x.time-origin)/DAY for x in rows],
                     [x.mag for x in rows])["adaptive"]
    return dict(vid=r.vid,t0=t,lat=lat,lon=lon,radius=radius,
                usgs3=p3,usgs4=p4,adaptive3=a3,adaptive4=a4),args


def run(work, action, predictor, extra):
    rows = list(issues().itertuples())
    cases = [original(work,r) for r in rows]
    frame = attach(pd.DataFrame([x[0] for x in cases]),[predictor(*x[1]) for x in cases])
    for m in ("3","4"):
        frame["half"+m] = .5*(frame["usgs"+m]+frame["nested"+m])
    frame["y3"],frame["y4"] = zip(*(observation(work,r) for r in rows))
    result = pd.DataFrame(summarize(frame,"autumn",extra))
    # This transfer is a separate diagnostic outside the three reserved tests.
    result = result.drop(columns=["adjusted_low","adjusted_high"])
    path = DEST/"summary.csv"
    if action=="write":
        result.to_csv(path,index=False,mode="x")
    pd.testing.assert_frame_equal(result,pd.read_csv(path),rtol=1e-10,atol=1e-10)
    print(result.query("model=='candidate' and reference in ['usgs','nested']").to_string(index=False))


if __name__=="__main__":
    from .model import forecast
    check(sys.argv[2] in ("verify","write"), "expected verify or write")
    run(Path(sys.argv[1]), sys.argv[2], forecast, ("floor","pulse","previous"))
