"""Validate all long-lag products and pair repeated forecast windows by mainshock."""
from hashlib import sha256
import numpy as np
import pandas as pd

from forecast_v523.cohort import DAY
from forecast_v523.decoder import read
from forecast_v523.replay import read_file, check
from forecast_v536.replay import source
from forecast_v539.cohort import FIELDS
from forecast_v544.replay import window
from forecast_v545.verify import groups
from .cohort import screen

PIN = "8d093377c2e4888c0b147425181edaec2684abd7354fd1d17733c38a5401a040"


def connected(frame):
    """Close circle/time overlap and common mainshock links transitively."""
    if frame.event.isna().any():
        raise ValueError("Missing sequence")
    g = groups(frame)
    for positions in frame.groupby("event").indices.values():
        ids = np.unique(g[positions])
        g[np.isin(g,ids)] = ids.min()
    return g


def validate(r,v,raw):
    folder = raw/str(r.update_time)
    f = read_file(folder/"forecast.json",r.forecast_sha256)
    fd = read_file(folder/"forecast_data.json",r.data_sha256)
    origin = fd["mainshock"]["mainshock_time"]
    cutoff = fd["results"]["catalog_end_time"]
    check(origin==v.ms_time and cutoff==v.cat_end and r.event==v.event
          and origin<cutoff<=f["creationTime"]==v.creation_time<=r.update_time<=r.index_time<r.t0
          and f["creationTime"]-origin==r.age*DAY,"wrong release, age or cutoff")
    check(f["model"]["name"]==v.model_name,"changed model")
    read(fd,f,r.update_time)
    p = fd["parameters"]
    circle = p["aftershock_search_region"]
    check("SphRegionCircle" in circle and circle["radius"]>0,"unsupported geometry")
    center = circle["center"]
    np.testing.assert_allclose([center["lat"],center["lon"],circle["radius"],p["min_depth"],p["max_depth"]],
                               [v.reg_lat,v.reg_lon,v.reg_radius,v.min_depth,v.max_depth],atol=1e-8,rtol=0)
    window(r,raw,"1 Month")


def lock(data,work):
    picks = screen(data)
    check(sha256(picks.to_csv(index=False).encode()).hexdigest()==PIN,"screen changed")
    meta = pd.read_csv(work/"idx47.csv",keep_default_na=False)
    pd.testing.assert_frame_equal(meta[FIELDS],picks[FIELDS])
    check(meta.status.eq("ok").all(),"missing metadata")
    meta = meta.drop(columns=["forecast_url","data_url"])
    meta[["t1","age"]] = picks[["t1","age"]]
    versions = source(data)
    for r in meta.itertuples():
        if not r.update_time<=r.index_time<r.t0:
            meta.loc[r.Index,"status"]="late_index"
            continue
        validate(r,versions.loc[r.vid],work/"raw")
    return meta
