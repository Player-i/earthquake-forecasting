"""Metadata-only selection of reserved USGS forecast windows."""
from pathlib import Path
import sys

import pandas as pd

from forecast_v523.cohort import DAY
from forecast_v523.labels import angle, checked
from forecast_v526.analyze import pinned
from forecast_v536.cohort import prior, ROOT
from forecast_v539.cohort import FIELDS, PINS

HISTORY = {**PINS,
    39:"622524dbf5e4f7a02705822b2ab0622638d302cdb06b2262df1ce5cdfc383ce5",
    40:"3a9d9e474e3e88c62bf6eb98b5859c001bc61710de8804fe25485952520a96ac",
    41:"d7e83305fe19d754ebb73f0fc4f36ab5791faabb59ebfa4ed97c2bc7738e65dd"}
SLOTS = {35:"1 Week",70:"1 Month",112:"1 Month"}
GEO = ["reg_lat","reg_lon","reg_radius"]


def disjoint(r, previous):
    x = previous[(previous.t0 < r.t1) & (r.t0 < previous.t1)]
    separation = angle(r.reg_lat,r.reg_lon,x.reg_lat,x.reg_lon)*111.12
    return not (separation <= r.reg_radius+x.reg_radius).any()


def panels(data):
    versions = pd.read_csv(checked(data,"versions_qc.csv.gz"), low_memory=False,
                           float_precision="round_trip")
    w = pd.read_csv(checked(data,"scored.csv.gz"),
                    usecols=["vid","kind","above_main","mag","label","t0","t1"])
    w = w[(w.kind=="issued") & ~w.above_main & (w.mag==3)]
    old = prior()
    previous = pd.concat([old]+[pinned(ROOT/f"v5.{v}/manifest.csv",h) for v,h in HISTORY.items()])
    known = previous.merge(versions[["vid"]+GEO],on="vid",validate="one_to_one")
    if len(known)!=len(previous) or known[GEO].isna().any().any():
        raise ValueError("Missing earlier circle")
    cols = GEO+["t0","t1"]
    known = known.assign(t1=known.t0+7*DAY)[cols]
    v = versions[versions.event.isin(old.event) & (versions.source=="us")
                 & versions.has_fd & ~versions.region_filled
                 & (versions.region_class=="['SphRegionCircle']")
                 & (versions.ms_time<versions.cat_end)
                 & (versions.cat_end<=versions.creation_time)
                 & (versions.creation_time<=versions.update_time)]
    for age,label in SLOTS.items():
        d = v[v.creation_time-v.ms_time==age*DAY].merge(w[w.label==label],on="vid",validate="one_to_one")
        origin = pd.to_datetime(d.ms_time,unit="ms")
        end = pd.to_datetime(d.t1,unit="ms")
        durations = [7] if age==35 else [30,31]
        valid = ((d.update_time<d.t0) & ((d.t1-d.t0)/DAY).isin(durations)
                 & (pd.to_datetime(d.t0,unit="ms")>="2024-12-01")
                 & ((end<="2025-12-01") | (origin>="2026-01-01")) & (end<="2026-10-01"))
        picks = d[valid].sort_values(["update_time","vid"]).drop_duplicates("event")
        if picks[GEO].isna().any().any():
            raise ValueError("Missing geometry")
        chosen = picks[picks.vid.isin([r.vid for r in picks.itertuples() if disjoint(r,known)])]
        yield age, chosen[FIELDS+["t1"]].reset_index(drop=True)
        known = pd.concat([known,chosen[cols]],ignore_index=True)


def screen(data,age):
    return next(df for a,df in panels(data) if a==age)


if __name__=="__main__":
    for age, frame in panels(Path(sys.argv[1])):
        print(age,len(frame),((frame.t1-frame.t0)/DAY).value_counts().to_dict(),flush=True)
        frame.to_csv(Path(sys.argv[2])/f"picks{age}.csv",index=False,mode="x")
