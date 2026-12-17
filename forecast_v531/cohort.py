"""Metadata-only screen for disjoint later issues of archived sequences."""
import json
from pathlib import Path
import sys

import pandas as pd
from forecast_v523 import labels
from forecast_v523.cohort import DAY

ROOT = Path(__file__).resolve().parents[1]


def aliases(row):
    ids = {row.event}
    if isinstance(row.ms_id,str):
        ids.add(row.ms_id)
    for value in (row.ms_ids,row.all_ids):
        if isinstance(value,str):
            ids.update(json.loads(value))
    return ids


def candidates(folder):
    v = pd.read_csv(labels.checked(folder,"versions_qc.csv.gz"),low_memory=False)
    w = pd.read_csv(labels.checked(folder,"scored.csv.gz"),usecols=[
        "vid","kind","label","mag","above_main","t0","t1"])
    w = w[(w.kind=="issued") & (w.label=="1 Week") & (w.mag==3) & ~w.above_main]
    d = v.merge(w,on="vid",validate="one_to_one")
    prior = set()
    for version in ("23","24"):
        prior.update(pd.read_csv(ROOT/f"results/v5.{version}/manifest.csv").event)
    prior.update(d.loc[pd.to_datetime(d.ms_time,unit="ms").dt.strftime("%Y-%m")=="2025-12","event"])
    for row in d[d.event.isin(prior)].itertuples():
        prior.update(aliases(row))
    start = pd.to_datetime(d.t0,unit="ms")
    lag = d.creation_time-d.ms_time
    keep = ((d.source=="us") & d.has_fd & ~d.region_filled &
            (d.region_class=="['SphRegionCircle']") &
            (start>="2024-12-01") & (start<"2026-10-01") &
            ((start<"2025-11-24") | (start>="2026-01-01")) &
            (d.t1-d.t0==7*DAY) & (d.update_time<d.t0) &
            (d.cat_end<=d.creation_time) & (d.creation_time<=d.update_time) &
            (lag>7*DAY) & (lag<=180*DAY) & ~d.event.isin(prior))
    picked = d[keep].sort_values(["update_time","vid"]).drop_duplicates("event")
    result = []
    for r in picked.itertuples():
        ids = aliases(r)
        if ids.isdisjoint(prior):
            result.append(r.vid)
            prior.update(ids)
    return picked.loc[picked.vid.isin(result), ["event","vid","source","code","update_time","t0"]]


if __name__ == "__main__":
    candidates(Path(sys.argv[1])).to_csv(sys.argv[2],index=False,mode="x")
