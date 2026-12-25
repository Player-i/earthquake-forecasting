"""Reserve all remaining six-week-spaced monthly products as one transfer."""
from pathlib import Path
import sys

import pandas as pd

from forecast_v523.cohort import DAY
from forecast_v523.labels import checked
from forecast_v526.analyze import pinned
from forecast_v536.cohort import ROOT, prior
from forecast_v539.cohort import FIELDS
from forecast_v544.cohort import HISTORY, GEO, disjoint, panels

AGES = (154,196,238,280,322)


def screen(data):
    v = pd.read_csv(checked(data,"versions_qc.csv.gz"),float_precision="round_trip",low_memory=False)
    w = pd.read_csv(checked(data,"scored.csv.gz"),
                    usecols=["vid","kind","label","mag","above_main","t0","t1"])
    months = w[(w.kind=="issued") & (w.label=="1 Month") & (w.mag==3) & ~w.above_main]
    earlier = pd.concat([prior()]+[pinned(ROOT/f"v5.{k}/manifest.csv",pin)
                                   for k,pin in HISTORY.items()])
    earlier["t1"] = earlier.t0 + 7*DAY
    known = pd.concat([earlier]+[p for age,p in panels(data)])
    extents = known.merge(v[["vid"]+GEO],on="vid",validate="one_to_one")
    if len(extents)!=len(known) or extents[GEO].isna().any().any():
        raise ValueError("Unverified past coverage")
    d = v.merge(months,on="vid",validate="one_to_one")
    lag = (d.creation_time-d.ms_time)/DAY
    origin = pd.to_datetime(d.ms_time,unit="ms")
    end = pd.to_datetime(d.t1,unit="ms")
    keep = (d.event.isin(prior().event) & (d.source=="us") & d.has_fd & ~d.region_filled
            & (d.region_class=="['SphRegionCircle']") & (d.ms_time<d.cat_end)
            & (d.cat_end<=d.creation_time) & (d.creation_time<=d.update_time)
            & (d.update_time<d.t0) & ((d.t1-d.t0)/DAY).isin([30,31]) & lag.isin(AGES)
            & ((end<="2025-12-01") | (origin>="2026-01-01")) & (end<="2026-10-01"))
    picks = d[keep].copy()
    picks["age"] = lag[keep].astype(int)
    picks = picks.sort_values(["update_time","vid"]).drop_duplicates(["event","age"])
    if picks[GEO].isna().any().any():
        raise ValueError("Missing geometry")
    ids = [r.vid for r in picks.itertuples() if disjoint(r,extents)]
    return picks.loc[picks.vid.isin(ids),FIELDS+["t1","age"]].reset_index(drop=True)


if __name__=="__main__":
    df = screen(Path(sys.argv[1]))
    print(len(df),df.event.nunique(),df.age.value_counts(),flush=True)
    df.to_csv(sys.argv[2],index=False,mode="x")
