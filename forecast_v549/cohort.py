"""Select unused day-49 weeks on the V5.23 sequences."""
import sys
from pathlib import Path

import pandas as pd

from forecast_v523.cohort import DAY
from forecast_v523.labels import checked
from forecast_v526.analyze import pinned
from forecast_v536.cohort import ROOT, prior
from forecast_v539.cohort import FIELDS
from forecast_v544.cohort import HISTORY, GEO, disjoint

RECENT = {
    44: "e672ea84cb8b09752a9519f98bb00977d60bbff40497b88fe7c08e8a70079e44",
    45: "0d4bf1ed36f6485808a3930dc39f2a0de4ffbe30baf6ece05e64d406443c3bb2",
    46: "494bc44737ae8cb3eee77ca813bdd7145ba1ad0721f893f1af7f86ce72c44f4f",
    48: "e74c84fabed7c821bdb4e3ab3a0cd39e4251c67f5db0793f460a572ba6c99702",
    47: "4b12de4870e2fd235f71afd2fadc9131c26c9b78abb516a0ff047a30a007e6f9",
}


def screen(data):
    v = pd.read_csv(checked(data,"versions_qc.csv.gz"),float_precision="round_trip",low_memory=False)
    w = pd.read_csv(checked(data,"scored.csv.gz"),
                    usecols=["vid","kind","label","mag","above_main","t0","t1"])
    weekly = w[(w.kind=="issued") & (w.label=="1 Week") & (w.mag==3) & ~w.above_main]
    manifests = {k:pinned(ROOT/f"v5.{k}/manifest.csv",pin) for k,pin in {**HISTORY,**RECENT}.items()}
    weeks = pd.concat([prior()]+[manifests[k] for k in HISTORY])
    weeks["t1"] = weeks.t0 + 7*DAY
    known = pd.concat([weeks]+[manifests[k] for k in RECENT])
    extents = known.merge(v[["vid"]+GEO],on="vid",validate="one_to_one")
    if len(extents)!=len(known) or extents[GEO].isna().any().any():
        raise ValueError("Unverified past coverage")
    d = v.merge(weekly,on="vid",validate="one_to_one")
    lag = (d.creation_time-d.ms_time)/DAY
    origin = pd.to_datetime(d.ms_time,unit="ms")
    end = pd.to_datetime(d.t1,unit="ms")
    start = pd.to_datetime(d.t0,unit="ms")
    keep = (d.event.isin(prior().event)
            & (d.source=="us") & d.has_fd & ~d.region_filled
            & (d.region_class=="['SphRegionCircle']") & (d.cat_end-d.ms_time>=2*(d.t1-d.t0))
            & (d.cat_end<=d.creation_time) & (d.creation_time<=d.update_time)
            & (d.update_time<d.t0) & (d.t1-d.t0==7*DAY) & (lag==49)
            & (start>="2024-12-01") & ((end<="2025-12-01") | (origin>="2026-01-01"))
            & (end<="2026-10-01"))
    picks = d[keep].copy()
    picks["age"] = lag[keep].astype(int)
    picks = picks.sort_values(["update_time","vid"]).drop_duplicates(["event","age"])
    if picks[GEO].isna().any().any():
        raise ValueError("Missing geometry")
    cols = ["t0","t1"]+GEO
    occupied = extents[cols].copy()
    chosen = []
    for r in picks.itertuples():
        if disjoint(r,occupied):
            chosen.append(r.vid)
            occupied = pd.concat([occupied,picks.loc[[r.Index],cols]],ignore_index=True)
    return picks.loc[picks.vid.isin(chosen),FIELDS+["t1","age"]].reset_index(drop=True)


if __name__=="__main__":
    df = screen(Path(sys.argv[1]))
    print(len(df),df.event.nunique(),df.age.value_counts(),flush=True)
    df.to_csv(sys.argv[2],index=False,mode="x")
