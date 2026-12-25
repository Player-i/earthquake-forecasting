"""Outcome-blind daily cohort screen with fixed old target reservations."""
import sys
import json
from pathlib import Path

import numpy as np
import pandas as pd

from forecast_v523.cohort import DAY
from forecast_v523.labels import checked, angle
from forecast_v526.analyze import ROOT, pinned
from forecast_v539.cohort import FIELDS
from forecast_v544.cohort import HISTORY, GEO, disjoint
from forecast_v550.cohort import EVENT

PINS = {
    23: "9e7349cb882d7b24610ccffb59c59c136ceb107ace7a1495975864c97b4c0d60",
    **HISTORY,
    44: "e672ea84cb8b09752a9519f98bb00977d60bbff40497b88fe7c08e8a70079e44",
    45: "0d4bf1ed36f6485808a3930dc39f2a0de4ffbe30baf6ece05e64d406443c3bb2",
    46: "494bc44737ae8cb3eee77ca813bdd7145ba1ad0721f893f1af7f86ce72c44f4f",
    47: "4b12de4870e2fd235f71afd2fadc9131c26c9b78abb516a0ff047a30a007e6f9",
    48: "e74c84fabed7c821bdb4e3ab3a0cd39e4251c67f5db0793f460a572ba6c99702",
    49: "d02423a8af7ee9f0c37281dff2bbe4cdf583ee6561df045d6d194c481ee5e0a8",
}
WEEKS = {23,31,36,38,39,40,41,44,49}
META = ["vid","event","source","code","update_time","creation_time","ms_time","cat_end",
        "has_fd","region_filled","region_class","model_name","all_ids","ms_ids","ms_id"]+GEO
COLS = ["t0","t1"]+GEO

def screen(data):
    """Earliest nonoverlapping one-day issue per sequence with >=2d history.
    
    Exclude all ETAS sequences to keep their metadata population reserved.
    Never read archived probabilities/counts/completeness/labels.
    """
    versions = pd.read_csv(checked(data,"versions_qc.csv.gz"),usecols=META,
                           low_memory=False,float_precision="round_trip")
    w = pd.read_csv(checked(data,"scored.csv.gz"),
                    usecols=["vid","kind","label","mag","above_main","t0","t1"])
    rows = w[(w.kind=="issued") & (w.label=="1 Day") & ~w.above_main & w.mag.isin([3,4])]
    if rows.duplicated(["vid","mag"]).any():
        raise ValueError("Duplicate issued bin")
    k = ["vid","t0","t1"]
    d = versions.merge(rows[rows.mag==3][k].merge(rows[rows.mag==4][k],on=k,validate="one_to_one"),
                       on="vid",validate="one_to_one")
    past = []
    for release, digest in PINS.items():
        # All reserved prior windows, including metadata exclusions.
        p = pinned(ROOT/f"v5.{release}/manifest.csv",digest)
        if release in WEEKS:
            p["t1"] = p.t0+7*DAY
        past.append(p[k])
    extents = pd.concat(past,ignore_index=True).merge(versions[["vid"]+GEO], on="vid",
                                                     validate="many_to_one")
    if extents[GEO].isna().any().any():
        raise ValueError("Missing historical geometry")
    age = (d.creation_time-d.ms_time)/DAY
    origin = pd.to_datetime(d.ms_time,unit="ms")
    start = pd.to_datetime(d.t0,unit="ms")
    end = pd.to_datetime(d.t1,unit="ms")
    # 600-km cap conservatively contains sealed SCEDC rectangle
    # (32..37 N, -122..-114 E) plus its immediate vicinity. Exclude
    # any possible intersection for 2026. Future/Dec embargoes stay shut.
    separate_scedc = (end<="2026-01-01") | (111.12*angle(34.5,-118,d.reg_lat,d.reg_lon)>600+d.reg_radius)
    etas_events = set(versions.loc[versions.model_name.str.startswith("Epidemic",na=False),"event"])
    valid = ((d.source=="us") & d.has_fd & ~d.region_filled &
             d.model_name.str.startswith("Reasenberg-Jones",na=False) &
             ~d.event.isin(etas_events|{EVENT}) &
             (d.region_class=="['SphRegionCircle']") &
             (d.cat_end-d.ms_time>=2*DAY) & (d.cat_end<=d.creation_time) &
             (d.creation_time<=d.update_time) & (d.update_time<d.t0) &
             (d.t1-d.t0==DAY) & (age%1==0) & age.between(2,28) &
             (start>="2024-12-01") &
             ((end<="2025-12-01") | (origin>="2026-01-01")) &
             (end<="2026-09-23") & separate_scedc)
    picks = d[valid].copy()
    picks["age"]=age[valid].astype(int)
    if picks[GEO].isna().any().any() or not np.isfinite(picks[GEO].to_numpy()).all():
        raise ValueError("Missing geometry")

    def aliases(r):
        ids = {r.event}
        if isinstance(r.ms_id,str):
            ids.add(r.ms_id)
        for field in (r.all_ids,r.ms_ids):
            if isinstance(field,str):
                ids.update(json.loads(field))
        return ids
    seen=set()
    occupied=extents[COLS]
    indices=[]
    for r in picks.sort_values(["t0","update_time","vid"]).itertuples():
        ids=aliases(r)
        if ids.isdisjoint(seen) and disjoint(r,occupied):
            seen.update(ids)
            occupied=pd.concat([occupied,picks.loc[[r.Index],COLS]],ignore_index=True)
            indices.append(r.Index)
    result=picks.loc[indices,FIELDS+["t1","age"]].reset_index(drop=True)
    if not result.vid.is_unique or not result.event.is_unique:
        raise ValueError("Duplicate sequence")
    return result

if __name__=="__main__":
    result=screen(Path(sys.argv[1]))
    print(len(result),result.event.nunique(),result.age.value_counts().sort_index().to_dict(),flush=True)
    result.to_csv(sys.argv[2],index=False,mode="x")
