"""Metadata-only screen for reserved day-63 and later weekly tests.

Read only pinned source metadata and target geometry; never read outcomes
or issued probability columns. The day-63 screen (including 2024–25) is
reserved before screening the later pool. 2026 excludes the entire
Southern California embargo cap and retains only 2026 mainshocks.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from forecast_v551.cohort import PINS,WEEKS,META,GEO,COLS,DAY,ROOT,checked,angle,disjoint,EVENT,FIELDS
from forecast_v526.analyze import pinned

DAY51="3c5928001b94f30662db59ff6d20509aba6ef7746f609637c738c1f9c8967664"


def _aliases(row):
    ids={row.event}
    if isinstance(row.ms_id,str):
        ids.add(row.ms_id)
    for field in row.all_ids,row.ms_ids:
        if isinstance(field,str):
            ids.update(json.loads(field))
    return ids


def _screen_source(data):
    versions=pd.read_csv(checked(data,"versions_qc.csv.gz"),usecols=META,
                         low_memory=False,float_precision="round_trip")
    w=pd.read_csv(checked(data,"scored.csv.gz"),
                  usecols=["vid","kind","label","mag","above_main","t0","t1"])
    rows=w[(w.kind=="issued")&(w.label=="1 Week")&~w.above_main&w.mag.isin([3,4])]
    if rows.duplicated(["vid","mag"]).any():
        raise ValueError("Duplicate issued bins")
    k=["vid","t0","t1"]
    d=versions.merge(rows[rows.mag==3][k].merge(rows[rows.mag==4][k],
                        on=k,validate="one_to_one"),on="vid",validate="one_to_one")
    past=[]
    for release,digest in PINS.items():
        p=pinned(ROOT/f"v5.{release}/manifest.csv",digest)
        if release in WEEKS:
            p["t1"]=p.t0+7*DAY
        past.append(p[k])
    past.append(pinned(ROOT/"v5.51/screen.csv",DAY51)[k])
    extents=pd.concat(past,ignore_index=True).merge(versions[["vid"]+GEO],
                                                   on="vid",validate="many_to_one")
    if not np.isfinite(extents[GEO].to_numpy()).all():
        raise ValueError("Missing historical geometry")
    age=(d.creation_time-d.ms_time)/DAY
    origin=pd.to_datetime(d.ms_time,unit="ms")
    start=pd.to_datetime(d.t0,unit="ms")
    end=pd.to_datetime(d.t1,unit="ms")
    separate=(end<="2026-01-01")|(111.12*angle(34.5,-118,d.reg_lat,d.reg_lon)>600+d.reg_radius)
    etas=set(versions.loc[versions.model_name.str.startswith("Epidemic",na=False),"event"])
    valid=((d.source=="us")&d.has_fd&~d.region_filled&
           d.model_name.str.startswith("Reasenberg-Jones",na=False)&
           ~d.event.isin(etas|{EVENT})&(d.region_class=="['SphRegionCircle']")&
           (d.cat_end-d.ms_time>=14*DAY)&(d.cat_end<=d.creation_time)&
           (d.creation_time<=d.update_time)&(d.update_time<d.t0)&
           (d.t1-d.t0==7*DAY)&(age%1==0)&age.between(63,364)&
           (start>="2024-12-01")&((end<="2025-12-01")|(origin>="2026-01-01"))&
           (end<="2026-09-23")&separate)
    d=d[valid].copy()
    d["age"]=age[valid].astype(int)
    if not np.isfinite(d[GEO].to_numpy()).all():
        raise ValueError("Missing candidate geometry")
    return d,extents[COLS]


def _select(picks,occupied,one_per_event):
    """Greedily reserve in start/update/ID order without spatial overlap."""
    indices=[]
    intervals={}
    for row in picks.sort_values(["t0","update_time","vid"]).itertuples():
        ids=_aliases(row)
        if any(one_per_event or any(row.t0<end and start<row.t1 for start,end in intervals[i])
               for i in ids&set(intervals)):
            continue
        if disjoint(row,occupied):
            occupied=pd.concat([occupied,picks.loc[[row.Index],COLS]],ignore_index=True)
            for i in ids:
                intervals.setdefault(i,[]).append((row.t0,row.t1))
            indices.append(row.Index)
    return picks.loc[indices]


def screen(data):
    d,occupied=_screen_source(data)
    selected=_select(d[d.age==63],occupied,True)
    if not selected.event.is_unique or not selected.vid.is_unique:
        raise ValueError("Repeated day-63 sequence")
    return selected[FIELDS+["t1","age"]].reset_index(drop=True)


def late_screen(data):
    d,occupied=_screen_source(data)
    reserved=_select(d[d.age==63],occupied,True)
    occupied=pd.concat([occupied,reserved[COLS]],ignore_index=True)
    newer=d[(d.age>63)&(d.ms_time>=pd.Timestamp("2026-01-01").value//10**6)]
    selected=_select(newer,occupied,False)
    if not selected.vid.is_unique:
        raise ValueError("Repeated late issue")
    return selected[FIELDS+["t1","age"]].reset_index(drop=True)


if __name__=="__main__":
    select={"day63":screen,"late":late_screen}
    result=select[sys.argv[2]](Path(sys.argv[1]))
    after=result.t0>=(pd.Timestamp("2026-01-01").value//10**6)
    print(len(result),result.event.nunique(),"2026",int(after.sum()),result[after].event.nunique(),
          "ages",result.age.value_counts().sort_index().to_dict(),flush=True)
    result.to_csv(sys.argv[3],index=False,mode="x")
