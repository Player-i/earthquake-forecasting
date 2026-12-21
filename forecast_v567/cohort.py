"""Outcome-blind 7-day USGS issues with positive released exposure.

Archival prefilter only. Public index time must also precede t0 by >=300s
before eligibility. Keep the first non-overlapping window per sequence.
"""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from forecast_v551.cohort import (PINS, WEEKS, META, GEO, COLS, DAY, ROOT,
                                   checked, angle, EVENT, FIELDS)
from forecast_v553.cohort import _select, _aliases
from forecast_v558.cohort import SCREEN_PINS, PINS_NEW

AUTUMN_PINS = {**PINS_NEW,
    58: "0b3b6c504102d07751c50d372d440bdaf43df02231d6a2f40b206931161bec0f",
}
K=["vid","t0","t1"]
START = pd.Timestamp("2024-12-01").value//10**6
END = pd.Timestamp("2026-09-23").value//10**6

def metadata(path,digest):
    if sha256(path.read_bytes()).hexdigest()!=digest:
        raise ValueError(f"Changed source {path}")
    return pd.read_csv(path,usecols=lambda col: col in K + ["event"],float_precision="round_trip")

def eligible(d, etas):
    """Use unrounded catalog exposure, original bounds and public update clock."""
    origin=pd.to_datetime(d.ms_time,unit="ms")
    end=pd.to_datetime(d.t1,unit="ms")
    separate=(end<="2026-01-01")|(111.12*angle(34.5,-118,d.reg_lat,d.reg_lon)>600+d.reg_radius)
    return ((d.source=="us") & d.has_fd & ~d.region_filled &
            d.model_name.str.startswith("Reasenberg-Jones",na=False) &
            ~d.event.isin(etas|{EVENT}) & (d.region_class=="['SphRegionCircle']") &
            (d.cat_end>d.ms_time) &
            (d.cat_end<=d.creation_time) & (d.creation_time<=d.update_time) &
            (d.update_time<=d.t0-300000) & (d.t1-d.t0==7*DAY) &
            (d.t0>=START) & ((end<="2025-12-01")|(origin>="2026-01-01")) &
            (d.t1<=END) & separate)


def screen(data):
    versions=pd.read_csv(checked(data,"versions_qc.csv.gz"),usecols=META,
                         low_memory=False,float_precision="round_trip")
    w=pd.read_csv(checked(data,"scored.csv.gz"),
                  usecols=["vid","kind","label","mag","above_main","t0","t1"])
    past=[]
    for release,digest in PINS.items():
        p=metadata(ROOT/f"v5.{release}/manifest.csv",digest)
        if release in WEEKS:
            p["t1"]=p.t0+7*DAY
        past.append(p[K])
    # V5.35 contains only already reserved V5.23 weeks.
    p35=metadata(ROOT/"v5.35/manifest.csv",
                  "f422f693c96b1ae0e55290276881adca8cb28f0b793da45986a2e61cafdb600b")
    if not set(zip(p35.vid,p35.t0)).issubset(set(zip(past[0].vid,past[0].t0))):
        raise ValueError("Missing V5.35 prior reservation")
    for release,digest in SCREEN_PINS.items():
        past.append(metadata(ROOT/f"v5.{release}/screen.csv",digest)[K])
    past.append(metadata(ROOT/"v5.63/screen.csv",
                         "a4eed1291eaa8ccaa394a17a3e2ac483c0b222ab9b95615905f62e8e538ae1ac")[K])
    # V5.65 is a metadata-only clock audit with zero usable releases.
    for name, pin in (
        ("v5.64/screen.csv","0858ae6c89c33b8fd5605a45365dc038018a91bc83906c15e80ddfabecb335d9"),
        ("v5.66/manifest.csv","ed8ddfbc73a22c3b0f4cb360e52508c5d7308bb42ce57bc1154f659de0e28ab8")):
        p=metadata(ROOT/name,pin)
        if p.empty or not p.t0.ge(END).all():
            raise ValueError(f"Later panel intersects {name}")
    # Separate direct autumn targets; assert earliest reservation after bound.
    sealed=set()
    for release,digest in AUTUMN_PINS.items():
        name="screen.csv" if release==58 else "manifest.csv"
        p=metadata(ROOT/f"v5.{release}"/name,digest)
        if release==43:
            sealed.update(p.event)
        if p.t0.dropna().empty or p.t0.dropna().min()<END:
            raise ValueError(f"V5.{release} intersects candidate window period")
    # Ridgecrest entirely predates Dec 2024 candidate period; event also excluded.
    p50=metadata(ROOT/"v5.50/screen.csv",
                  "8647a34a1c7a313f80b9fd38d9fb527857edd1200484ea0d6bcc2e9e6a26c75a")
    if p50.t1.max()>START:
        raise ValueError("Ridgecrest reservation intersects candidate period")
    prior=pd.concat(past,ignore_index=True)
    extents=prior.merge(versions[["vid"]+GEO],on="vid",validate="many_to_one")
    if len(extents)!=len(prior) or not np.isfinite(extents[COLS].to_numpy()).all():
        raise ValueError("Missing historical geometry/clocks")

    rows=w[(w.kind=="issued")&(w.label=="1 Week")&~w.above_main&w.mag.isin([3,4])]
    if rows.duplicated(["vid","mag"]).any():
        raise ValueError("Duplicate issued bin")
    d=versions.merge(rows[rows.mag==3][K].merge(rows[rows.mag==4][K],
                     on=K,validate="one_to_one"),on="vid",validate="one_to_one")
    etas=set(versions.loc[versions.model_name.str.startswith("Epidemic",na=False),"event"])
    candidates=d[eligible(d,etas)].copy()
    candidates["age"]=(candidates.creation_time-candidates.ms_time)/DAY
    for r in versions[versions.event.isin(sealed)].itertuples():
        sealed.update(_aliases(r))
    candidates=candidates.loc[[r.Index for r in candidates.itertuples()
                               if not _aliases(r)&sealed]]
    if not np.isfinite(candidates[COLS].to_numpy()).all():
        raise ValueError("Missing candidate geometry/clocks")
    selected=_select(candidates,extents[COLS],True)
    if not selected.vid.is_unique or not selected.event.is_unique:
        raise ValueError("Duplicate selected issue")
    return selected[FIELDS+["t1","age"]].reset_index(drop=True)

if __name__=="__main__":
    frame=screen(Path(sys.argv[1]))
    print("rows/groups:",len(frame),frame.event.nunique())
    recent=frame[frame.t0>=pd.Timestamp("2026-01-01").value//10**6]
    print("2026 rows/groups:",len(recent),recent.event.nunique())
    print("ages:",frame.age.value_counts().sort_index().to_dict())
    frame.to_csv(sys.argv[2],index=False,mode="x")
