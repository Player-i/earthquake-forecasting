"""Outcome-blind 30-day archive screen, excluding prior target reservations."""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from forecast_v551.cohort import PINS,WEEKS,META,GEO,COLS,DAY,ROOT,checked,angle,EVENT,FIELDS
from forecast_v553.cohort import _select
from forecast_v553.cohort import DAY51

SCREEN_PINS = {
    51: DAY51,
    53: "d3839c7efcc9f4c02369b4fa010835f58c30ba25bd41cc8873239def654edc15",
    54: "9419440623e2918728eace9b179a74b621414e08381a3beb04100de78b5c48f5",
}
AUTUMN_PINS = {
    24: "0f7bebcbf317a5d9cacc12f5b22caa482ce5887e91f7c81aad6df1f87e435269",
    42: "1c1c0737ef4a8b9a3c646976ea83bed281a5c13ce64c37260866e84a796468f8",
    43: "53fc07dc11b1ac5b103a38b15a760795694e007e235af8c4322e0c44d3fab327",
    55: "d6ca6ca2aa40a05c8810e980972d4e510c81f37634234bf9c278f76b25eb2054",
}
K=["vid","t0","t1"]
START = pd.Timestamp("2024-12-01").value//10**6
END = pd.Timestamp("2026-09-23").value//10**6

def metadata(path,digest):
    if sha256(path.read_bytes()).hexdigest()!=digest:
        raise ValueError(f"Changed source {path}")
    return pd.read_csv(path,usecols=lambda col: col in K,float_precision="round_trip")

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
    # Separate direct autumn targets; assert earliest reservation after bound.
    for release,digest in AUTUMN_PINS.items():
        p=metadata(ROOT/f"v5.{release}/manifest.csv",digest)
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

    rows=w[(w.kind=="issued")&(w.label=="1 Month")&~w.above_main&w.mag.isin([3,4])]
    if rows.duplicated(["vid","mag"]).any():
        raise ValueError("Duplicate issued bin")
    d=versions.merge(rows[rows.mag==3][K].merge(rows[rows.mag==4][K],
                     on=K,validate="one_to_one"),on="vid",validate="one_to_one")
    age=(d.creation_time-d.ms_time)/DAY
    origin=pd.to_datetime(d.ms_time,unit="ms")
    end=pd.to_datetime(d.t1,unit="ms")
    separate=(end<="2026-01-01")|(111.12*angle(34.5,-118,d.reg_lat,d.reg_lon)>600+d.reg_radius)
    etas=set(versions.loc[versions.model_name.str.startswith("Epidemic",na=False),"event"])
    valid=((d.source=="us")&d.has_fd&~d.region_filled&
           d.model_name.str.startswith("Reasenberg-Jones",na=False)&~d.event.isin(etas|{EVENT})&
           (d.region_class=="['SphRegionCircle']")&(d.cat_end-d.ms_time>=60*DAY)&
           (d.cat_end<=d.creation_time)&(d.creation_time<=d.update_time)&
           (d.update_time<d.t0)&(age%1==0)&(d.t1-d.t0==30*DAY)&
           (d.t0>=START)&((end<="2025-12-01")|(origin>="2026-01-01"))&
           (d.t1<=END)&separate)
    candidates=d[valid].copy()
    candidates["age"]=age[valid].astype(int)
    if not np.isfinite(candidates[COLS].to_numpy()).all():
        raise ValueError("Missing candidate geometry/clocks")
    selected=_select(candidates,extents[COLS],False)
    if not selected.vid.is_unique or not selected.event.is_unique:
        raise ValueError("Duplicate selected issue")
    return selected[FIELDS+["t1","age"]].reset_index(drop=True)

if __name__=="__main__":
    frame=screen(Path(sys.argv[1]))
    print("rows/groups:",len(frame),frame.event.nunique())
    print("2026 rows/groups:",sum(frame.t0>=pd.Timestamp("2026-01-01").value//10**6), frame.loc[frame.t0>=pd.Timestamp("2026-01-01").value//10**6,"event"].nunique())
    print("ages:",frame.age.value_counts().sort_index().to_dict())
    if frame.event.nunique()>=2:
        frame.to_csv(sys.argv[2],index=False,mode="x")
