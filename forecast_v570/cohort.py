"""Later OAF release eligibility. No observations or outcome columns."""
import argparse
from hashlib import sha256
from pathlib import Path

import pandas as pd

from forecast_v523.fetch import check as authenticate, products
from forecast_v523.labels import checked, angle
from forecast_v523.replay import check, read_file
from forecast_v555.cohort import geom
from forecast_v561.modern import ROOT
from forecast_v565.screen import NEW_PINS, ms

CUTOFF = ms("2026-11-12T08:00")
USE = ("vid event code source update_time creation_time has_fd ms_id ms_time "
       "region_class reg_lat reg_lon reg_radius min_depth max_depth min_mag "
       "cat_end region_filled").split()


def covers(old, new):
    lat,lon,radius,low,high = old
    gap = 111.12 * angle(lat,lon,new.reg_lat,new.reg_lon)
    return (new.reg_radius >= radius + gap and new.min_depth <= low and
            new.max_depth >= high and new.min_mag <= 2.95)


def select(r, work, versions, panel):
    original = versions.loc[r.vid]
    fd = read_file(work/"raw"/str(r.update_time)/"forecast_data.json",r.data_sha256)
    old = geom(fd)
    v = versions
    d = v[(v.event==r.event) & (v.source=="us") & (v.ms_id==original.ms_id) &
          (v.ms_time==original.ms_time) & v.has_fd & ~v.region_filled &
          (v.region_class=="['SphRegionCircle']") & (v.cat_end>=r.t1) &
          (v.cat_end<=v.creation_time) & (v.creation_time<=v.update_time) &
          (v.update_time<=CUTOFF)]
    ps = products(r.event,work/"meta")
    choices = []
    for z in d.itertuples():
        if not covers(old,z):
            continue
        desc = dict(event=r.event,vid=z.Index,source="us",code=z.code,
                    update_time=str(z.update_time),t0=str(r.t0))
        p = authenticate(desc,ps)
        check(p["status"]=="ok", "unresolved superseded product")
        if z.update_time<=p["index_time"]<=CUTOFF:
            choices.append(dict(vid=z.Index,source="us",code=z.code,
                           update_time=z.update_time,index_time=p["index_time"],
                           cat_end=int(z.cat_end),forecast_sha256=p["forecast_sha256"],
                           data_sha256=p["data_sha256"]))
    base = dict(panel=panel,original_vid=r.vid,event=r.event,t0=r.t0,t1=r.t1)
    if not choices:
        return dict(base,status="no_cover",update_time=0,index_time=0,cat_end=0)
    first = min(choices,key=lambda z:(z["index_time"],z["update_time"],z["vid"]))
    return dict(base,status="ok",**first)


def screen(data,work63,work64):
    versions = pd.read_csv(checked(data,"versions_qc.csv.gz"),usecols=USE,
                           float_precision="round_trip",low_memory=False)
    versions = versions.set_index("vid",verify_integrity=True)
    records = []
    for panel,work in [(63,work63),(64,work64)]:
        file = f"v5.{panel}/manifest.csv"
        path = ROOT/"results"/file
        check(sha256(path.read_bytes()).hexdigest()==NEW_PINS[file],"manifest drift")
        rows = pd.read_csv(path)
        for r in rows.itertuples():
            records.append(select(r,work,versions,panel))
    out = pd.DataFrame(records)
    check(len(out)==14 and out.original_vid.is_unique,"population drift")
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("data","work63","work64","dest"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    result=screen(a.data,a.work63,a.work64)
    result.to_csv(a.dest,index=False,mode="x")
    print(result.groupby(["panel","status"]).size())
