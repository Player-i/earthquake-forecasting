"""Recount prior months using later technical catalogs only for verification."""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from forecast_v523.decoder import unpack
from forecast_v523.download import fetch
from forecast_v523.labels import angle
from forecast_v523.replay import check, read_file
from forecast_v555.cohort import geom
from forecast_v564.audit import bounds, outcomes, release, rows
from forecast_v569.stress import logs, TARGETS
from .cohort import ROOT, screen

DEST=ROOT/"results/v5.70"
PIN="9d3128bdd7165989590e3e9c81850336dad2a7cda8baa03e09963085b555ffc3"


def classify(events, circle, t0, t1):
    lat,lon,rad,lo,hi=circle
    y=0
    for e in events:
        if not t0<=e.time<t1 or e.mag<2.95:
            continue
        d=111.12*angle(lat,lon,e.lat,e.lon)
        check(np.isfinite([e.mag,d,e.depth]).all(),"invalid geometry")
        if d>rad+.008 or not lo-.0051<=e.depth<=hi+.0051:
            continue
        check(abs(d-rad)>.008 and min(abs(e.depth-lo),abs(e.depth-hi))>.0051,
              "ambiguous packed boundary")
        y=max(y,1+int(e.mag>=3.95))
    return y


def vintage(r, old, work):
    files=[]
    for kind,pin in [("forecast",r.forecast_sha256),("forecast_data",r.data_sha256)]:
        folder=work/str(r.update_time)
        digest,error=fetch(dict(code=r.code,source=r.source,update_time=str(r.update_time)),kind,work)
        check(not error and digest==pin,"later release drift")
        files.append(read_file(folder/(kind+".json"),pin))
    f,d=files
    origin=old["mainshock"]["mainshock_time"]
    z=d["results"]
    check(origin==d["mainshock"]["mainshock_time"]<r.t0 and
          r.event in d["mainshock"]["mainshock_id_list"] and
          z["catalog_start_time"]<=r.t0<r.t1<=z["catalog_end_time"]==r.cat_end and
          r.cat_end<=f["creationTime"]<=r.update_time<=r.index_time and
          r.cat_end<=d["creation_time_millis"]<=r.update_time,"vintage clock or identity")
    check(geom(old)==geom(d) and d["parameters"]["min_mag"]<=2.95,"cell drift")
    cat=d["catalog"]
    n=z["catalog_eqk_count"]
    check(z["catalog_result_avail"] and cat["ForecastCatalog"]==45001 and
          type(n) is int and n>=0 and n==cat["eqk_count"],"unsupported catalog")
    events=[unpack(x,t) for x,t in zip(cat["lat_lon_depth_list"][:n],
                                       cat["mag_time_list"][:n],strict=True)]
    check(len(events)==n and all(z["catalog_start_time"]<=e.time<=r.cat_end
                                 and abs(e.lat)<=90 and abs(e.lon)<=360 for e in events),
          "invalid catalog")
    for m in (3,4):
        b,=[a for a in f["observations"] if a["magnitude"]==m]
        check(sum(e.time>=origin+3 and e.mag>=m-.05 for e in events)==b["count"],
              "published observations")
    return classify(events,geom(old),r.t0,r.t1)


def evaluate(a):
    check(__debug__,"enable assertions")
    s=screen(a.data,a.work63,a.work64)
    check(sha256(s.to_csv(index=False).encode()).hexdigest()==PIN==
          sha256((DEST/"screen.csv").read_bytes()).hexdigest(),"changed selection")
    for ver,base in [(63,a.work63),(64,a.work64)]:
        root=ROOT/f"results/v5.{ver}"
        if ver==64:
            check(sha256((root/"responses.csv").read_bytes()).hexdigest()==TARGETS,"targets")
        original=rows(root/"manifest.csv")
        forecasts=[release(r,base) for r in original]
        y=outcomes(ver,base,root,original,forecasts,a.data)
        lookup={r["vid"]:i for i,r in enumerate(original)}
        ok=s[(s.panel==ver)&(s.status=="ok")]
        indices=[lookup[k] for k in ok.original_vid]
        new=np.array([vintage(r,forecasts[i][1],a.work) for r,i in
                      zip(ok.itertuples(),indices,strict=True)])
        old=np.array(y)[indices]
        for key in ("nested","candidate"):
            delta=np.stack([logs(forecasts[i][0][key])-logs(forecasts[i][0]["usgs"])
                            for i in indices])
            original_diff=delta[np.arange(len(old)),old]
            revised_diff=delta[np.arange(len(new)),new]
            for name,d in [("prior",original_diff),("snapshot",revised_diff),
                           ("snapshot_over_prior",revised_diff-original_diff)]:
                (lo,hi),_=bounds(d)
                yield dict(panel=ver,model="V5.29" if key=="nested" else "V5.63",
                           comparison=name,n=len(old),prior_m3=sum(old>0),snapshot_m3=sum(new>0),
                           prior_m4=sum(old==2),snapshot_m4=sum(new==2),
                           higher=sum(new>old),lower=sum(new<old),
                           ratio=np.exp(d.mean()),low=lo,high=hi)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("data","work63","work64","work"):
        p.add_argument(name,type=Path)
    p.add_argument("action",choices=["write","verify"])
    args=p.parse_args()
    table=pd.DataFrame(evaluate(args))
    path=DEST/"summary.csv"
    if args.action=="write":
        table.to_csv(path,index=False,mode="x")
    pd.testing.assert_frame_equal(table,pd.read_csv(path),atol=1e-10,rtol=1e-10)
    print(table.to_string(index=False))
