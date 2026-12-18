"""Independent fixed-horizon catalog audit; only locked decisions enter scoring."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from forecast_v523.cohort import DAY
from forecast_v523.decoder import read
from forecast_v523.labels import checked
from forecast_v523.replay import check, read_file
from forecast_v531.cohort import aliases
from forecast_v536.replay import source
from forecast_v538.replay import inputs
from forecast_v539.cohort import FIELDS
from forecast_v544.replay import window
from forecast_v545.horizon import controls
from forecast_v545.verify import _count
from forecast_v547.audit import probabilities as independent
from forecast_v547.model import forecast as mixture
from forecast_v549.replay import deadline

LABELS = {1:"1 Day",7:"1 Week",30:"1 Month",31:"1 Month"}


def prepare(picks, index, raw, data, lead_seconds=300):
    pd.testing.assert_frame_equal(index[FIELDS], picks[FIELDS])
    m = index.drop(columns=["forecast_url","data_url"]).copy()
    m["t1"] = picks.t1
    v = source(data)
    for r in m.itertuples():
        if r.status!="ok":
            raise ValueError(f"unresolved metadata: {r.status}")
        status = deadline(r.update_time,r.index_time,r.t0)
        if r.t0-r.index_time<lead_seconds*1000 and status!="late_index":
            status="short_lead"
        m.loc[r.Index,"status"] = status
        if status == "late_index":
            continue
        ver = v.loc[r.vid]
        f = read_file(raw/str(r.update_time)/"forecast.json",r.forecast_sha256)
        fd = read_file(raw/str(r.update_time)/"forecast_data.json",r.data_sha256)
        origin = fd["mainshock"]["mainshock_time"]
        cutoff = fd["results"]["catalog_end_time"]
        check(ver.event==r.event and ver.update_time==r.update_time and ver.source==r.source
              and ver.code==r.code and origin==ver.ms_time and cutoff==ver.cat_end
              and origin<cutoff<=f["creationTime"]==ver.creation_time<=r.update_time<=r.index_time<r.t0,
              "unmatched release")
        check(f["model"]["name"]==ver.model_name, "unmatched operational model")
        check(ver.has_fd and not ver.region_filled and ver.region_class=="['SphRegionCircle']",
              "unsupported geometry")
        params = fd["parameters"]
        circle = params["aftershock_search_region"]
        check("SphRegionCircle" in circle and circle["radius"]>0,
              "unsupported original geometry")
        np.testing.assert_allclose(
            [circle["center"]["lat"],circle["center"]["lon"],circle["radius"],params["min_depth"],params["max_depth"]],
            [ver.reg_lat,ver.reg_lon,ver.reg_radius,ver.min_depth,ver.max_depth],atol=1e-8,rtol=0)
        read(fd,f,r.update_time)
        days = (r.t1-r.t0)/DAY
        check(days in LABELS and cutoff-origin>=2*days*DAY,"insufficient history")
        window(r,raw,LABELS[days])
    check(m.status.eq("ok").any(),"empty primary cohort")
    return m


def issue(row, raw, predictor):
    args=(*inputs(row,raw),(row.t1-row.t0)/DAY)
    out=controls(*args)
    extra=predictor(*args)
    check(set(out).isdisjoint(extra) and "candidate" in extra,"altered controls")
    out.update(extra)
    old=mixture(*args)["candidate"]
    if "mixture" in out:
        np.testing.assert_allclose(out["mixture"],old,rtol=0,atol=1e-12)
    out["mixture"]=old
    quad=independent(*args)
    np.testing.assert_allclose(quad[[0,2]],[old,out["nested"]],rtol=0,atol=1e-9)
    fd=read_file(raw/str(row.update_time)/"forecast_data.json",row.data_sha256)
    region=fd["parameters"]["aftershock_search_region"]
    p3,p4=window(row,raw,LABELS[args[-1]])
    base=dict(vid=row.vid,event=row.event,t0=row.t0,t1=row.t1,
              lat=region["center"]["lat"],lon=region["center"]["lon"],radius=region["radius"],
              usgs3=p3,usgs4=p4)
    for i,p in enumerate((p3,p4)):
        base["half"+str(i+3)]=(p+out["nested"][i])*.5
    return base,out


def verify(data,meta,frame):
    limit=pd.Timestamp(json.loads(checked(data,"catalog_download.json").read_text())["started_utc"]).value//10**6-28*DAY
    check(meta.vid.is_unique and (meta.t1<=limit).all(),"ambiguous or immature labels")
    v=source(data)
    rows=pd.read_csv(checked(data,"comcat_region_extracts.csv.gz"),float_precision="round_trip")
    rows=rows[rows.query_event.isin(meta.event)].copy()
    times=pd.to_datetime(rows.time,format="ISO8601",utc=True)
    rows["ms"]=(times-pd.Timestamp("1970-01-01",tz="UTC"))//pd.Timedelta(milliseconds=1)
    extracts=dict(iter(rows.groupby("query_event")))
    counts={}
    for r in meta.itertuples():
        z=v.loc[r.vid]
        check(r.t0>=z.ev_time-60*DAY,"left coverage")
        counts[r.vid]=_count(extracts.get(r.event),z,r.t0,r.t1)
    want=set(meta.vid)
    blocks=[]
    for chunk in pd.read_csv(checked(data,"scored.csv.gz"),float_precision="round_trip",chunksize=100000,
                              usecols="vid kind above_main label mag t0 t1 N hit prob complete".split()):
        blocks.append(chunk[chunk.vid.isin(want)&chunk.kind.eq("issued")&~chunk.above_main&
                            chunk.mag.isin([3,4])&chunk.label.isin(LABELS.values())].copy())
    arc=pd.concat(blocks)
    for i,m in enumerate((3,4)):
        part=arc[arc.mag==m].merge(meta[["vid","t0","t1"]],on=["vid","t0","t1"],validate="many_to_one")
        part=part.set_index("vid",verify_integrity=True).loc[frame.vid]
        check(part.complete.eq(True).all(),"incomplete archived count")
        n=np.asarray([counts[z][i] for z in frame.vid])
        np.testing.assert_array_equal(n,part.N)
        np.testing.assert_array_equal(n>0,part.hit)
        np.testing.assert_allclose(frame["usgs"+str(m)],part.prob,rtol=0,atol=1e-12)
        frame["y"+str(m)]=(n>0).astype(int)
    check((frame.y4<=frame.y3).all(),"non-nested outcomes")
