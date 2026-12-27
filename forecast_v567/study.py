"""Original week replay and reporting sensitivity. Freeze before scoring."""
from hashlib import sha256
from forecast_v539.replay import decision
from forecast_v544.replay import options
from forecast_v547.replay import summarize
from forecast_v551.verify import verify, LABELS
from .cohort import ROOT, screen

import numpy as np
import pandas as pd

from forecast_v523.cohort import DAY
from forecast_v523.decoder import read
from forecast_v523.replay import check, read_file
from forecast_v536.replay import source
from forecast_v538.replay import inputs
from forecast_v539.cohort import FIELDS
from forecast_v544.replay import window
from forecast_v545.horizon import controls
from forecast_v549.replay import deadline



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
        if status != "ok":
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
        check(days==7 and 0<cutoff-origin and
              fd["results"]["catalog_start_time"]<=origin+3,"unsupported exposure")
        window(r,raw,LABELS[days])
    check(m.status.eq("ok").any(),"deadline failed")
    return m


DEST = ROOT/"v5.67"
PIN = "7150fc587fb7cdd828003b6f535732435be234f23c501c604c6705f1abcde840"


def reporting(probs, mc):
    """Diagnostic hard detection threshold with log-hazard interpolation."""
    p=np.asarray(probs, dtype=float)
    check(p.shape==(5,) and np.isfinite(mc) and mc<=7 and
          np.all((0<=p)&(p<=1)) and np.all(np.diff(p)<=0), "bad bins")
    def value(t):
        if t==int(t):
            return p[int(t)-3]
        a,b=p[int(t)-3:int(t)-1]
        if a==b:
            return a
        h=-np.log1p(-np.clip([a,b],1e-12,1-1e-12))
        q=-np.expm1(-np.exp(np.interp(t%1,[0,1],np.log(h))))
        return np.clip(q,b,a)
    return np.array([value(max(mc,t)) for t in (3,4)])


def issue(r, raw):
    from forecast_v563.study import probabilities
    times,n4,d,s,mc=inputs(r,raw)
    args=times,n4,d,s,mc,7
    arms=controls(*args)
    arms["candidate"]=arms.pop("nested")
    arms["mixture"]=arms.pop("ungated")
    np.testing.assert_allclose(probabilities(*args),
        [arms[k] for k in ("mixture","persistent","candidate")],rtol=0,atol=1e-8)
    f=read_file(raw/str(r.update_time)/"forecast.json",r.forecast_sha256)
    week,=[b for b in f["forecast"] if b["label"]=="1 Week"]
    bins=[]
    for level in range(3,8):
        p,=[x["probability"] for x in week["bins"] if x["magnitude"]==level]
        bins.append(p)
    usgs=np.array(window(r,raw,"1 Week"))
    arms["hard"]=reporting(bins,mc)
    arms["proxy"]=(usgs+arms["hard"])/2
    keys=tuple(sorted(arms))
    arms.update(usgs=usgs,half=(usgs+arms["candidate"])/2)
    out=dict(event=r.event,vid=r.vid,t0=r.t0,t1=r.t1,lat=r.reg_lat,
             lon=r.reg_lon,radius=r.reg_radius,mc=mc)
    for k,(a,b) in arms.items():
        check(0<=b<=a<=1,"invalid nested forecasts")
        out[k+"3"],out[k+"4"]=a,b
    digest=sha256(",".join(f"{x:.10f}" for k in sorted(arms) for x in arms[k]).encode())
    return out,keys,digest.hexdigest()


def lock(data,work,picks,dest,pin):
    import json
    from forecast_v523.fetch import check as authenticate
    from forecast_v531.cohort import aliases
    from forecast_v555.cohort import geom,overlap
    check(sha256(picks.to_csv(index=False).encode()).hexdigest()==
          sha256((dest/"screen.csv").read_bytes()).hexdigest()==pin,"selection drift")
    index=pd.read_csv(work/"idx.csv",keep_default_na=False)
    m=prepare(picks,index,work/"raw",data)
    v=source(data)
    sealed=set()
    for n in (43,66):
        sealed.update(pd.read_csv(ROOT/f"v5.{n}/manifest.csv").event)
    if dest.name=="v5.68":
        for e in pd.read_csv(ROOT/"v5.43/manifest.csv").event:
            obj=json.loads((work/"meta"/(e+".json")).read_bytes())
            sealed.update(obj["properties"]["ids"].strip(",").split(","))
    cells=[]
    for r in m.itertuples():
        obj=json.loads((work/"meta"/(r.event+".json")).read_bytes())
        entry=authenticate({k:str(getattr(r,k)) for k in FIELDS},obj["properties"]["products"]["oaf"])
        check(entry["status"]=="ok" and entry["index_time"]==r.index_time and
              entry["forecast_sha256"]==r.forecast_sha256 and entry["data_sha256"]==r.data_sha256,
              "release authentication")
        if r.status!="ok":
            continue
        fd=read_file(work/"raw"/str(r.update_time)/"forecast_data.json",r.data_sha256)
        ids=aliases(v.loc[r.vid])|set(obj["properties"]["ids"].strip(",").split(","))|{obj["id"],r.event}
        ids.update(fd["mainshock"]["mainshock_id_list"])
        check(not ids&sealed,"reserved or duplicate alias")
        sealed.update(ids)
        m.loc[r.Index,"mainshock_aliases"]=json.dumps(sorted(ids),separators=(",",":"))
        geo=geom(fd)
        cell=(r.t0,r.t1,*geo[:3])
        check(not any(overlap(cell,q) for q in cells),"overlapping issues")
        cells.append(cell)
        for k,x in zip(["reg_lat","reg_lon","reg_radius","min_depth","max_depth"],geo,strict=True):
            m.loc[r.Index,k]=x
    cases=[]
    for r in m[m.status=="ok"].itertuples():
        row,keys,pin=issue(r,work/"raw")
        m.loc[r.Index,"prediction_sha256"]=pin
        cases.append(row)
    return m,pd.DataFrame(cases),keys


def report(frame,keys,dest,action):
    rows=list(summarize(frame,keys))
    for tag,mask in [("M3_supported",frame.mc<=2.95),("M4_supported",frame.mc<=3.95)]:
        if mask.any():
            for row in summarize(frame[mask].reset_index(drop=True),keys):
                if row["target"]==tag[:2]:
                    rows.append(dict(row,panel=tag))
    table=pd.DataFrame(rows)
    path=dest/"summary.csv"
    if action=="write":
        table.to_csv(path,index=False,mode="x")
    pd.testing.assert_frame_equal(table,pd.read_csv(path),atol=1e-10,rtol=1e-10)
    ok,_=decision(table,("usgs","mixture","proxy"))
    main=table.query("target=='joint' and model=='candidate'")
    print("Pass, 1.30:",ok,ok and main.query("reference=='usgs'").iloc[0].adjusted_low>=1.30)
    print(main[["reference","decisions","m3_hits","m4_hits","gain","low","high",
                "active_nats","quiet_nats","ceiling"]].to_string(index=False))


def run():
    data,work,action=options()
    m,frame,keys=lock(data,work,screen(data),DEST,PIN)
    path=DEST/"manifest.csv"
    if action=="lock":
        m.to_csv(path,index=False,mode="x")
        print(m.status.value_counts())
        return
    check(m.to_csv(index=False).encode()==path.read_bytes(),"manifest drift")
    good=m[m.status=="ok"].reset_index(drop=True)
    check(frame.vid.equals(good.vid),"order")
    verify(data,good,frame)
    report(frame,keys,DEST,action)


if __name__=="__main__":
    run()
