"""Independent fixed-horizon catalog audit; only locked decisions enter scoring."""
import math
from hashlib import sha256
from scipy.special import roots_jacobi, betaln
from forecast_v539.replay import attach, decision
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
        check(days==30 and 0<cutoff-origin<60*DAY and
              fd["results"]["catalog_start_time"]<=origin+3,"unsupported exposure")
        window(r,raw,LABELS[days])
    check(m.status.eq("ok").all(),"deadline failed")
    return m


def issue(row, raw):
    args=(*inputs(row,raw),(row.t1-row.t0)/DAY)
    out=controls(*args)
    check(0<args[2]<60 and args[-1]==30, "history domain")
    out["candidate"]=out.pop("ungated")
    np.testing.assert_allclose(probabilities(*args),
                               [out[k] for k in ("candidate","persistent","nested")],
                               rtol=0,atol=1e-9)
    fd=read_file(raw/str(row.update_time)/"forecast_data.json",row.data_sha256)
    region=fd["parameters"]["aftershock_search_region"]
    p3,p4=window(row,raw,LABELS[args[-1]])
    base=dict(vid=row.vid,event=row.event,t0=row.t0,t1=row.t1,
              lat=region["center"]["lat"],lon=region["center"]["lon"],radius=region["radius"],
              usgs3=p3,usgs4=p4)
    for i,p in enumerate((p3,p4)):
        base["half"+str(i+3)]=(p+out["nested"][i])*.5
    return base,out


def probabilities(times, n4, cutoff, start, mc, length):
    # With a=r*A and b=h*B, change coordinates to u=b/(a+b)
    # and v=a+b. The likelihood's radial integral is a Gamma moment.
    # The angular integral is a weighted polynomial of degree k.
    recent = np.array([t+.05 for t in times if t>0])
    n, k = len(times), len(recent)
    r = 2+math.log((cutoff+.05)/.05)
    h = 35+cutoff
    w = math.log((start+.05+length)/(start+.05))
    a = n+.25
    x,weights = roots_jacobi(k//2+1, a-k-1, -.9)
    u = (x+1)/2
    weights = weights/weights.sum()
    ratio = math.exp(betaln(.1, a-k)-betaln(.1, a))

    def local_integral(q):
        R,H = r+w*q,h+length*q
        return ((35/H)**.1 * (r/R)**a * ratio *
                (weights @ np.prod(1-u[:,None]+u[:,None]*recent*R/H,axis=1)))
    e = local_integral(0)
    q4 = (n4+.1+10**(min(4,max(3,mc))-4))/(n+2)
    def model(q):
        no_base=(r/(r+q*w))**a
        no_local=local_integral(q)
        return 1-(no_base+no_local)/(1+e),1-no_local/e,1-no_base
    return np.array([model(1),model(q4)]).T


DEST = ROOT/"v5.63"
PIN = "a4eed1291eaa8ccaa394a17a3e2ac483c0b222ab9b95615905f62e8e538ae1ac"


def predict(m, raw):
    cases = [issue(r,raw) for r in m.itertuples()]
    frame = attach(pd.DataFrame([a for a,b in cases]), [b for a,b in cases])
    check(frame.vid.equals(m.vid) and frame.event.is_unique, "panel")
    cols = sorted(set(frame)-set(cases[0][0]) | {"half3","half4","usgs3","usgs4"})
    m["prediction_sha256"] = [sha256(x.encode()).hexdigest() for x in
        frame[cols].to_csv(index=False,float_format="%.10f").splitlines()[1:]]
    return frame, cases[0][1].keys()


def report(frame, keys, dest, action):
    table = pd.DataFrame(summarize(frame,keys))
    dst = dest/"summary.csv"
    if action=="write":
        table.to_csv(dst,index=False,mode="x")
    pd.testing.assert_frame_equal(table,pd.read_csv(dst),atol=1e-10,rtol=1e-10)
    ok,_ = decision(table)
    joint = table.query("target=='joint' and model=='candidate'")
    primary = joint.query("reference=='usgs'").iloc[0]
    print("Diagnostic gate, 1.3 point, 1.3 adjusted gate:",ok,primary.gain>=1.3,
          bool(ok and primary.adjusted_low>=1.3))
    print(joint[["reference","decisions","groups","m3_hits","m4_hits","gain","low",
                 "high","adjusted_low","active_nats","quiet_nats","ceiling"]].to_string(index=False))


def run():
    data,work,action = options()
    picks = screen(data)
    check(sha256(picks.to_csv(index=False).encode()).hexdigest()==
          sha256((DEST/"screen.csv").read_bytes()).hexdigest()==PIN, "changed screen")
    idx = pd.read_csv(work/"idx63.csv", keep_default_na=False)
    m = prepare(picks,idx,work/"raw",data)
    frame,keys = predict(m,work/"raw")
    path = DEST/"manifest.csv"
    if action=="lock":
        m.to_csv(path,index=False,mode="x")
        return
    pd.testing.assert_frame_equal(m,pd.read_csv(path,keep_default_na=False),check_exact=True)
    verify(data,m,frame)
    report(frame,keys,DEST,action)


if __name__=="__main__":
    run()
