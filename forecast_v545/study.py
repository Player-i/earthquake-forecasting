"""Evaluate original USGS monthly probabilities on the exact released windows."""
import math
import numpy as np
import pandas as pd

from forecast_v523.cohort import DAY
from forecast_v523.labels import checked
from forecast_v523.replay import check, read_file
from forecast_v530.joint import categories, compare, scores
from forecast_v536.score import scalar
from forecast_v538.replay import inputs
from forecast_v539.replay import adjusted, attach
from forecast_v544.cohort import ROOT
from forecast_v544.replay import release, options, save, window
from .verify import groups, recount
from .horizon import controls


def issue(row, raw, predictor):
    args = inputs(row,raw)
    days = (row.t1-row.t0)/DAY
    out = controls(*args,days)
    extra = predictor(*args,days)
    check("candidate" in extra and set(out).isdisjoint(extra),"candidate must preserve controls")
    out.update(extra)
    fd = read_file(raw/str(row.update_time)/"forecast_data.json",row.data_sha256)
    region = fd["parameters"]["aftershock_search_region"]
    p3,p4 = window(row,raw,"1 Month")
    base = dict(vid=row.vid,t0=row.t0,t1=row.t1,lat=region["center"]["lat"],
                lon=region["center"]["lon"],radius=region["radius"],usgs3=p3,usgs4=p4)
    for m,p in enumerate((p3,p4)):
        base["half"+str(m+3)] = (p+out["nested"][m])*.5
    return base,out


def verify(data,meta,frame):
    counts = recount(data,meta)
    source = pd.read_csv(checked(data,"scored.csv.gz"),float_precision="round_trip",
                         usecols="vid kind above_main label mag N hit prob complete".split())
    selected = source[(source.kind=="issued") & (source.label=="1 Month") &
                      ~source.above_main & source.vid.isin(meta.vid)]
    for i,m in enumerate((3,4)):
        sub = selected[selected.mag==m].set_index("vid",verify_integrity=True).loc[frame.vid]
        check(sub.complete.eq(True).all(), "incomplete archived verification")
        n = np.array([counts[v][i] for v in frame.vid])
        np.testing.assert_array_equal(n, sub.N)
        np.testing.assert_array_equal(n>0, sub.hit)
        np.testing.assert_allclose(frame["usgs"+str(m)], sub.prob, atol=1e-12, rtol=0)
        frame["y"+str(m)] = (n>0).astype(int)
    check((frame.y4<=frame.y3).all(),"non-nested outcome")


def summarize(d, arms, panel):
    check(not d.empty and d.vid.is_unique and d.y4.isin([0,1]).all()
          and d.y3.isin([0,1]).all() and (d.y4<=d.y3).all(),"invalid evaluation")
    g = groups(d)
    y3,y4 = d.y3.to_numpy(int),d.y4.to_numpy(int)
    prob = {}
    for k in ["candidate",*arms]:
        a,b = (d[k+str(m)].to_numpy(float) for m in (3,4))
        prob[k] = dict(joint=categories(a,b),M3=a,M4=b)
    pairs = [("candidate",k) for k in arms]+[(k,"usgs") for k in arms if k!="usgs"]
    for target,truth in (("joint",y3+y4),("M3",y3),("M4",y4)):
        for model,ref in pairs:
            a,b = prob[model][target],prob[ref][target]
            row, = compare({"blend":a,ref:b},truth,g)
            dif = scores(a,truth)[0]-scores(b,truth)[0]
            if target=="joint":
                def logmass(name):
                    return [scalar(u,v,k) for u,v,k in zip(d[name+"3"],d[name+"4"],truth,strict=True)]
                np.testing.assert_allclose(dif,np.subtract(logmass(model),logmass(ref)),atol=1e-12,rtol=0)
            lo,hi = adjusted(dif,g)
            loo = [math.exp(dif[g!=k].mean()) for k in np.unique(g) if (g!=k).any()]
            yield dict(panel=panel, target=target, model=model, m3_hits=y3.sum(),m4_hits=y4.sum(),
                       ceiling=math.exp(-row["reference_mean_log"]),active_nats=dif[truth>0].sum(),
                       quiet_nats=dif[truth==0].sum(),drop_low=min(loo,default=np.nan),
                       drop_high=max(loo,default=np.nan),adjusted_low=lo,adjusted_high=hi,**row)


def run(age,version,predictor):
    data,work,action = options()
    dest = ROOT/f"v5.{version}"
    meta = release(data,work,age,dest,action)
    if meta is None:
        return
    cases = [issue(r,work/"raw",predictor) for r in meta.itertuples()]
    frame = attach(pd.DataFrame([x[0] for x in cases]),[x[1] for x in cases])
    verify(data,meta,frame)
    arms = ["usgs","half"]+sorted(set(cases[0][1])-{"candidate"})
    year = pd.to_datetime(frame.t0,unit="ms").dt.year
    rows = list(summarize(frame,arms,"all"))
    for k,subset in (("early",frame[year<2026]),("2026",frame[year==2026])):
        if len(subset):
            rows.extend(summarize(subset,arms,k))
    save(pd.DataFrame(rows),dest,action)
