"""Replay disjoint USGS weekly panels and compare against fixed controls."""
import argparse
from hashlib import sha256
from pathlib import Path
import math

import numpy as np
import pandas as pd

from forecast_v523.inference import groups
from forecast_v523.labels import counts
from forecast_v523.replay import check
from forecast_v530.joint import categories, compare, scores
from forecast_v531.replay import features
from forecast_v536.replay import source, evaluate
from forecast_v536.score import scalar
from forecast_v538.replay import inputs
from .cohort import ROOT, screen
from .model import forecast

PIN = "2dba67d48ae2552337d293bf2cb10755e8fa06063da0bce77abbf23edb438e07"


def lock(data, work, age, digest):
    picks = screen(data, age)
    check(sha256(picks.to_csv(index=False).encode()).hexdigest()==digest, "changed screen")
    meta = pd.read_csv(work/f"valid{age}.csv", keep_default_na=False)
    pd.testing.assert_frame_equal(meta[picks.columns], picks)
    check(meta.status.eq("ok").all(), "missing product metadata")
    meta = meta.drop(columns=["forecast_url","data_url"])
    versions = source(data)
    for r in meta.itertuples():
        if not r.update_time <= r.index_time < r.t0:
            meta.loc[r.Index, "status"] = "late_index"
            continue
        a, b = features(r, versions.loc[r.vid], work/"raw")
        check(a["lag"]==age, "wrong issue age")
    valid = meta.status=="ok"
    covered = counts(data, meta[valid])
    meta.loc[valid & ~meta.vid.isin(covered),"status"] = "coverage"
    check(len(covered)>0, "no covered issues")
    return meta


def attach(frame, estimates):
    check(len(estimates)==len(frame)>0, "incomplete predictions")
    keys = set(estimates[0])
    check({"candidate","persistent","nested"} <= keys and
          all(set(p)==keys for p in estimates), "inconsistent controls")
    for arm in sorted(keys):
        pairs = np.stack([p[arm] for p in estimates])
        check(pairs.shape==(len(frame),2) and np.isfinite(pairs).all()
              and (pairs>=0).all() and (pairs<=1).all()
              and (pairs[:,0]>=pairs[:,1]).all(), "invalid probabilities")
        for i in range(2):
            key = arm+str(i+3)
            if key in frame:
                np.testing.assert_allclose(frame[key],pairs[:,i],atol=1e-12,rtol=0)
            else:
                frame[key] = pairs[:,i]
    return frame


def paired(data, work, meta, predictor):
    estimates = [predictor(*inputs(r, work/"raw")) for r in meta.itertuples()]
    frame = evaluate(data, work, meta, True)
    check(list(frame.vid)==list(meta.vid), "release order")
    return attach(frame, estimates)


def adjusted(dif, g):
    _, idx = np.unique(g, return_inverse=True)
    size = np.bincount(idx)
    draw = np.random.default_rng(529).integers(len(size),size=(10000,len(size)))
    delta = np.bincount(idx,weights=dif)
    stats = delta[draw].sum(axis=1)/size[draw].sum(axis=1)
    return np.exp(np.quantile(stats, [.025/3, 1-.025/3]))


def summarize(d, panel, extra=()):
    check(not d.empty and d.vid.is_unique and (d.y4<=d.y3).all()
          and d.y3.isin([0,1]).all() and d.y4.isin([0,1]).all(), "invalid outcomes")
    g = groups(d)
    y3, y4 = d.y3.to_numpy(int), d.y4.to_numpy(int)
    models = ("candidate","usgs","nested","persistent","adaptive","half",*extra)
    probs = {}
    for arm in models:
        a, b = (d[arm+str(k)].to_numpy(float) for k in (3,4))
        probs[arm] = dict(joint=categories(a,b), M3=a, M4=b)
    contrasts = [("candidate", k) for k in models[1:]] + [(m,"usgs") for m in models[2:]]
    for target, truth in (("joint",y3+y4),("M3",y3),("M4",y4)):
        for model, ref in contrasts:
            a, b = probs[model][target], probs[ref][target]
            row, = compare({"blend":a, ref:b},truth,g)
            dif = scores(a,truth)[0]-scores(b,truth)[0]
            if target=="joint":
                def logs(name):
                    return [scalar(u,v,k) for u,v,k in
                            zip(d[name+"3"],d[name+"4"],truth,strict=True)]
                np.testing.assert_allclose(dif,np.subtract(logs(model),logs(ref)),rtol=0,atol=1e-12)
            lo, hi = adjusted(dif,g)
            loo = [math.exp(dif[g!=k].mean()) for k in np.unique(g) if (g!=k).any()]
            yield dict(panel=panel, target=target, model=model, m3_hits=y3.sum(), m4_hits=y4.sum(),
                       ceiling=math.exp(-row["reference_mean_log"]), active_nats=dif[truth>0].sum(),
                       quiet_nats=dif[truth==0].sum(), drop_low=min(loo,default=np.nan),
                       drop_high=max(loo,default=np.nan), adjusted_low=lo, adjusted_high=hi, **row)


def decision(table, references=("usgs","nested")):
    main = table[(table.panel=="all") & (table.model=="candidate")]
    joint = main[main.target=="joint"].set_index("reference",verify_integrity=True).loc[list(references)]
    large = main[main.target=="M4"].set_index("reference",verify_integrity=True).loc[list(references)]
    passes = ((joint.adjusted_low>1).all() and (joint.active_nats>=0).all()
              and (large.gain>=1).all() and (large.m4_hits>0).all())
    return bool(passes), bool(passes and joint.loc["usgs","adjusted_low"]>=2.37)


def run(age, version, digest, predictor, extra=(), references=("usgs","nested")):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    parser.add_argument("work",type=Path)
    parser.add_argument("action",choices=["lock","write","verify"])
    args = parser.parse_args()
    dest = ROOT/f"v5.{version}"
    meta = lock(args.data,args.work,age,digest)
    path = dest/"manifest.csv"
    if args.action=="lock":
        meta.to_csv(path, index=False, mode="x")
        print(meta.status.value_counts())
        return
    pd.testing.assert_frame_equal(meta,pd.read_csv(path,keep_default_na=False))
    d = paired(args.data,args.work,meta[meta.status=="ok"],predictor)
    out = list(summarize(d, "all", extra))
    for k in ("early","2026"):
        out.extend(summarize(d[d.period==k],k,extra))
    table = pd.DataFrame(out)
    path = dest/"summary.csv"
    if args.action=="write":
        table.to_csv(path, index=False,mode="x")
    pd.testing.assert_frame_equal(table,pd.read_csv(path),atol=1e-10,rtol=1e-10)
    print("Advance and meet target:", decision(table,references))
    print(table.query("panel=='all' and model=='candidate' and reference in ['usgs','nested']").to_string(index=False))


if __name__=="__main__":
    run(28,39,PIN,forecast)
