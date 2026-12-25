"""Verify day-19 products and replay the frozen two-rate forecast."""
import argparse
from hashlib import sha256
import math
from pathlib import Path

import numpy as np
import pandas as pd

from forecast_v523.cohort import DAY
from forecast_v523.decoder import read
from forecast_v523.inference import groups
from forecast_v523.labels import counts
from forecast_v523.replay import check, read_file
from forecast_v530.joint import categories, compare, scores
from forecast_v531.replay import features
from forecast_v536.replay import source, evaluate
from forecast_v536.score import scalar
from .cohort import DEST, screen
from .model import predict

SCREEN = "1336a9d9ff389f5249bc42214977419d7a5cb1568cc4b4434540e77c98eda1dc"


def lock(data, work):
    selected = screen(data)
    check(sha256(selected.to_csv(index=False).encode()).hexdigest()==SCREEN, "changed screen")
    meta = pd.read_csv(work/"idx19.csv", keep_default_na=False)
    pd.testing.assert_frame_equal(meta[selected.columns], selected)
    check(meta.status.eq("ok").all(), "unverified release metadata")
    meta = meta.drop(columns=["forecast_url","data_url"])
    versions = source(data)
    for r in meta.itertuples():
        if not r.update_time <= r.index_time < r.t0:
            meta.loc[r.Index,"status"] = "late_index"
            continue
        a, b = features(r, versions.loc[r.vid], work/"raw")
        check(a["lag"]==19, "wrong issue age")
    valid = meta.status.eq("ok")
    covered = counts(data, meta[valid])
    meta.loc[valid & ~meta.vid.isin(covered),"status"] = "coverage"
    check(len(covered)>0, "no covered issues")
    return meta


def inputs(r, raw):
    folder = raw/str(r.update_time)
    fd = read_file(folder/"forecast_data.json", r.data_sha256)
    f = read_file(folder/"forecast.json", r.forecast_sha256)
    origin = fd["mainshock"]["mainshock_time"]
    events = [x for x in read(fd, f, r.update_time)
              if x.time >= origin+3 and x.mag >= 2.95]
    ages = [(x.time-origin)/DAY for x in events]
    d = (fd["results"]["catalog_end_time"]-origin)/DAY
    return ages, sum(x.mag>=3.95 for x in events), d, (r.t0-origin)/DAY, f["model"]["parameters"]["Mcat"]


def paired(data, work, meta):
    forecasts = [predict(*inputs(r, work/"raw")) for r in meta.itertuples()]
    frame = evaluate(data, work, meta, True)
    check(list(frame.vid)==list(meta.vid), "release order")
    for arm in ("persistent","floor","nested"):
        pairs = np.stack([p[arm] for p in forecasts])
        for i in range(2):
            key = arm+str(i+3)
            if key in frame:
                np.testing.assert_allclose(frame[key], pairs[:,i], atol=1e-12, rtol=0)
            else:
                frame[key] = pairs[:,i]
    return frame


def summarize(d, panel):
    check(not d.empty and d.vid.is_unique and (d.y4<=d.y3).all(), "invalid labels")
    g = groups(d)
    y3, y4 = d.y3.to_numpy(int),d.y4.to_numpy(int)
    models = ("persistent","usgs","nested","adaptive","floor","half")
    probs = {}
    for arm in models:
        p, q = (d[arm+str(k)].to_numpy(float) for k in (3,4))
        probs[arm] = dict(joint=categories(p,q), M3=p, M4=q)
    for target, y in (("joint",y3+y4), ("M3",y3), ("M4",y4)):
        for model, ref in ([("persistent", k) for k in models[1:]] +
                           [("nested","usgs"),("adaptive","usgs")]):
            a, b = probs[model][target],probs[ref][target]
            row, = compare({"blend":a, ref:b}, y, g)
            dif = scores(a,y)[0]-scores(b,y)[0]
            if target=="joint":
                def logs(name):
                    return [scalar(u,v,k) for u,v,k in
                            zip(d[name+"3"],d[name+"4"],y,strict=True)]
                np.testing.assert_allclose(dif, np.subtract(logs(model),logs(ref)), atol=1e-12, rtol=0)
            loo = [math.exp(dif[g!=i].mean()) for i in np.unique(g) if (g!=i).any()]
            yield dict(panel=panel, target=target, model=model, m3_hits=y3.sum(), m4_hits=y4.sum(),
                       ceiling=math.exp(-row["reference_mean_log"]), active_nats=dif[y>0].sum(),
                       quiet_nats=dif[y==0].sum(), drop_low=min(loo, default=np.nan),
                       drop_high=max(loo, default=np.nan), **row)


def run(data, work, action):
    meta = lock(data, work)
    manifest = DEST/"manifest.csv"
    if action == "lock":
        meta.to_csv(manifest, index=False, mode="x")
        print(meta.status.value_counts())
        return
    pd.testing.assert_frame_equal(meta, pd.read_csv(manifest, keep_default_na=False))
    d = paired(data, work, meta[meta.status=="ok"])
    out = list(summarize(d, "all"))
    for k in ("early","2026"):
        out.extend(summarize(d[d.period==k], k))
    table = pd.DataFrame(out)
    path = DEST/"summary.csv"
    if action=="write":
        table.to_csv(path, index=False, mode="x")
    pd.testing.assert_frame_equal(table, pd.read_csv(path), atol=1e-10, rtol=1e-10)
    print(table.query("panel=='all' and target=='joint'").to_string(index=False))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("action", choices=["lock","write","verify"])
    args = parser.parse_args()
    run(args.data, args.work, args.action)
