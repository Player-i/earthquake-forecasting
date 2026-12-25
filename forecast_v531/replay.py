"""Verify issue-time metadata and product bytes before unlocking V5.31 scores."""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from forecast_v523 import decoder, labels
from forecast_v523.cohort import DAY
from forecast_v523.replay import check, read_file
from forecast_v529.model import prepare
from .cohort import candidates, ROOT
from .score import summarize

DEST = ROOT/"results/v5.31"
COHORT = "7c7553a92fe6b4d91436916b76e8fa7897c4fa06c4cc194605af5de556852087"


def features(row, v, cache):
    t = row.t0
    check(row.update_time <= row.index_time < t, "late_index")
    folder = cache/str(row.update_time)
    f = read_file(folder/"forecast.json",row.forecast_sha256)
    fd = read_file(folder/"forecast_data.json",row.data_sha256)
    origin = fd["mainshock"]["mainshock_time"]
    end = fd["results"]["catalog_end_time"]
    lag = (f["creationTime"]-origin)/DAY
    check(origin==v.ms_time and end==v.cat_end and
          origin < end <= f["creationTime"] == v.creation_time <= row.update_time and
          7 < lag <= 180, "clock mismatch")
    check(f["model"]["name"]==v.model_name,"model mismatch")
    decoder.read(fd,f,row.update_time)
    params = fd["parameters"]
    circle = params["aftershock_search_region"]
    lat,lon = circle["center"]["lat"],circle["center"]["lon"]
    check("SphRegionCircle" in circle and circle["radius"]>0, "unsupported geometry")
    np.testing.assert_allclose([lat,lon,circle["radius"],params["min_depth"],params["max_depth"]],
                               [v.reg_lat,v.reg_lon,v.reg_radius,v.min_depth,v.max_depth],
                               rtol=0,atol=1e-8)
    w, = [x for x in f["forecast"] if x["timeStart"]==t and x["timeEnd"]==t+7*DAY]
    out = []
    for level in (3,4):
        p, = [b["probability"] for b in w["bins"] if b["magnitude"]==level]
        n, = [b["count"] for b in f["observations"] if b["magnitude"]==level]
        check(0 <= p <= 1 and n>=0, "invalid input")
        out.append(dict(panel="all",vid=row.vid,t0=t,days=7,threshold=level,lat=lat,lon=lon,
                        radius=circle["radius"],p=p,n=n,d=(end-origin)/DAY,s=(t-origin)/DAY,
                        lag=lag,mcat=f["model"]["parameters"]["Mcat"]))
    return out


def lock(data,cache):
    screen = candidates(data).reset_index(drop=True)
    check(sha256(screen.to_csv(index=False).encode()).hexdigest()==COHORT,"cohort changed")
    meta = pd.read_csv(cache/"index.csv", keep_default_na=False)
    pd.testing.assert_frame_equal(meta[screen.columns],screen)
    source = pd.read_csv(labels.checked(data,"versions_qc.csv.gz"),float_precision="round_trip",
                         low_memory=False).set_index("vid",verify_integrity=True)
    rows = []
    for r in meta.itertuples():
        if r.status!="ok":
            continue
        if not r.update_time <= int(r.index_time) < r.t0:
            meta.loc[r.Index,"status"] = "late_index"
            continue
        try:
            rows.extend(features(r,source.loc[r.vid],cache/"products"))
        except FileNotFoundError:
            meta.loc[r.Index,"status"] = "missing_product"
    counts = labels.counts(data, meta[meta.status=="ok"])
    meta.loc[meta.status.eq("ok") & ~meta.vid.isin(counts),"status"] = "coverage"
    return meta.drop(columns=["forecast_url","data_url"]),rows,counts


def run(data,cache,action):
    meta,rows,counts = lock(data,cache)
    path = DEST/"manifest.csv"
    if action=="lock":
        DEST.mkdir(parents=True,exist_ok=True)
        meta.to_csv(path,index=False,mode="x")
        print(meta.status.value_counts())
        return
    pd.testing.assert_frame_equal(meta,pd.read_csv(path,keep_default_na=False))
    raw = pd.read_csv(labels.checked(data,"scored.csv.gz"),float_precision="round_trip",
                      usecols="vid kind label mag above_main t0 t1 N hit prob complete".split())
    source = raw[(raw.kind=="issued") & (raw.label=="1 Week") & ~raw.above_main &
                 raw.vid.isin(counts) & raw.mag.isin([3,4])].set_index(["vid","mag"],verify_integrity=True)
    paired = []
    for r in rows:
        vid, level = r["vid"],r["threshold"]
        if vid not in counts:
            continue
        n = counts[vid][level-3]
        v = source.loc[(vid,level)]
        check(v.complete and v.t0==r["t0"] and v.t1==r["t0"]+7*DAY and
              v.N==n and v.hit==int(n>0) and abs(v.prob-r["p"])<1e-12,"verification mismatch")
        paired.append(dict(r,y=int(n>0)))
    check(len(paired)==2*len(counts)>0,"missing pairs")
    result = summarize(prepare(pd.DataFrame(paired)))
    path = DEST/"summary.csv"
    if action=="write":
        result.to_csv(path,index=False,mode="x")
    pd.testing.assert_frame_equal(result,pd.read_csv(path),atol=1e-10,rtol=1e-10)
    print(result.query("stratum=='all' or model=='blend'").to_string(index=False))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    parser.add_argument("cache",type=Path)
    parser.add_argument("action",choices=["lock","verify","write"])
    args = parser.parse_args()
    run(args.data,args.cache,args.action)
