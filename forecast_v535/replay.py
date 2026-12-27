"""Compare archived USGS products with a frozen, fixed-window challenger."""
import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

from forecast_v523 import inference, labels, replay
from forecast_v529.model import paired
from forecast_v530.joint import categories, compare
from .select import DEST, select


def authenticate(data,folder,selected):
    versions = pd.read_csv(labels.checked(data,"versions_qc.csv.gz"),low_memory=False,
                           float_precision="round_trip").set_index("vid",verify_integrity=True)
    rows = []
    for r in selected.itertuples():
        v = versions.loc[r.vid]
        f = replay.read_file(folder/str(r.update_time)/"forecast_data.json",r.data_sha256)
        m = f["mainshock"]
        np.testing.assert_allclose([m["mainshock_lat"],m["mainshock_lon"],m["mainshock_mag"]],
                                   [v.ms_lat,v.ms_lon,v.ms_mag],atol=1e-8,rtol=0)
        replay.check("SphRegionCircle" in f["parameters"]["aftershock_search_region"],
                     "unsupported region")
        rows.extend(replay.features(r,v,folder))
    fields = ["vid","threshold"]
    product = pd.DataFrame(rows).set_index(fields,verify_integrity=True).sort_index()
    archive = paired(data)
    frame = archive[archive.vid.isin(selected.vid)].set_index(fields,verify_integrity=True).sort_index()
    pd.testing.assert_frame_equal(product,frame[product.columns],check_dtype=False,rtol=0,atol=1e-9)
    return frame.reset_index().merge(selected[["vid","panel","state","box"]],
                                     on=["vid","panel"],validate="many_to_one")


def scalar(a,b):
    """Direct predictive mass ratio from the issued counts and times."""
    def mass(p3,p4,k):
        p = [max(1e-6,v) for v in [1-p3,p3-p4,p4]]
        return p[k]/math.fsum(p)
    rate = 2+math.log((a.d+.05)/.05)
    exposure = math.log((a.s+7.05)/(a.s+.05))
    share = (b.n+.1+10**(min(4.,max(a.mcat,3.))-4))/(a.n+2)
    def prob(fraction):
        return 1-(rate/(rate+exposure*fraction))**(a.n+.25)
    k = int(a.y)+int(b.y)
    return math.log(mass(prob(1.),prob(share),k)/mass(a.p,b.p,k))


def summarize(frame):
    result = []
    for scope in ("state","box"):
        for panel in ("test","early"):
            d = frame[frame[scope] & (frame.panel==panel)]
            a,b = [d[d.threshold==m].sort_values("vid").reset_index(drop=True) for m in (3,4)]
            keys = ["vid","t0","d","s","mcat","lat","lon","radius"]
            if a.empty or not a[keys].equals(b[keys]) or (a.y<b.y).any() or not a.vid.is_unique:
                raise ValueError("Missing or inconsistent threshold pair")
            groups = inference.groups(a)
            y,z = a.y.to_numpy(int),b.y.to_numpy(int)
            def record(model,target,p,ref,truth):
                row, = compare({"blend":p,"usgs":ref},truth,groups)
                result.append(dict(scope=scope,panel=panel,target=target,model=model,
                                   m3_hits=y.sum(),m4_hits=z.sum(),
                                   ceiling=math.exp(-row["reference_mean_log"]),**row))
                return row
            for model in ["standalone","blend","gamma"]:
                p3,p4 = [(x.gamma if model=="gamma" else (x.p+x.nested)/2 if model=="blend"
                          else x.nested).to_numpy() for x in [a,b]]
                if model!="gamma":
                    row = record(model,"joint",categories(p3,p4),
                                 categories(a.p.to_numpy(),b.p.to_numpy()),y+z)
                    if model=="standalone":
                        diff = math.fsum(scalar(r,s) for r,s in zip(a.itertuples(),b.itertuples(),strict=True))
                        np.testing.assert_allclose(row["delta_nats"],diff,rtol=0,atol=1e-10)
                record(model,"M3",p3,a.p.to_numpy(),y)
                record(model,"M4",p4,b.p.to_numpy(),z)
    return pd.DataFrame(result)


def run(data,cache,write=False):
    m = select(data,cache/"states.zip")
    pd.testing.assert_frame_equal(m,pd.read_csv(DEST/"manifest.csv"))
    checked = authenticate(data,cache/"raw",m)
    replay.check(len(checked)==2*len(m),"Missing version")
    result = summarize(checked)
    path = DEST/"summary.csv"
    if write:
        result.to_csv(path,index=False,mode="x")
    pd.testing.assert_frame_equal(result,pd.read_csv(path),rtol=1e-10,atol=1e-10)
    return result


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data",type=Path)
    p.add_argument("cache",type=Path)
    p.add_argument("--write",action="store_true")
    args = p.parse_args()
    result = run(args.data,args.cache,args.write)
    print(result.query("model=='standalone' or target=='joint'")[
        "scope panel target model sequences groups m3_hits m4_hits gain low high brier reference_brier ceiling".split()
        ].round(4).to_string(index=False))
