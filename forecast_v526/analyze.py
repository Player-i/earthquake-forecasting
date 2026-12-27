"""Where do the issued OAF and V5.23 probability scores differ?"""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

from forecast_v523 import inference, labels
from forecast_v523.cohort import DAY

ROOT = Path(__file__).resolve().parents[1] / "results"
PREVIOUS = ROOT / "v5.23"
DEST = ROOT / "v5.26"


def pinned(path, digest):
    if sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Changed source {path.name}")
    return pd.read_csv(path, float_precision="round_trip")


def records(data):
    selected = pinned(PREVIOUS / "manifest.csv",
                      "9e7349cb882d7b24610ccffb59c59c136ceb107ace7a1495975864c97b4c0d60")
    if not (selected.status.eq("ok").all() and selected.event.is_unique and
            (selected.update_time <= selected.index_time).all() and
            (selected.index_time < selected.t0).all()):
        raise ValueError("Invalid release chronology")
    dates = pd.to_datetime(selected.t0, unit="ms", utc=True)
    selected["panel"] = np.select(
        [(dates >= "2024-12-01") & (dates < "2025-12-01"),
         (dates >= "2026-01-01") & (dates < "2026-10-01")],
        ["early", "test"], default="embargo")
    cohort = selected[selected.panel != "embargo"].copy()
    versions = pd.read_csv(labels.checked(data, "versions_qc.csv.gz"),
                           float_precision="round_trip", low_memory=False)
    params = pinned(data / "version_params.csv.gz",
                    "39643ef67eb53696e8cf7d262a3f4322f973ef4bf133940af95ce8cdaf6ca9be")
    cohort = cohort.merge(versions, on=["vid","event","source","code","update_time"],
                          validate="one_to_one").merge(
        params[["vid","Mcat_fc"]], on="vid", validate="one_to_one")
    if cohort.panel.value_counts().to_dict() != {"early": 85, "test": 67}:
        raise ValueError("Incomplete panels")
    if not ((cohort.ms_time < cohort.cat_end) & (cohort.cat_end <= cohort.creation_time)
            & (cohort.creation_time <= cohort.update_time)).all():
        raise ValueError("Invalid catalog cutoff")
    check = pd.read_csv(labels.checked(data, "scored.csv.gz"), usecols=[
        "vid","t0","t1","label","kind","above_main","mag","N","hit","prob","complete"],
        float_precision="round_trip")
    use = check[(check.kind=="issued") & ~check.above_main & check.mag.isin([3.,4.])
                & check.label.isin(["1 Week","1 Day"]) & check.vid.isin(cohort.vid)]
    if (len(use)!=4*len(cohort) or use.duplicated(["vid","mag","label"]).any()
            or not use.complete.all() or not use.prob.between(0,1).all()):
        raise ValueError("Missing or ambiguous verification")
    source = use.set_index(["vid","label","mag"])
    # V5.23 enforces the verification vintage, 28-day maturity margin, spatial
    # query coverage, depth bounds, circle type and mainshock exclusions.
    weekly = labels.counts(data, cohort)
    if len(weekly) != len(cohort):
        raise ValueError("Incomplete weekly coverage")
    catalog = pd.read_csv(labels.checked(data, "comcat_region_extracts.csv.gz"),
                          float_precision="round_trip")
    t = pd.to_datetime(catalog.time, utc=True, format="ISO8601")
    catalog["ms"] = (t-pd.Timestamp("1970-01-01",tz="UTC")) // pd.Timedelta(milliseconds=1)
    by_event = dict(iter(catalog.groupby("query_event")))
    for v in cohort.itertuples():
        obs = json.loads(v.obs)
        rows = by_event[v.event]
        day = labels.count_window(rows[rows.ms < v.t0 + DAY], v, v.t0)
        if day is None:
            raise ValueError("Incomplete daily catalog")
        for horizon, label in ((7,"1 Week"),(1,"1 Day")):
            pair = weekly[v.vid] if horizon == 7 else day
            for m, count in zip((3,4),pair,strict=True):
                r = source.loc[(v.vid,label,m)]
                if (r.t0!=v.t0 or r.t1!=v.t0+horizon*DAY or count!=r.N
                        or int(count>0)!=r.hit):
                    raise ValueError("Unmatched outcome or window")
                n, = (b["count"] for b in obs if b["magnitude"]==m)
                yield dict(panel=v.panel, vid=v.vid, days=horizon, threshold=m,
                           t0=v.t0, lat=v.reg_lat, lon=v.reg_lon, radius=v.reg_radius,
                           d=(v.cat_end-v.ms_time)/DAY, s=(v.t0-v.ms_time)/DAY,
                           p=r.prob, n=n, y=int(count>0), mcat=v.Mcat_fc, main=v.magMain,
                           lag=v.creation_time-v.ms_time, ms_lat=v.ms_lat, ms_lon=v.ms_lon)


def partitions(d):
    yield "all", d
    for name, flag in (
        ("mcat_gt_target", d.mcat>d.threshold),
        ("main_ge6", d.main>=6),
        ("prior_nonzero", d.n>0),
        ("lag48", d.lag==2*DAY),
        ("us_box", d.ms_lat.between(24,50) & d.ms_lon.between(-125,-66)),
    ):
        for state, mask in (("yes",flag),("no",~flag)):
            if mask.any():
                yield name+"_"+state, d[mask]


def probability(d, days):
    if days == 7:
        return inference.predictions(d)["gamma"]
    if days != 1:
        raise ValueError("Unregistered horizon")
    exposure = np.log1p(days/(d.s.to_numpy()+.05))
    rate = 2+np.log1p(d.d.to_numpy()/.05)
    shape = d.n.to_numpy()+.25*10.**(3-d.threshold.to_numpy())
    return -np.expm1(-shape*np.log1p(exposure/rate))


def attribution(d, days):
    pred, ref = probability(d, days), d.p.to_numpy()
    hit = d.y.to_numpy()==1
    z, inverse = np.unique(d.component, return_inverse=True)
    samples = np.random.default_rng(523).integers(len(z), size=(10000,len(z)))
    sample_size = np.bincount(inverse)[samples].sum(axis=1)

    def interval(x):
        grouped = np.bincount(inverse, weights=x)
        return np.percentile(grouped[samples].sum(axis=1)/sample_size,[2.5,97.5])

    def scores(p):
        q = np.clip(p,1e-6,1-1e-6)
        return np.where(hit,np.log(q),np.log1p(-q)), (q-hit)**2

    a, b = scores(pred)
    c, e = scores(ref)
    delta = a-c
    low, high = np.exp(interval(delta))
    blo, bhi = interval(b-e)
    return dict(sequences=len(d), groups=len(z), hits=hit.sum(), expected=pred.sum(),
                usgs_expected=ref.sum(), hit_nats=delta[hit].sum(), quiet_nats=delta[~hit].sum(),
                delta_nats=delta.sum(), nats_per_case=delta.mean(),
                gain=np.exp(delta.mean()), low=low, high=high,
                brier=b.mean(), usgs_brier=e.mean(), brier_delta=(b-e).mean(),
                brier_low=blo, brier_high=bhi)


def analyze(data):
    frame = pd.DataFrame(records(data))
    if not np.isfinite(frame.drop(columns=["vid","panel"]).to_numpy(float)).all():
        raise ValueError("Missing forecast covariate")
    out = []
    for (panel,days,m), d in frame.groupby(["panel","days","threshold"]):
        d = d.sort_values(["t0","vid"]).reset_index(drop=True)
        d["component"] = inference.groups(d)
        for name, part in partitions(d):
            out.append(dict(panel=panel, days=days, threshold=m, stratum=name,
                            **attribution(part,days)))
    return pd.DataFrame(out)


def verify(table):
    old = pinned(PREVIOUS / "summary.csv",
                 "5f810945801be5a91a22a07195a81ff60b9882e591b1884e8e192c54ccadd70a")
    kept = old[(old.model=="gamma") & old.panel.isin(["early","test"])]
    keys = ["panel","threshold"]
    now = table[(table.days==7)&(table.stratum=="all")]
    cols = list(set(kept.columns).intersection(now.columns)-set(keys))
    np.testing.assert_allclose(kept.set_index(keys).sort_index()[cols],
                               now.set_index(keys).sort_index()[cols],rtol=0,atol=1e-10)
    np.testing.assert_allclose(table.hit_nats+table.quiet_nats,table.delta_nats,atol=1e-10)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("--write",action="store_true")
    args = p.parse_args()
    table = analyze(args.data)
    verify(table)
    path = DEST/"summary.csv"
    if args.write:
        DEST.mkdir(parents=True,exist_ok=True)
        table.to_csv(path,index=False,mode="x")
    pd.testing.assert_frame_equal(table,pd.read_csv(path),rtol=1e-10,atol=1e-10)
    print(table[table.stratum=="all"].to_string(index=False))
