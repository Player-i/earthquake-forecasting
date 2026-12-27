"""Recorded-M4 forecasts by thinning the fixed V5.23 M3 process."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from forecast_v523 import inference
from forecast_v526.analyze import records

DEST = Path(__file__).resolve().parents[1]/"results/v5.29"
MODELS = ("nested", "fixed", "prior", "no_mcat")


def predictions(d):
    """Only elapsed times, threshold, issued M3/M4 counts and Mcat enter."""
    values = d[["d","s","threshold","n3","n4","mcat"]].to_numpy(float)
    age, start, threshold, n3, n4, mc = values.T
    if (not np.isfinite(values).all() or (age <= 0).any() or (age > start).any()
            or (n3 < n4).any() or (n4 < 0).any() or (n3 % 1 != 0).any()
            or (n4 % 1 != 0).any() or not np.isin(threshold, [3,4]).all()):
        raise ValueError("Invalid timing, target or nested counts")
    rate = 2 + np.log1p(age/.05)
    future = np.log1p(7/(start+.05))
    # For M3 retain all events. For M4, use a fixed estimate of the
    # recorded M4 fraction given the recorded M3 count from this history.
    def thinning(q):
        factor = np.where(threshold == 3, 1., q)
        return -np.expm1(-(n3+.25)*np.log1p(factor*future/rate))

    q0 = 10.**(np.maximum(3., mc)-np.maximum(4., mc))
    prior = .5*(.1+q0)
    return dict(nested=thinning((n4+2*prior)/(n3+2)),
                fixed=thinning(.1), prior=thinning(prior),
                no_mcat=thinning((n4+.2)/(n3+2)))


def prepare(d):
    """Align the two thresholds before forecasting. No sequence filtering."""
    d = d.sort_values(["panel","t0","vid","threshold"]).reset_index(drop=True)
    if (d.empty or d.duplicated(["vid","threshold"]).any() or not d.days.eq(7).all()
            or not d.threshold.isin([3,4]).all() or not d.y.isin([0,1]).all()
            or not d.p.between(0,1).all()):
        raise ValueError("Missing, repeated or invalid weekly record")
    key = ["panel","vid","t0","d","s","lat","lon","radius","mcat"]
    a, b = [d[d.threshold==m].reset_index(drop=True) for m in [3,4]]
    if not a[key].equals(b[key]) or (b.y>a.y).any():
        raise ValueError("Unpaired labels or metadata")
    d["n3"] = a.n.to_numpy().repeat(2)
    d["n4"] = b.n.to_numpy().repeat(2)
    d["component"] = -1
    for _, panel in a.groupby("panel"):
        d.loc[d.panel == panel.panel.iloc[0], "component"] = inference.groups(panel).repeat(2)
    d["gamma"] = inference.predictions(d)["gamma"]
    for model, p in predictions(d).items():
        d[model] = p
        np.testing.assert_allclose(p[::2], d.gamma.iloc[::2], rtol=0, atol=1e-12)
        if (p[1::2] > p[::2]).any():
            raise ValueError("M4 forecast exceeds M3")
    return d


def paired(data):
    """Return one row per threshold per issue, retaining both outcomes."""
    frame = prepare(pd.DataFrame(r for r in records(data) if r["days"]==7))
    if frame.groupby("panel").size().to_dict() != {"early":170, "test":134}:
        raise ValueError("Incomplete V5.23 panel")
    return frame


def contrast(d, model, reference):
    _, ids = np.unique(d.component, return_inverse=True)
    sizes = np.bincount(ids)
    draws = np.random.default_rng(529).integers(len(sizes),size=(10000,len(sizes)))
    totals = sizes[draws].sum(axis=1)
    hit = d.y.to_numpy(bool)

    def scores(name):
        p = np.clip(d[name].to_numpy(),1e-6,1-1e-6)
        return np.where(hit, np.log(p), np.log1p(-p)), (p-hit)**2

    def interval(x):
        sums = np.bincount(ids, weights=x)
        return np.percentile(sums[draws].sum(axis=1)/totals,[2.5,97.5])

    key = "p" if reference == "usgs" else reference
    m, b = scores(model)
    r, b0 = scores(key)
    delta = m-r
    lo, hi = np.exp(interval(delta))
    blo, bhi = interval(b-b0)
    return dict(model=model,reference=reference,sequences=len(d),groups=len(sizes),
                hits=int(hit.sum()),expected=d[model].sum(),reference_expected=d[key].sum(),
                hit_nats=delta[hit].sum(),quiet_nats=delta[~hit].sum(),
                delta_nats=delta.sum(),gain=np.exp(delta.mean()),low=lo,high=hi,
                brier=b.mean(),reference_brier=b0.mean(),brier_delta=(b-b0).mean(),
                brier_low=blo,brier_high=bhi)


def summarize(d):
    rows = []
    for (panel,threshold), frame in d.groupby(["panel","threshold"]):
        for name, part in (("all",frame),("above4",frame[frame.mcat>4]),
                           ("at_or_below4",frame[frame.mcat<=4])):
            if part.empty:
                continue
            for model in (MODELS if threshold==4 else ("nested",)):
                for ref in ("usgs","gamma"):
                    rows.append(dict(panel=panel,threshold=threshold,stratum=name,
                                     **contrast(part,model,ref)))
    return pd.DataFrame(rows)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    parser.add_argument("--write",action="store_true")
    args = parser.parse_args()
    table = summarize(paired(args.data))
    path = DEST / "summary.csv"
    if args.write:
        DEST.mkdir(parents=True,exist_ok=True)
        table.to_csv(path,index=False,mode="x")
    pd.testing.assert_frame_equal(table,pd.read_csv(path),atol=1e-10,rtol=1e-10)
    print(table.query("stratum=='all' and threshold==4").to_string(index=False))
