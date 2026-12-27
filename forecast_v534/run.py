"""V5.34 target thinning with frozen M3 inputs, learner and ETAS functions."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from forecast_v527 import run as base
from forecast_v527.catalog import OUTPUT_SHA, require_hash

ROOT = Path(__file__).resolve().parents[1]
PINS = {"queries": "ceea5a8b80fe2f3b84e4480c9b7fa3a9b8f53ef0628f9e9fd4fe60cafeec6a97",
        "extended": "c08b9df364242c3f6bb30b0dc4bf78b504a85536e1dbf32a10605f2d95de8b77"}
PAIRS = [("quorum_lag", "delayed"), ("quorum_lag", "large"), ("delayed", "large")]
STREAMS = {"early": range(91421, 91425), "late": range(91425, 91429)}
TARGETS = [(3., 2.95), (3.5, 3.45), (4., 3.95)]


def align(tab, block, targets, q):
    """Pair strictly in stored order. A tiny tolerance covers timestamp serialization."""
    events = q[(q.y == 1) & (q.split != "train")]
    np.testing.assert_array_equal(events.split, tab.split.to_numpy()[block])
    np.testing.assert_array_equal(events.block, tab.block.to_numpy()[block])
    np.testing.assert_allclose(events.t, targets[0], atol=1e-11, rtol=0.)
    np.testing.assert_array_equal(events.la, targets[1])
    np.testing.assert_array_equal(events.lo, targets[2])
    if not ((events.w == 0) & (events.seed == 0)).all():
        raise ValueError("Invalid target weights")
    return events.quorum_lag.to_numpy()


def archive(folder, tab, block, targets):
    def read(name, cols=None):
        f = require_hash(folder/"ten"/"pool"/(name+".csv.gz"), PINS[name])
        return pd.read_csv(f, usecols=cols, float_precision="round_trip")
    q = read("queries")
    pred = read("extended", ["row", "quorum_lag"])
    np.testing.assert_array_equal(q.row, np.arange(len(q)))
    np.testing.assert_array_equal(q.row, pred.row)
    q["quorum_lag"] = pred.quorum_lag
    if not (np.isfinite(q.quorum_lag).all() and q.quorum_lag.gt(0).all() and q.y.isin([0, 1]).all()):
        raise ValueError("Invalid archived queries")
    factors = align(tab, block, targets, q)
    # Integrate the correction around the known M3 compensator. The four streams
    # represent quarters of the exposure, each sampled over its entire split.
    inc = np.zeros((len(tab), 4))
    for split, seeds in STREAMS.items():
        idx = np.flatnonzero(tab.split == split)
        controls = q[(q.split == split) & (q.y == 0)]
        total = tab.base_exposure.iloc[idx].sum()
        if set(controls.seed) != set(seeds) or not controls.w.gt(0).all():
            raise ValueError("Control stream coverage")
        for i, seed in enumerate(seeds):
            c = controls[controls.seed == seed]
            np.testing.assert_allclose(c.w.sum(), total/4, rtol=1e-11)
            b = c.block.to_numpy()
            if not (len(c) == round(15*total) and np.all((0 <= b) & (b < len(idx)))
                    and np.all(tab.start.to_numpy()[idx[b]] <= c.t)
                    and np.all(c.t < tab.end.to_numpy()[idx[b]])):
                raise ValueError("Unmatched control block")
            inc[idx,i] = np.bincount(b, weights=4*c.w*(c.quorum_lag-1), minlength=len(idx))
    return factors, tab.base_exposure.to_numpy()[:,None]+inc


def thin(mag, val, cutoff, block, rates, charges):
    """Thin in both reward and integral, leaving the query history unchanged."""
    keep = mag >= cutoff
    fraction = keep[val].mean()
    if not 0 < fraction <= 1:
        raise ValueError("No calibration exceedances")
    n = len(charges["delayed"])
    counts = np.bincount(block[keep], minlength=n)
    table = dict(events=counts)
    for arm, rate in rates.items():
        reward = np.bincount(block[keep], weights=np.log(fraction*rate[keep]), minlength=n)
        table[arm+"_charge"] = fraction*charges[arm]
        table[arm] = reward-table[arm+"_charge"]
    return fraction, pd.DataFrame(table)


def run(events, folder, write=False):
    tab, sources, targets, block, charge = base.inputs(events)
    raw = pd.read_csv(require_hash(events, OUTPUT_SHA), float_precision="round_trip")
    raw = raw[(raw.m >= 2.95) & (raw.t >= tab.start.iloc[0]) & (raw.t < tab.end.iloc[-1])]
    if not raw.t.is_unique:
        raise ValueError("Ambiguous event ordering")
    np.testing.assert_array_equal(raw.t, targets[0])
    m = raw.m.to_numpy()
    val = tab.split.eq("val").to_numpy()
    train = val[block]
    if not (train.sum() == 2063 and tab.end[val].max() == tab.start[~val].min() == 14244):
        raise ValueError("Changed calibration period")
    factors, streams = archive(folder, tab, block, targets)
    x = base.design(sources, targets, 2)
    check, delayed = base.score(tab, block, charge, x)
    large = base.fit(x[train,:2], charge[val,:2].sum(axis=0))
    regional = x[:,:2].sum(axis=1)
    np.testing.assert_allclose(check.regional_reward, tab.base_reward, atol=1e-6, rtol=0.)
    np.testing.assert_allclose(check.regional_charge, tab.base_exposure, atol=1e-6, rtol=0.)
    rates = dict(quorum_lag=regional*factors, delayed=x@delayed, large=x[:,:2]@large)
    charges = dict(quorum_lag=streams.mean(axis=1), delayed=charge@delayed, large=charge[:,:2]@large)
    result, ledger = [], []
    for target, cutoff in TARGETS:
        f, d = thin(m, train, cutoff, block, rates, charges)
        d = pd.concat([tab[["split","block","start","end"]], d], axis=1)
        d = d.loc[~val].copy()
        d.insert(0, "target", target)
        d.insert(1, "fraction", f)
        if target == 3:
            np.testing.assert_array_equal(d.events, tab.loc[~val,"events"])
            for arm in rates:
                np.testing.assert_allclose(d[arm], check.loc[~val,arm], atol=1e-6, rtol=0.)
        ledger.append(d)
        for row in base.contrasts(d, PAIRS).to_dict("records"):
            idx = (tab.split == row["split"]).to_numpy()
            single = {}
            if row["model"] == "quorum_lag":
                for i in range(4):
                    delta = f*(charges["quorum_lag"][idx]-streams[idx,i]).sum()
                    single["stream"+str(i+1)] = np.exp((row["nats"]+delta)/row["events"])
            result.append(dict(target=target, fraction=f, **row, **single))
    out = pd.DataFrame(result)
    old = pd.read_csv(ROOT/"results/v5.27/summary.csv")
    pd.testing.assert_frame_equal(out.loc[out.target == 3,old.columns],old,
                                  check_dtype=False,rtol=2e-8,atol=2e-7)
    dest = ROOT/"results/v5.34"
    base.save(pd.concat(ledger, ignore_index=True),dest/"blocks.csv",write)
    base.save(out,dest/"summary.csv",write)
    print(out.to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("events",type=Path,help="V5.27 events.csv built outside the checkout")
    p.add_argument("folder",type=Path,help="Directory containing the private ten/pool archive")
    p.add_argument("--write",action="store_true")
    args = p.parse_args()
    run(args.events,args.folder,args.write)
