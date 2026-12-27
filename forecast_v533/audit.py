"""Check reported gains and paired intervals from Git alone. No forecasting imports."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

RESULTS = Path(__file__).resolve().parents[1]/"results"


def recompute(delta,counts):
    # Precompute each possible circular segment sum, including the last partial length.
    d,n = np.asarray(delta),np.asarray(counts)
    size = len(n)
    g = np.random.default_rng(527)
    values = [d.sum(),np.exp(d.sum()/n.sum())]
    for k in [2,6]:
        times,rem = divmod(size,k)
        seeds = g.integers(size,size=(10000,times+int(rem>0)))
        def roll(x):
            partial = np.array([np.roll(x,-i) for i in range(k)]).cumsum(axis=0)
            total = partial[-1,seeds[:,:times]].sum(axis=1)
            if rem:
                total += partial[rem-1,seeds[:,-1]]
            return total
        num,den = roll(d),roll(n)
        keep = den>0
        values.extend(np.percentile(np.exp(num[keep]/den[keep]),[2.5,97.5]))
    return values


def archived(root):
    from hashlib import sha256
    for region,source,digest in [
        ("nz","ten/nz/results/ledger.csv","9871e63bded899d16c3014ae4a5636799528236d661f99c45b5154baef0b7537"),
        ("china","ten/overseas/results/blocks.csv","30e84686af53e49a013c5f702d7c5717f2fff0ac36ab639c349c29059e55e52d")]:
        path = root/source
        if sha256(path.read_bytes()).hexdigest()!=digest:
            raise ValueError("Changed archive")
        f = pd.read_csv(path)
        b = pd.read_csv(RESULTS/"v5.33"/(region+"_blocks.csv"))
        for col,stream in zip(["learner","second"],["dense","primary"] if region=="china"
                              else ["primary","dense"]):
            if region=="nz":
                d = f[f.stream==stream]
                score = d.regional+d.late_joint_reward+d.control_mass-d.late_joint_mass
            else:
                d = f[(f.draw==stream)&(f.model=="lag1")]
                score = (d.regional+d.log_factor+d.events*np.log(d.scale)
                         +d.control_mass-d.learned_mass*d.scale)
            np.testing.assert_array_equal(d.start,b.start)
            np.testing.assert_allclose(score,b[col],rtol=0,atol=1e-7)


def audit():
    checked = 0
    for region in ["nz","china","california"]:
        ca = region=="california"
        prefix = (RESULTS/"v5.34" if ca else RESULTS/"v5.33")
        name = "" if ca else region+"_"
        b = pd.read_csv(prefix/(name+"blocks.csv"))
        for r in pd.read_csv(prefix/(name+"summary.csv")).itertuples():
            d = b[(b.target==r.target)&(b.split==r.split)] if ca else b
            np.testing.assert_array_equal(d.start.to_numpy()[1:],d.end.to_numpy()[:-1])
            if d.events.sum()!=r.events:
                raise ValueError("Count mismatch")
            vals = recompute(d[r.model]-d[r.reference],d.events)
            np.testing.assert_allclose(vals,[r.nats,r.gain,r.lo2,r.hi2,r.lo6,r.hi6],atol=2e-7,rtol=1e-9)
            checked+=1
    if checked!=30:
        raise ValueError("Missing comparison")
    return checked


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--archive",type=Path)
    args = p.parse_args()
    if args.archive is not None:
        archived(args.archive)
    print(audit(),"paired comparisons verified")
