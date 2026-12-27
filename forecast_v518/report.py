"""Recompute paired count-only log likelihood contrasts from pinned inputs."""
import argparse
from hashlib import sha256
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from . import independent as audit
from .releases import inputs

DEST = audit.RESULTS/"v5.18"


def blocks(n):
    starts = np.random.default_rng(1).integers(n,size=(2000,(n+1)//2))
    return ((starts[:,:,None]+np.arange(2))%n).reshape(2000,-1)[:,:n]


def contrast(n, q, s, control):
    return n*np.log(s/control) - (s-control)*q


def year_panel(folder,year):
    counts = pd.read_csv(folder/"counts.csv").set_index("issue")
    path = audit.RESULTS/f"v5.16/{year}.csv"
    if sha256(path.read_bytes()).hexdigest() != audit.SOURCES[year][-1]:
        raise ValueError("Wrong daily ledger")
    dates = pd.DataFrame(inputs(year)).set_index("issue")
    data = pd.read_csv(path,float_precision="round_trip")
    results = []
    for side in audit.SIDES:
        days = data[data.side==side].set_index("issue")
        stamps = dates.utc.to_numpy()
        if side == "early":
            stamps = stamps[::7].repeat(7)
        if not days.index.equals(dates.index) or not np.array_equal(days.snapshot,stamps):
            raise ValueError("Wrong history or date")
        days = days.join(counts,validate="one_to_one")
        if not days.annual.equals(days.events):
            raise ValueError("Annual reports mismatch")
        for panel in (["all","intact"] if year==2025 else ["all"]):
            v = days if panel=="all" else days.loc[~days.index.to_series().between("2025-02-16","2025-02-22")]
            ix = blocks(len(v)//7)
            def totals(values):
                weekly = values.reshape(-1,7).sum(axis=1)
                return weekly.sum(),weekly[ix].sum(axis=1)

            for stream,control in product(audit.STREAMS,audit.CONTROLS):
                scale = v["repeat_scale" if stream=="repeat" else "v510_scale"].to_numpy()
                mu = v[stream+"_exposure"].to_numpy()
                q = mu/scale
                c = audit.CONTROLS[control]
                for key in audit.DEADLINES:
                    n = v[key].to_numpy()
                    delta = contrast(n,q,scale,c)
                    events,den = totals(n)
                    diff,num = totals(delta)
                    keep = den>0
                    low,high = np.percentile(np.exp(num[keep]/den[keep]),[2.5,97.5])
                    shift,draws = totals((n-v.annual.to_numpy())*np.log(scale/c))
                    a,b = np.percentile(draws,[2.5,97.5])
                    results.append(dict(panel=f"{year}_{panel}",side=side,deadline=key,
                                        stream=stream,control=control,weeks=len(v)//7,
                                        events=int(events),expected=mu.sum(),reference_expected=q.sum()*c,
                                        delta_nats=diff,gain=np.exp(diff/events),low=low,high=high,
                                        omitted=int((~keep).sum()),shift_vs_annual=shift,
                                        shift_low=a,shift_high=b))
    return pd.DataFrame(results)


def report(folder=DEST,write=False):
    summary = pd.concat([year_panel(folder,y) for y in audit.SOURCES],ignore_index=True)
    source = audit.RESULTS/"v5.16/summary.csv"
    if sha256(source.read_bytes()).hexdigest() != "d33ca3a33e7f4e6213a45fcd2abdb8265dd0b05bc0602d4f595f285c7390f41b":
        raise ValueError("Changed reference summary")
    prior = pd.read_csv(source).set_index(["panel","contrast","reference"])
    for r in summary.query("stream=='v510' and deadline=='annual'").itertuples():
        p = prior.loc[(r.panel,r.side,r.control)]
        np.testing.assert_allclose([r.delta_nats,r.gain,r.low,r.high],
                                   [p.delta_nats,p.gain,p.low,p.high],atol=1e-10,rtol=0)
    path = folder/"summary.csv"
    if write:
        summary.to_csv(path,index=False,mode="x")
    pd.testing.assert_frame_equal(summary,pd.read_csv(path),atol=1e-10,rtol=1e-10)
    audit.audit(folder)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder",type=Path,default=DEST)
    p.add_argument("--write",action="store_true")
    args = p.parse_args()
    s = report(args.folder,args.write)
    print(s.query("side=='late' and stream=='v510' and control=='fixed_095'").to_string(index=False))
