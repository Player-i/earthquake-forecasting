"""Regional M3 ETAS with a causally delayed second set of triggering sources."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from forecast_v4.npp import npp
from .catalog import OUTPUT_SHA, require_hash
from .stats import paired

HERE = Path(__file__).resolve().parent
ROOT = Path(npp.REPO_ROOT)
LAG = 1 + 1.e-6/86400
POLY = np.array([[32.,-122.],[37.,-122.],[37.,-114.],[32.,-114.]])
AREA = npp.RE**2 * np.radians(8.) * np.diff(np.sin(np.radians([32.,37.])))[0]
REF = "05a2e46efb076f0b9d1e209a9b24969affb370a6dbddcef9ef4d4eef4c2c3d47"
MAN = "759aa353ff2019dfa41c89ae67ab24cceac79553b9cc0b0786002b789ed09e5b"


def shifted(theta, lag):
    """At availability plus u evaluate the origin kernel at u+lag."""
    return dict(theta, log10_c=np.log10(10**theta["log10_c"]+lag),
                log10_k0=theta["log10_k0"]-lag/(10**theta["log10_tau"]*np.log(10.)))


def bases(events):
    manifest = require_hash(ROOT/"results/v5.2/manifest.json", MAN)
    tasks = json.loads(manifest.read_text())["tasks"]
    sources = []
    for large, name, lag in [(True,"SCEDC_30",0.),(False,"SCEDC_20",LAG)]:
        part = events[(events.m >= 2.95) == large].copy()
        if large:
            part["m"] = np.floor(part.m/.1+.5)*.1
        part["t"] += lag
        part = part.sort_values(["t","m","la","lo"])
        data = {k:part[k].to_numpy(float) for k in ("la","lo","t","m")}
        # NPP SCEDC_30 parameters_0.json area sets only the fitted background count.
        data.update(poly_xy=POLY, area=406963.70523318584, mc=3 if large else 2)
        fit = tasks[name]["regional"]
        base = npp.Base(data, params=shifted(fit["theta"], lag), m_ref=fit["m_ref"])
        base.mu = base.bg_day_R / AREA
        sources.append(base)
    return sources


def nodes(la, lo, order):
    x, w = np.polynomial.legendre.leggauss(order)

    def bounds(a, low, high):
        left, right = np.maximum(low, a-.0005), np.minimum(high, a+.0005)
        if np.any(right <= left):
            raise ValueError("Empty cell")
        return (left+right)[:,None]/2, (right-left)[:,None]/2

    a, da = bounds(la,32,37)
    b, db = bounds(lo,-122,-114)
    p = a+da*np.repeat(x,order)
    q = b+db*np.tile(x,order)
    return p,q,npp.KM_DEG**2*da*db*np.cos(np.radians(p))*np.outer(w,w).ravel()


def design(sources, targets, order):
    t, la, lo = targets
    a,b,w = nodes(la, lo, order)
    columns = [w.sum(axis=1)*sources[0].mu]
    for base in sources:
        rate, _ = base.rate(np.repeat(t, order**2), a.ravel(), b.ravel())
        columns.append(((rate.reshape(w.shape)-base.mu)*w).sum(axis=1))
    return np.column_stack(columns)


def fit(x, charge):
    # Rescale each arm to put one expected event per observed target at unit weight.
    unit = len(x)/charge
    z = x*unit

    def objective(v):
        rate = z@v
        if np.any(rate <= 0):
            return np.inf, np.zeros_like(v)
        return v.sum()-np.log(rate).mean(), 1-(z/rate[:,None]).mean(axis=0)

    result = minimize(objective, np.full(x.shape[1], 1/x.shape[1]), jac=True,
                      method="L-BFGS-B", bounds=[(0,None)]*x.shape[1],
                      options=dict(gtol=1e-8, ftol=1e-14, maxls=60))
    if not result.success or np.max(abs(np.minimum(result.x, result.jac))) > 1e-6:
        raise ValueError(result)
    return unit*result.x


def inputs(path):
    events = pd.read_csv(require_hash(path, OUTPUT_SHA), float_precision="round_trip")
    tab = pd.read_csv(require_hash(HERE/"reference.csv",REF), float_precision="round_trip")
    edges = np.r_[tab.start,tab.end.iloc[-1]]
    np.testing.assert_array_equal(edges[1:],tab.end)
    sources = bases(events)
    large = sources[0]
    idx = (large.t >= edges[0]) & (large.t < edges[-1])
    snap = lambda a: .001*np.floor(a[idx]/.001+.5+1e-9)
    targets = (large.t[idx], snap(large.la), snap(large.lo))
    block = np.searchsorted(edges, targets[0], side="right")-1
    np.testing.assert_array_equal(np.bincount(block,minlength=len(tab)),tab.events)
    charge = np.column_stack([large.bg_day_R*np.diff(edges)] +
                             [np.diff(b.cum(edges)[1]) for b in sources])
    return tab, sources, targets, block, charge


def score(tab, block, charge, x):
    val = tab.split.eq("val").to_numpy()
    v = x[val[block]]
    c = charge[val].sum(axis=0)
    params = dict(regional=np.array([1.,1.,0.]), large=np.r_[fit(v[:,:2],c[:2]),0.],
                  delayed=fit(v,c))
    out = tab.copy()
    for arm, amp in params.items():
        out[arm+"_reward"] = np.bincount(block, weights=np.log(x@amp), minlength=len(tab))
        out[arm+"_charge"] = charge@amp
        out[arm] = out[arm+"_reward"]-out[arm+"_charge"]
    return out, params["delayed"]


def contrasts(tab, pairs):
    rows = []
    for split in ["late","early"]:
        d = tab[tab.split==split]
        for a,b in pairs:
            rows.append(dict(split=split,model=a,reference=b,events=d.events.sum(),
                             **paired(d[a]-d[b], d.events)))
    return pd.DataFrame(rows)


def save(out, dest, write):
    dest.parent.mkdir(parents=True,exist_ok=True)
    if write:
        out.to_csv(dest,index=False,mode="x",float_format="%.12g")
    else:
        pd.testing.assert_frame_equal(out.reset_index(drop=True),pd.read_csv(dest),
                                      check_dtype=False,atol=2e-7,rtol=2e-8)


def run(path, write=False, directional=None):
    tab, sources, targets, block, charge = inputs(path)
    x = design(sources,targets,2)
    out, amp = score(tab,block,charge,x)
    np.testing.assert_allclose(out.regional_reward,tab.base_reward,atol=1e-6,rtol=0)
    np.testing.assert_allclose(out.regional_charge,tab.base_exposure,atol=1e-6,rtol=0)
    check = design(sources,targets,4)
    out["quad_delta"] = np.bincount(block,weights=np.log(check@amp/(x@amp)),minlength=len(tab))
    print(out.groupby("split")[["regional_reward","base_reward","regional_charge",
                               "base_exposure","quad_delta","delayed","large","quorum_lag"]].sum().T)
    if directional is not None:
        return directional(out,sources,targets,block,amp,x,check,write)
    pairs = [("quorum_lag","delayed"),("quorum_lag","large"),("delayed","large")]
    summary = contrasts(out,pairs)
    print(summary.to_string(index=False))
    folder = HERE.parent/"results/v5.27"
    save(out,folder/"blocks.csv",write)
    save(summary,folder/"summary.csv",write)


def cli(directional=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("events",type=Path)
    parser.add_argument("--write",action="store_true")
    args = parser.parse_args()
    run(args.events,args.write,directional)


if __name__ == "__main__":
    cli()
