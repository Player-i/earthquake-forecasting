"""Replay regional learners against calibrated ETAS with and without small parents."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from shapely.geometry import Polygon

from forecast_v527.run import MAN, ROOT, fit, npp, require_hash, save, shifted
from forecast_v527.stats import paired
from forecast_v52.cells import nodes
from forecast_v52.queries import area_km2, snap
from . import china, nz

DEST = Path(__file__).resolve().parents[1]/"results/v5.33"


def make(source, kernel, lag, polygon, area):
    data = {k:source[k].to_numpy(float,copy=True) for k in ["t","la","lo","m"]}
    data["t"] += lag
    if (np.diff(data["t"]) < 0).any():
        raise ValueError("unordered parents")
    data.update(mc=kernel["m_ref"]+.05,poly_xy=polygon,area=area,poly=Polygon(polygon))
    base = npp.Base(data,params=shifted(kernel["theta"],lag),m_ref=kernel["m_ref"])
    base.mu = base.bg_day_R/area_km2(polygon)
    return base


def nz_cells(base,t,la,lo):
    out = []
    for order in (2,4):
        i,a,b,w,_ = nodes(base.dat["poly"],snap(la,.001),snap(lo,.001),.001,order)
        rate = base.rate(t[i],a,b)[0]-base.mu
        out.append(np.bincount(i,weights=w*rate,minlength=len(t)))
    return np.asarray(out),np.bincount(i,weights=w,minlength=len(t))


def scales(count, expected):
    """CENC update starts at 1 and uses only previously closed periods."""
    n,m = np.asarray(count),np.asarray(expected)
    if len(n)!=len(m) or (m<=0).any() or not np.isfinite(m).all():
        raise ValueError("bad block exposure")
    return np.r_[1.,np.clip((200+n[:-1].cumsum())/(200+m[:-1].cumsum()),.6,1.5)]


def evaluate(ref, x, mass, ix, online):
    if not (np.isfinite(x).all() and (x>=0).all() and (mass>0).all()):
        raise ValueError("bad integrated design")
    # First bin is the complete local fitting sample.
    val = ix==0
    out = ref.copy()
    n = out.events.to_numpy()
    np.testing.assert_array_equal(np.bincount(ix,minlength=len(n)+1)[1:],n)
    for arm,amp in (("unscaled",np.array([1.,1.,0.])),
                    ("large",np.r_[fit(x[1,val,:2],mass[0,:2]),0.]),
                    ("delayed",fit(x[1,val],mass[0]))):
        rate = x@amp
        if np.min(rate)<=0:
            raise ValueError("nonpositive cell mass")
        exposure = mass@amp
        if arm!="unscaled":
            np.testing.assert_allclose(exposure[0],val.sum(),rtol=2e-6)
        def totals(v):
            return np.bincount(ix,weights=v,minlength=len(n)+1)[1:]
        reward = totals(np.log(rate[1]))
        static = reward-exposure[1:]
        if arm=="unscaled":
            diff = abs(static-out.regional)
            print("Regional block discrepancy",float(diff.max()),flush=True)
            np.testing.assert_allclose(static,out.regional,rtol=0,atol=2e-3)
            out["regional_delta"] = static-out.regional
            continue
        delta = np.log(rate[1]/rate[0])
        out[arm+"_quad"] = totals(delta)
        out[arm+"_quad_max"] = pd.Series(np.abs(delta)).groupby(ix).max().reindex(
            range(1,len(out)+1),fill_value=0).to_numpy()
        mult = scales(n,exposure[1:]) if online else np.ones(len(out))
        out[arm+"_exposure"] = mult*exposure[1:]
        if online:
            out[arm+"_static"] = static
        out[arm] = reward+n*np.log(mult)-out[arm+"_exposure"]
    return out


def summary(out):
    pairs = [("learner","delayed"),("second","delayed"),("learner","large"),("delayed","large")]
    if "delayed_static" in out:
        pairs += [("learner","delayed_static"),("delayed","delayed_static"),
                  ("large","large_static"),("delayed_static","large_static")]
    rows = []
    for a,b in pairs:
        diff = (out[a]-out[b]).to_numpy()
        rows.append(dict(model=a,reference=b,events=out.events.sum(),blocks=len(out),
                         **paired(diff,out.events)))
    return pd.DataFrame(rows)


def design(region,root,src):
    if region=="nz":
        events,ref,kernel,poly,area = nz.load(root)
        manifest = require_hash(ROOT/"results/v5.2/manifest.json",MAN)
        low = json.loads(manifest.read_text())["tasks"]["SCEDC_20"]["regional"]
        train,lag,cells = 1827.,1.,nz_cells
    else:
        from .integrate import china_cells
        events,ref,kernel,poly,area = china.load(root,src)
        low = kernel
        train,lag,cells = 5479.,1.+1e-8,china_cells
    edges = np.r_[train,ref.start,ref.end.iloc[-1]]
    targets = events[events.large & (events.t>=train)]
    t,la,lo = (targets[k].to_numpy(float) for k in ("t","la","lo"))
    ix = np.searchsorted(edges,t,side="right")-1
    if ix.min()!=0 or ix.max()>=len(edges)-1:
        raise ValueError("target outside calendar")
    columns,charges = [],[]
    for big,k,delay in [(True,kernel,0.),(False,low,lag)]:
        print(region,"building",big,flush=True)
        base = make(events[events.large==big],k,delay,poly,area)
        print(region,"integrating",len(base.t),flush=True)
        trigger,cell_area = cells(base,t,la,lo)
        if big:
            columns.append(np.tile(cell_area*base.mu,(2,1)))
            charges.append(base.bg_day_R*np.diff(edges))
        columns.append(trigger)
        charges.append(np.diff(base.cum(edges)[1]))
    return ref,np.stack(columns,axis=-1),np.column_stack(charges),ix


def run(region,root,src,write=False):
    out = evaluate(*design(region,root,src),online=(region=="china"))
    result = summary(out)
    print(result.to_string(index=False))
    print(out.filter(regex="quad_max").max())
    save(out,DEST/(region+"_blocks.csv"),write)
    save(result,DEST/(region+"_summary.csv"),write)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("region",choices=["nz","china"])
    p.add_argument("archive",type=Path,nargs="?")
    p.add_argument("--source",type=Path)
    p.add_argument("--write",action="store_true")
    args = p.parse_args()
    if args.archive is None and (args.write or args.region=="nz"):
        p.error("Archive required for writing results or replaying GeoNet")
    if args.region=="china" and args.source is None:
        p.error("China requires --source")
    run(args.region,args.archive,args.source,args.write)
