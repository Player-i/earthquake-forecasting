"""Standalone ETAS and learned transfers. No outcome files or USGS probabilities."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import hashlib
import json
import pickle

import numpy as np
import pandas as pd

from stockman import assess, extra
from stockman.panel import features, snap, RegionalBase, CACHE, OUT, RECT
from .controls import controls

DEST = OUT.parent / "oaf"
FIT = json.loads((OUT/"fits/30_2014.json").read_text())
if FIT["cut"] != 3.0 or FIT["end"] != "2014-01-01":
    raise ValueError("Unexpected ETAS cutoff or fit vintage")
Q = FIT["n_m4"]/FIT["n_m3"]
PARAM = FIT["theta"]
NAMES = ["etas","v3","climbed"]
KM = 111.12
EPOCH = 347155200000  # January 1 1981 UTC in epoch milliseconds


def history(r, rng):
    """Conditional draws for missing details. M3+ includes reported 2.95."""
    n = int(r.n3)
    t = r.ms_time / 86400000 - EPOCH / 86400000
    x = ((r.lon-r.reg_lon+180)%360-180)*KM*np.cos(np.radians(r.reg_lat))
    y = (r.lat-r.reg_lat)*KM
    if np.hypot(x,y) >= r.radius:
        raise ValueError("mainshock outside forecast circle")
    if not n:
        return np.array([t]), np.array([x]), np.array([y]), np.array([r.mag])
    # Exchangeable Omori arrival times and Gutenberg-Richter marks within
    # the reported bins. Catalog maxima can also cover foreshocks.
    u = np.sort(rng.random(n))
    elapsed = .05 * np.expm1(u * np.log1p(r.age/.05))
    counts = np.array([r.n3,r.n4,r.n5,r.n6,r.n7,0], int)
    lo = np.repeat(np.arange(3,8),-np.diff(counts))
    width = np.where(lo < 7,1.,2.)
    beta = FIT["beta"]
    m = lo + np.floor(-np.log1p(rng.random(n)*np.expm1(-beta*width))/beta*10)/10
    rng.shuffle(m)
    # Isotropic spatial prior about the published search centroid.
    d = 10**PARAM["log10_d"]*np.exp(PARAM["gamma"]*(r.mag-FIT["m_ref"]))
    rho = PARAM["rho"]
    u = rng.random(n)*(1-(1+r.radius**2/d)**(-rho))
    dist = np.sqrt(d*np.expm1(-np.log1p(-u)/rho))
    phi = rng.uniform(-np.pi,np.pi,n)
    return (t+np.r_[0.,elapsed], np.r_[x,dist*np.cos(phi)],
            np.r_[y,dist*np.sin(phi)], np.r_[r.mag,m])


def coords(r, x, y):
    return r.reg_lat+y/KM, r.reg_lon+x/(KM*np.cos(np.radians(r.reg_lat)))


def base(r, t, x, y, m):
    la, lo = coords(r, x, y)
    dat = dict(t=t,la=la,lo=lo,m=m,area=np.pi*r.radius**2,mc=3.,poly_xy=RECT)
    # Replace the temporary rectangle fractions with disk probabilities.
    b = RegionalBase(dat, nt=2049, xmax=100, fin_kr=1, fin_kth=1,
                     params=PARAM,m_ref=FIT["m_ref"])
    phi = (np.arange(128)+.5)*2*np.pi/128
    dot = x[:,None]*np.cos(phi)+y[:,None]*np.sin(phi)
    edge = np.sqrt(dot**2+(r.radius**2-x**2-y**2)[:,None])-dot
    b.fin = (1-(1+edge**2/b.D[:,None])**(-b.rho)).mean(axis=1)
    b.ASR = b.AS*b.fin
    return b


def points(b, r, x, y, w, rng, count):
    """Locations conditional on the fixed-history regional ETAS intensity."""
    parent = rng.choice(w.size, count, p=w/w.sum())
    bg = parent == len(x)
    dx, dy = np.empty(count), np.empty(count)
    d, a = np.sqrt(rng.random(bg.sum()))*r.radius, rng.random(bg.sum())*2*np.pi
    dx[bg],dy[bg] = d*np.cos(a), d*np.sin(a)
    pending = np.flatnonzero(~bg)
    while len(pending):
        i = parent[pending]
        d = np.sqrt(b.D[i]*np.expm1(-np.log1p(-rng.random(len(i)))/b.rho))
        a = rng.random(len(i))*2*np.pi
        u, v = x[i]+d*np.cos(a), y[i]+d*np.sin(a)
        dx[pending],dy[pending] = u,v
        pending = pending[np.hypot(u,v) > r.radius]
    return coords(r, dx, dy)


def branch(b, r, edges, ngap):
    """Discrete Poisson branching no-hit recursion for a single M3+ root.

    The root can be below M4 or above. It counts as a hit itself only after
    the gap. Descendants follow unmodified ETAS and use a central parent
    approximation to spatial retention. Iterate the same-bin term too.
    """
    mags = np.arange(30, 91)/10
    pm = np.exp(-FIT["beta"]*(mags-3))
    low = mags < 4
    pm[low] *= (1-Q)/pm[low].sum()
    pm[~low] *= Q/pm[~low].sum()
    D = b.d*np.exp(b.gamma*(mags-b.m_ref))
    amp = b.k0*np.exp(b.a*(mags-b.m_ref))*np.pi/(b.rho*D**b.rho)
    amp *= 1-(1+r.radius**2/D)**(-b.rho)
    # For each parent time, inner integral over subsequent child times.
    mid = (edges[1:]+edges[:-1])/2
    kernel = np.diff(b.I(edges[None,:]-mid[:,None]),axis=1)
    in_week = np.arange(len(mid)) >= ngap
    direct = in_week[:,None,None] & (mags[None,:,None] >= np.array([3,4]))
    hit = np.zeros((len(mid),2))
    for _ in range(100):
        lam = (kernel @ hit)[:,None,:]*amp[None,:,None]
        conditional = np.where(direct,1.,-np.expm1(-lam))
        new = np.einsum('imk,m->ik',conditional,pm)
        if np.max(np.abs(new-hit)) < 1e-12:
            return np.stack([np.einsum('imk,m->ik',conditional[:,mask],pm[mask])/pm[mask].sum()
                             for mask in (low,~low)], axis=1)
        hit = new
    raise RuntimeError("Unconverged cascade")


def integrate(r, seed, histories, bins, samples, exact=None):
    """Return features and exact per-bin first-generation ETAS mass."""
    rng = np.random.default_rng(seed)
    ngap = 6
    edges = np.r_[np.linspace(r.age,r.start,ngap,endpoint=False), np.linspace(r.start,r.start+7,bins+1)]
    if not (r.start >= r.age > 0 and r.min_depth == -5 and r.max_depth == 700):
        raise ValueError("Unexpected issue clock or depth range")
    mid = .5*(edges[:-1]+edges[1:])
    frames, mass = [], []
    latent = bool(r.n3) and exact is None
    for rep in range(histories if latent else 1):
        t,x,y,m = history(r,rng) if exact is None else exact
        b = base(r,t,x,y,m)
        if not rep:
            hit = branch(b,r,edges,ngap)
        lag = edges[:,None]-(t-t[0])
        roots = np.column_stack([np.diff(b.I(lag),axis=0)*b.ASR, np.diff(edges)*b.bg_day_R])
        mass.append(roots.sum(axis=1))
        xy = np.hstack([points(b,r,x,y,w if w.sum() else np.ones_like(w),rng,
                               samples if latent else histories*samples) for w in roots])
        qt = np.repeat(t[0]+mid,xy.shape[1]//len(mid))
        f = features(b,np.column_stack([qt,xy.T]))
        f = pd.concat([f,extra.extra(b,qt,snap(xy[0]),snap(xy[1]))],axis=1)
        frames.append(f.astype(np.float32))
    return pd.concat(frames,ignore_index=True),np.array(mass),hit


def forecast(mass, hit, g3, g4):
    """Average the survival probability over latent histories, after branching."""
    a,b = (v.reshape(*mass.shape,-1).mean(axis=2) for v in (g3,g4))
    big = np.minimum(Q*b, a)
    rates = mass[:,:,None]*np.stack([a-big,big],axis=-1)
    hazards = np.einsum('htm,tmk->hk',rates,hit)
    return (-np.expm1(-hazards)).mean(axis=0),int((Q*b>a).sum())


def recipe(target):
    # Trusted local outputs of stockman.assess, never downloaded pickles.
    path = CACHE/f"model_{target}_30.pkl"
    selection = assess.read_selection()
    if path.exists():
        with path.open("rb") as f:
            return pickle.load(f)
    return assess.fit_recipe(assess.Panel("refit",target,30),selection)


def batch(args):
    rows,seed,histories,bins,samples,exact = args
    models = [recipe(t) for t in (3,4)]
    table = []
    for start in range(0,len(rows),12):
        part = rows[start:start+12]
        data = [integrate(r, int(hashlib.sha256(f"{seed}/{r.id}".encode()).hexdigest()[:16],16),
                          histories,bins,samples,None if exact is None else exact[r.id]) for r in part]
        f = pd.concat([item[0] for item in data],ignore_index=True)
        g3,g4 = [assess.infer(model,f) for model in models]
        i = 0
        for r,(fr,mass,hit) in zip(part,data,strict=True):
            s = slice(i,i+len(fr))
            i += len(fr)
            row = dict(id=r.id)
            for name,key in zip(NAMES,("etas","initial","climbed"),strict=True):
                (p3,p4),clips = forecast(mass,hit,g3[key][s],g4[key][s])
                row.update({name+"3":p3,name+"4":p4,name+"_clips":clips})
            table.append(row)
        print("Integrated",start+len(part),"of",len(rows),"in worker",flush=True)
    return table


def run(issues, seed=842, histories=8, bins=56, samples=4, workers=4, exact=None):
    from types import SimpleNamespace
    rows = [SimpleNamespace(**row) for row in issues.to_dict("records")]
    with ProcessPoolExecutor(workers) as pool:
        blocks = pool.map(batch,[(rows[j::workers],seed,histories,bins,samples,exact) for j in range(workers)])
        out = pd.DataFrame([row for block in blocks for row in block]).set_index("id").loc[issues.id]
    for name,p in controls(issues).items():
        out[name+"3"],out[name+"4"] = p.T
    return out.reset_index()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed",type=int,default=842)
    p.add_argument("--bins",type=int,default=56)
    p.add_argument("--histories",type=int,default=8)
    p.add_argument("--samples",type=int,default=4)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--out",type=Path,default=DEST/"base.csv")
    p.add_argument("--exact-cache",type=Path)
    p.add_argument("--manifest",type=Path)
    args = vars(p.parse_args())
    dest = args.pop("out")
    issues = pd.read_csv(DEST/"issues.csv",float_precision="round_trip")
    cache, manifest = args.pop("exact_cache"),args.pop("manifest")
    if cache:
        from .exact import load_exact
        if dest.resolve() in {(DEST/s).resolve() for s in ("base.csv","refined.csv")}:
            p.error("Use --out with a distinct path for exact histories")
        args["exact"] = load_exact(issues,cache,manifest)
    run(issues,**args).to_csv(dest,index=False)
