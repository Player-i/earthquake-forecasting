"""Shared ETAS, target and integration queries. No learned model selection here."""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from forecast_v4.npp import npp
from .catalog import day, load

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/stockman"
CACHE = Path(os.environ.get("QUAKE_WORKDIR", ROOT / ".cache")) / "stockman/queries"
WINDOWS = {
    # fit boundary, query start, exclusive end, controls per expected M3+
    "train": (2005, "1985-01-01", "2005-01-01", 4),
    "val": (2005, "2005-01-01", "2014-01-01", 16),
    "refit": (2014, "1985-01-01", "2014-01-01", 4),
    "official": (2014, "2014-01-01", "2020-01-01", 16),
    "later": (2014, "2020-01-01", "2026-01-01", 16),
    "continuation": (2014, "2026-01-01", "2026-12-01", 16),
}
HISTORY = (30, 25, 20)
PAIRS = ((3, 30), (3, 25), (3, 20), (4, 30), (4, 20))
EVAL = ("official", "later", "continuation")
RECT = np.array([[32., -122.], [37., -122.], [37., -114.], [32., -114.]])
AREA = npp.RE**2 * np.radians(8) * np.diff(np.sin(np.radians([32, 37])))[0]
STEP = .001
KSPACE = 48


class RegionalBase(npp.Base):
    def uniform_in_region(self, n, rng):
        # A short interval can legitimately draw only triggered events.
        if n == 0:
            return np.empty(0), np.empty(0)
        return super().uniform_in_region(n, rng)


def base(cut, period):
    year, start, end, _ = WINDOWS[period]
    fit = json.loads((OUT / f"fits/{cut}_{year}.json").read_text())
    if fit["cut"] != cut/10 or fit["end"] != f"{year}-01-01":
        raise ValueError("Wrong cutoff or fit vintage")
    f = load(end=end)
    f = f[f.m >= cut/10]
    data = {k: f[k].to_numpy(float) for k in ("t", "la", "lo", "m")}
    data.update(mc=cut/10, area=fit["area"], poly_xy=RECT)
    b = RegionalBase(data, params=fit["theta"], m_ref=fit["m_ref"])
    # Preserve the fitted background count under the rectangular spherical measure.
    b.mu = b.bg_day_R / AREA
    tr = (b.t >= day("1985-01-01")) & (b.t < day(fit["end"]))
    assert tr.sum() == fit["n_train"]
    probs = np.array([(b.m[tr] >= m).mean() for m in (3, 4)])
    return b, probs


def snap(x):
    return np.floor(np.asarray(x)/STEP + .5 + 1e-9)*STEP


def cells(b, t, lat, lon, order=2):
    """Cell-integrated ETAS rate, using Gauss–Legendre nodes in both directions."""
    nodes, weights = np.polynomial.legendre.leggauss(order)
    def bounds(x, lo, hi):
        a, z = np.maximum(x-STEP/2, lo), np.minimum(x+STEP/2, hi)
        if not np.all(z > a):
            raise ValueError("Cell outside footprint")
        return (a+z)[:, None]/2, (z-a)[:, None]/2
    y, dy = bounds(lat, 32, 37)
    x, dx = bounds(lon, -122, -114)
    la = y + dy*np.repeat(nodes, order)
    lo = x + dx*np.tile(nodes, order)
    area = dy*dx*npp.KM_DEG**2*np.cos(np.radians(la))*np.outer(weights, weights).ravel()
    rate = b.rate(np.repeat(t, order**2), la.ravel(), lo.ravel())[0]
    return (area*rate.reshape(la.shape)).sum(axis=1)


def controls(b, edges, mass, density, seed, training):
    """Training uses equal-weight draws. Score with independent strata in time."""
    rng = np.random.default_rng(seed)
    if training:
        c = b.sample_controls(edges[0], edges[-1], density, rng)
        return np.column_stack([c[k] for k in ("t", "la", "lo")])
    chunks = []
    for a, z, size in zip(edges, edges[1:], mass):
        c = b.sample_controls(a, z, max(density, 12/size), rng)
        assert c["n"] > 0 and np.all((a <= c["t"]) & (c["t"] < z))
        chunks.append(np.column_stack([c[k] for k in ("t", "la", "lo")]))
    return np.vstack(chunks)


def spatial(b, ids, seed):
    """Conditional ETAS locations, with all simultaneous reports excluded."""
    rng = np.random.default_rng(seed)
    xyz = []
    for i in ids:
        j = np.searchsorted(b.t, b.t[i], side="left")
        la, lo = b.space_points(j, KSPACE, rng)
        xyz.append(np.column_stack([np.full(KSPACE, b.t[i]), la, lo]))
    return np.vstack(xyz)


def features(b, xyz):
    t, y, x = xyz.T
    la, lo = snap(y), snap(x)
    return npp.features(b, t, la, lo, groups=("cat", "base", "loc"))


def path(period, cut, suffix=""):
    return CACHE / f"{period}_{cut}{suffix}.npz"


def prepare(period, cut, with_space=False):
    begin = time.monotonic()
    b, probs = base(cut, period)
    _, first, end, r = WINDOWS[period]
    left, right = day(first), day(end)
    ids = np.flatnonzero((b.t >= left) & (b.t < right) & (b.m >= 3))
    edges = np.r_[np.arange(left, right, 30.), right]
    mass = b.expected_region(edges)
    seed = 15600 + 100*cut + 10*list(WINDOWS).index(period)
    if with_space:
        xyz = spatial(b, ids, seed+3)
        data = dict(q=xyz, ids=ids)
    else:
        q = np.column_stack([a[ids] for a in (b.t, b.la, b.lo)])
        ns = 2 if period in EVAL else 1
        draws = [controls(b, edges, mass, r*probs[0], seed+i, period in ("train", "refit"))
                 for i in range(ns)]
        xyz = np.vstack([q]+draws)
        cell = cells(b, q[:, 0], snap(q[:, 1]), snap(q[:, 2]))
        data = dict(q=xyz, ids=ids, m=b.m[ids], edges=edges, mass=mass, cell=cell,
                    probs=probs, sizes=np.array([len(c) for c in draws]))
    if not np.all(np.isfinite(xyz)):
        raise ValueError("Nonfinite sample")
    F = features(b, xyz)
    key = path(period, cut, "_space" if with_space else "")
    np.savez(key, **data, X=F.to_numpy(np.float32), cols=np.array(F.columns.tolist()),
             ground=10**F.log10_ground_base.to_numpy()[:len(ids)])
    print(key.name, "events", len(ids), "queries", len(xyz),
          "seconds", round(time.monotonic()-begin, 2), flush=True)


def augment(period, cut, with_space=False):
    from .extra import extra
    b, _ = base(cut, period)
    suffix = "_space" if with_space else ""
    with np.load(path(period, cut, suffix)) as z:
        t, y, x = z["q"].T
    start = time.monotonic()
    f = extra(b, t, snap(y), snap(x))
    key = path(period, cut, suffix+"_extra")
    np.savez(key, X=f.to_numpy(np.float32), cols=np.array(f.columns.tolist()))
    print(key.name, "extra features in", round(time.monotonic()-start, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["prepare", "augment"])
    p.add_argument("periods", nargs="+", choices=list(WINDOWS))
    p.add_argument("--cuts", nargs="+", type=int, choices=HISTORY, default=HISTORY)
    p.add_argument("--space", action="store_true")
    args = p.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    for period in args.periods:
        if args.space and period not in EVAL:
            raise ValueError("Spatial split for assessment only")
        for cut in args.cuts:
            (prepare if args.action == "prepare" else augment)(period, cut, args.space)
