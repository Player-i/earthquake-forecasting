"""Independent checks of strict history use and spatial exposure on SCEDC M3.0."""
import argparse
import copy
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from forecast_external import transfer
from forecast_v52.queries import snap
from .run import NAME, PARENT


def prefix(base, end):
    """Keep [aux, end). Slice the prepared source arrays and the source catalog."""
    short = copy.copy(base)
    i = int(np.searchsorted(base.t, end, side="left"))
    for key in ("t", "la", "lo", "m", "A", "lnA", "D", "AS", "fin", "ASR"):
        setattr(short, key, getattr(base, key)[:i])
    short.geo = tuple(a[:i] for a in base.geo)
    short.dat = dict(base.dat)
    for key in ("t", "time", "la", "lo", "m"):
        short.dat[key] = base.dat[key][:i]
    short.dat.update(test_idx=np.empty(0, dtype=int), T_end=end)
    return short


def feature_union(base, t, la, lo):
    raw = PARENT.npp.features(base, t, la, lo, groups=("cat", "base", "loc"))
    raw["t"], raw["la"], raw["lo"] = t, la, lo
    fields = [PARENT.geometry.augment(base, raw)]
    fields += [module.augment(base, raw) for module in
               (PARENT.recovery, PARENT.context, PARENT.features)]
    return pd.concat(fields, axis=1).drop(columns=["t", "la", "lo"])


def truncation(base, edges):
    """One event per nonempty block. Test every draw of both update streams."""
    t, la, lo = [], [], []
    n = 0
    for j, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
        i = np.searchsorted(base.t, a)
        if i < len(base.t) and base.t[i] < b:
            t.append(base.t[i])
            la.append(base.la[i])
            lo.append(base.lo[i])
        if j == len(edges)-2:
            break  # Last assessment does not feed a subsequent update.
        limited = prefix(base, b)
        for seed in (5100+j, 6100+j):
            def draw(model):
                return model.sample_controls(a, b, 2., np.random.default_rng(seed))
            x, y = draw(base), draw(limited)
            for key in ("t", "la", "lo", "L", "Lam", "n"):
                np.testing.assert_array_equal(x[key], y[key])
            n += x["n"]
    t = np.asarray(t)
    la, lo = snap(la, .001), snap(lo, .001)
    full = feature_union(base, t, la, lo)
    reduced = pd.concat([feature_union(prefix(base, q), t[i:i+1], la[i:i+1], lo[i:i+1])
                         for i, q in enumerate(t)], ignore_index=True)
    np.testing.assert_allclose(full, reduced, atol=1.e-10, rtol=1.e-12, equal_nan=True)
    np.testing.assert_array_equal(full.astype("float32"), reduced.astype("float32"))
    return dict(sampled_events=len(t), features=len(full.columns),
                max_abs_difference=float(np.nanmax(abs(full-reduced))),
                calibration_controls=n, closed_blocks=len(edges)-2)


def spherical_integral(base, a, b, seed, draws=2**20):
    """Estimate exposure with exact great-circle bearings and spherical area.

    Use the planar integral over all sources as proposal mass. Reject samples
    outside the angular domain or catalog and apply sin(r/R)/(r/R) inside.
    This isolates the ETAS exposure, without evaluating any learned multipliers.
    """
    from etasfast.core import time_integral
    rng = np.random.default_rng(seed)
    i = np.searchsorted(base.t, b)
    dt = time_integral(base.c, base.omega, base.tau, np.maximum(0., a-base.t[:i]),
                       b-base.t[:i])
    mass = np.maximum(0., dt)*base.AS[:i]
    if base.bg is None:
        exact = (b-a) * base.bg_day_R
    else:
        exact = 0.
        mass = np.r_[mass, (b-a)*base.bg["w"]]
    total = mass.sum()
    cdf = np.cumsum(mass)
    first, second = 0., 0.
    for j in range(0, draws, 65536):
        size = min(65536, draws-j)
        src = np.searchsorted(cdf, rng.random(size)*cdf[-1])
        u = -np.log1p(-rng.random(size))
        trig = src < i
        k = src[trig]
        radius, lat, lon = (np.empty(size) for _ in range(3))
        radius[trig] = np.sqrt(base.D[k]*np.expm1(u[trig]/base.rho))
        lat[trig], lon[trig] = base.la[k], base.lo[k]
        if base.bg is not None:
            k = src[~trig]-i
            radius[~trig] = base.bg["bw"][k]*np.sqrt(2*u[~trig])
            lat[~trig], lon[~trig] = base.bg["la"][k], base.bg["lo"][k]
        angle = radius / PARENT.npp.RE
        valid = angle < np.pi
        if base.bg is not None:
            valid &= trig | (2*u <= base.bg["cut"]**2)
        bearing = rng.random(size)*2*np.pi
        phi = np.deg2rad(lat)
        outphi = np.arcsin(np.sin(phi)*np.cos(angle) +
                           np.cos(phi)*np.sin(angle)*np.cos(bearing))
        outlon = lon + np.rad2deg(np.arctan2(np.sin(bearing)*np.sin(angle)*np.cos(phi),
                                             np.cos(angle)-np.sin(phi)*np.sin(outphi)))
        outlat = np.rad2deg(outphi)
        inside = valid & (32 <= outlat) & (outlat <= 37) & (-122 <= outlon) & (outlon <= -114)
        g = inside*np.sinc(angle/np.pi)
        first += g.sum()
        second += g@g
    mean = first/draws
    se = total*np.sqrt(max(0., second/draws-mean**2)/(draws-1))
    value = exact + total*mean
    original = float(base.expected_region([a, b])[0])
    n = int(np.sum((base.t >= a) & (base.t < b)))
    return dict(seed=seed, draws=draws, events=n, original=original,
                spherical=value, mc_se=se, difference_per_report=(value-original)/n)


def audit(work, archive):
    transfer.model.transfer.inputs(work)
    old, plain, local = PARENT.fit_bases(work, NAME)
    data = transfer.extend(old, archive)
    edges = np.r_[np.arange(old["T_end"],data["T_test"],30.), transfer.boundaries(data)]
    bases = {"regional": PARENT.make_base(data, plain),
             "adaptive": PARENT.adaptive.AdaptiveBase(data, local)}
    checks = truncation(bases["regional"], edges)
    windows = [(edges[0], edges[74]), (edges[74], edges[-1]), (edges[-2], edges[-1])]
    rows = [dict(model=key, start=a, end=b,
                 **spherical_integral(base, a, b, 913000+3*i+j))
            for i, (key, base) in enumerate(bases.items())
            for j, (a, b) in enumerate(windows)]
    return dict(prefix=checks, geometry=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = audit(os.environ["QUAKE_WORKDIR"], args.archive)
    with args.output.open("x") as f:
        json.dump(result, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
