"""Evaluate fitted ST-NKF kernels with NumPy on the shared regional cells."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from forecast_external.deep_likelihood import calibrated
from .checkpoint import canonical_hash, decode, encode

HISTORY = 1142
KM = np.deg2rad(6371.) * np.array([np.cos(np.deg2rad(34.5)), 1.])


def neural(weights, name, x, scale):
    """Independent float64 evaluation including exact CDF derivatives."""
    z = np.asarray(x).reshape(-1, 1)/scale
    dz = np.ones_like(z)/scale
    for i in range(6):
        key = f"{name}.{i}."
        w = np.asarray(weights[key+"weight"]).T
        if np.any(w < 0.):
            raise ValueError("Negative kernel weight")
        z = z @ w
        if name == "mark":
            z += weights[key+"bias"]
            if i == 5:
                return np.logaddexp(0., z.ravel())
            z = np.tanh(z)
        else:
            z = np.tanh(z)
            dz = (dz @ w)*(1.-z*z)
    return z.ravel(), dz.ravel()


class Table:
    """Dense positive linear interpolant for a CDF and its derivative."""
    def __init__(self, weights, name, scale, size):
        self.factor = size/np.log1p(1.e12)
        grid = np.expm1(np.arange(size+1)/self.factor)*1.e-6
        self.F, self.f = neural(weights, name, grid, scale)

    def __call__(self, x, pdf=False):
        q = np.log1p(x*1.e6)*self.factor
        j = q.astype(np.int64)
        if np.any(x < 0) or np.any(j >= len(self.F)-1):
            raise ValueError("Outside evaluation table")
        f = self.f if pdf else self.F
        return f[j]+(f[j+1]-f[j])*(q-j)


def rectangle(cdf, lo, hi, order):
    """Mass of an isotropic kernel over many source-relative rectangles.

    The flux of F(r) * (x,y)/(2πr²) gives the integral of F'(r)/(2πr).
    For the side x=h use y=|h|sinh(u), so the apparent singularity at
    the kernel center never needs a density evaluation or arbitrary cap.
    """
    if np.any(hi <= lo):
        raise ValueError("Empty rectangle")
    nodes, weights = np.polynomial.legendre.leggauss(order)
    total = np.zeros(len(lo))
    for d in (0, 1):
        for side, sign in [(lo, -1.), (hi, 1.)]:
            h = side[:, d]
            ok = h != 0.
            a = np.abs(h[ok])
            u = np.arcsinh(lo[ok, 1-d]/a)
            v = np.arcsinh(hi[ok, 1-d]/a)
            width = (v-u)/2
            cosh = np.cosh(u[:, None]+width[:, None]*(1+nodes))
            edge = (cdf(a[:, None]*cosh)/cosh) @ weights
            total[ok] += sign*np.sign(h[ok])*width*edge
    return total/(2.*np.pi)


def cells(cdf, lo, hi, source, degree):
    """Area quadrature far away, flux integration near the cell center."""
    center = (hi+lo)/2 - source
    half = (hi-lo)/2
    x, y = center.T
    near = (x*x+y*y < 1.) | (half.max(axis=1) > .1)
    far = ~near
    mass = np.zeros(len(source))
    nodes, weights = np.polynomial.legendre.leggauss(degree)
    dx, dy = half[far].T
    x, y = x[far], y[far]
    integral = np.zeros(len(x))
    for i, wi in zip(nodes, weights):
        for j, wj in zip(nodes, weights):
            r = np.hypot(x+i*dx, y+j*dy)
            integral += wi*wj*cdf(r, pdf=True)/r
    mass[far] = dx*dy*integral/(2.*np.pi)
    if np.any(near):
        mass[near] = rectangle(cdf, lo[near]-source[near], hi[near]-source[near], degree*16)
    if np.any(mass < -1.e-12):
        raise ValueError("Negative cell probability")
    return mass.clip(0.)


def exposure(t, weighted, edges, cdf, lookback):
    """Integrate each source up to its eviction or the end of the block."""
    expiry = np.r_[t[lookback:], np.full(min(len(t), lookback), np.inf)]
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        ids = np.flatnonzero((t < b) & (expiry > a))
        lo = np.maximum(a-t[ids], 0.)
        hi = np.minimum(b, expiry[ids])-t[ids]
        out.append(weighted[ids] @ (cdf(hi)-cdf(lo)))
    return np.asarray(out)


def scores(panel, model, fine):
    t, xy, m, edges, bounds, targets, step = (panel[k] for k in
        ("t", "xy", "m", "edges", "bounds", "cells", "step"))
    start = np.searchsorted(t, edges[0])
    if (start != 14489 or len(t) != 15708 or (np.diff(t)<=0).any()
            or edges[0] != 14244. or edges[-1] != 16770.
            or np.any(np.diff(edges) <= 0.) or t[-1] >= edges[-1]
            or np.any(xy < bounds[0]) or np.any(xy > bounds[1])):
        raise ValueError("Invalid assessment history")
    np.testing.assert_allclose(targets, step*np.floor(xy[start:]/step+.5+1.e-9),
                               atol=1.e-10, rtol=0.)
    mu = model["mu"]
    st, sr, sm = model["norm"]
    size = 65536 if fine else 32768
    degree = 4 if fine else 2
    time = Table(model["weights"], "time", st, size)
    space = Table(model["weights"], "space", sr, size)
    mark = neural(model["weights"], "mark", m, sm)
    # Keep just the parents still active at the start and all later reports.
    t, xy, mark = [a[start-HISTORY:] for a in (t, xy, mark)]
    bounds = bounds*KM
    xy = xy*KM
    region = rectangle(space, bounds[0]-xy, bounds[1]-xy, degree*32)
    if np.any((region<=0.) | (region>1.+1.e-9)):
        raise ValueError("Invalid region probability")
    mass = exposure(t, mark*region, edges, time, HISTORY)
    mass += np.diff(edges)*mu*np.prod(bounds[1]-bounds[0])
    lo = np.maximum(bounds[0], (targets-step/2)*KM)
    hi = np.minimum(bounds[1], (targets+step/2)*KM)
    rates = mu*np.prod(hi-lo, axis=1)
    for a in range(0, len(targets), 64):
        b = min(a+64, len(targets))
        ids = np.arange(a, b)[:, None]+np.arange(HISTORY)
        lag = t[HISTORY+a:HISTORY+b, None]-t[ids]
        p = cells(space, np.repeat(lo[a:b], HISTORY, axis=0),
                  np.repeat(hi[a:b], HISTORY, axis=0), xy[ids.ravel()], degree).reshape(ids.shape)
        if np.any(p>region[ids]+1.e-10):
            raise ValueError("Cell outside region")
        rates[a:b] += np.sum(mark[ids]*time(lag, pdf=True)*p, axis=1)
    block = np.searchsorted(edges, t[HISTORY:], side="right")-1
    n = np.bincount(block, minlength=len(edges)-1)
    reward = np.bincount(block, weights=np.log(rates), minlength=len(edges)-1)
    if np.any(mass<=0.) or not np.isfinite([mass, reward]).all():
        raise ValueError("Invalid assessment")
    scale, online = calibrated(n, reward, mass)
    return n, reward-mass, online, mass, scale


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, data):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(data[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)


def check_selection(training):
    records = training["records"]
    if [r["seed"] for r in records] != [1, 2, 3]:
        raise ValueError("Wrong seeds")
    for r in records:
        trace = r["trace"]
        if (not trace or len(trace) > 60 or not np.isfinite(trace).all()
                or any(x[0] != i or x[3] <= 0. for i, x in enumerate(trace, 1))):
            raise ValueError("Invalid training trajectory")
        best = trace[0]
        for point in trace[1:]:
            if point[0] - best[0] > 20:
                raise ValueError("Exceeded patience")
            if point[2] < best[2]:
                best = point
        if (best[0] != r["epoch"] or best[2] != r["loss"]
                or len(trace) != min(60, best[0]+20)):
            raise ValueError("Invalid validation checkpoint")
    if min(records, key=lambda r:r["loss"])["seed"] != training["selected"]:
        raise ValueError("Invalid seed selection")


def assess(path, fits, directory):
    directory.mkdir(parents=True, exist_ok=True)
    with np.load(path) as loaded:
        panel = dict(loaded)
    log = fits/"training.json"
    training = json.loads(log.read_text())
    check_selection(training)
    manifest = dict(input_sha256=digest(path), numpy=np.__version__,
                    selected=training["selected"], max_block_error={})
    all_rows = []
    for item in training["records"]:
        seed = item["seed"]
        checkpoint = fits/f"seed{seed}.json"
        compact = fits/f"weights{seed}.json"
        if checkpoint.exists():
            (directory/compact.name).write_text(encode(json.loads(checkpoint.read_text())))
        elif fits.resolve() != directory.resolve():
            (directory/compact.name).write_bytes(compact.read_bytes())
        model = decode(directory/compact.name)
        if canonical_hash(model)!=item["sha256"] or any(
                item[k] != model[k] for k in ("seed", "epoch", "loss")):
            raise ValueError("Checkpoint mismatch")
        coarse = scores(panel, model, False)
        fine = scores(panel, model, True)
        delta = np.max(np.abs(np.asarray(fine[1:3])-np.asarray(coarse[1:3])))
        print(seed, "largest block change", delta, flush=True)
        if delta>1.e-3:
            raise ValueError("Need finer integration")
        manifest["max_block_error"][seed] = float(delta)
        edges = panel["edges"]
        rows = [dict(dataset="SCEDC_30", start=a, end=b, events=int(n),
                     nkf=raw, nkf_online=online, nkf_exposure=mass, nkf_scale=scale)
                for a, b, n, raw, online, mass, scale in
                zip(edges[:-1], edges[1:], *fine, strict=True)]
        if seed == training["selected"]:
            write(directory/"blocks.csv", rows)
        all_rows.extend(dict(seed=seed, **row) for row in rows)
    write(directory/"all_seeds.csv", all_rows)
    (directory/"training.json").write_bytes(log.read_bytes())
    manifest["outputs"] = {name:digest(directory/name) for name in
                           ("all_seeds.csv", "training.json", "blocks.csv",
                            "weights1.json", "weights2.json", "weights3.json")}
    (directory/"manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("panel", "fits", "directory"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    assess(args.panel, args.fits, args.directory)
