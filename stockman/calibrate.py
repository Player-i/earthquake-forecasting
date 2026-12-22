"""Sensitivity to a target-calibrated ETAS with an auxiliary background map.

Use the same refitted ETH kernels, histories, windows and cells as the standard
arm. Fit nonnegative source and background amplitudes on 1985–2013 targets
only, then score once on each assessment window. No learned forecasts needed.
"""
from copy import copy

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from scipy.special import ndtr

from . import panel
from .catalog import day

START, STOP = map(day, ("1985-01-01", "2014-01-01"))
HALF = panel.STEP / 2
LAT, LON = (32., 37.), (-122., -114.)


def cell_fraction(lat, lon):
    """Uniform spherical mass in each clipped reporting cell."""
    y0, y1 = np.maximum(lat - HALF, LAT[0]), np.minimum(lat + HALF, LAT[1])
    x0, x1 = np.maximum(lon - HALF, LON[0]), np.minimum(lon + HALF, LON[1])
    area = panel.npp.RE**2 * np.radians(x1 - x0) * (np.sin(np.radians(y1)) - np.sin(np.radians(y0)))
    return area / panel.AREA


def auxiliary_map(b, lat, lon):
    """Equal mixture of clipped Gaussians at auxiliary epicenters.

    Use the 5th-neighbor distance, floored at 0.5 km. Work in angular
    coordinates with the longitude scale set at each source latitude.
    Integrate exactly within 8 standard deviations on each axis and
    normalize every component to unit mass inside the rectangle.
    """
    aux = b.t < START
    y, x = b.la[aux], b.lo[aux]
    if len(y) < 6:
        raise ValueError("Insufficient auxiliary history")
    a, z = np.radians(y), np.radians(x)
    unit = np.column_stack((np.cos(a)*np.cos(z), np.cos(a)*np.sin(z), np.sin(a)))
    chord = cKDTree(unit).query(unit, k=[6])[0][:, 0]
    bw = np.maximum(2*panel.npp.RE*np.arcsin(chord/2), .5)
    sy = bw / panel.npp.KM_DEG
    sx = sy / np.cos(a)
    # A square in degrees using the wider bandwidth contains every eligible cell.
    tree = cKDTree(np.column_stack([lat, lon]))
    neighbors = tree.query_ball_point(np.column_stack([y, x]), 8*sx + HALF, p=np.inf)
    src = np.repeat(np.arange(len(y)), [len(v) for v in neighbors])
    dst = np.concatenate(neighbors).astype(int)

    def axis(center, sigma, query, limits):
        left = np.maximum(-8, (limits[0]-center)/sigma)
        right = np.minimum(8, (limits[1]-center)/sigma)
        lo = np.maximum(left[src], (query[dst]-HALF-center[src])/sigma[src])
        hi = np.minimum(right[src], (query[dst]+HALF-center[src])/sigma[src])
        return np.maximum(0, ndtr(hi) - ndtr(lo)) / (ndtr(right)-ndtr(left))[src]

    weight = axis(y, sy, lat, LAT) * axis(x, sx, lon, LON)
    return np.bincount(dst, weight, minlength=len(lat)) / len(y)


def triggered(b, keep):
    """Preserve the original regional fractions when partitioning sources."""
    part = copy(b)
    for field in ("t", "la", "lo", "m", "A", "lnA", "D", "AS", "ASR", "fin"):
        setattr(part, field, getattr(b, field)[keep])
    part.geo = tuple(v[keep] for v in b.geo)
    part.mu = part.bg_day_R = part.bg_day_P = 0.
    return part


def design(b, target, edges):
    """Rows of cell intensities, regional event-time rates and block charges."""
    take = (b.t >= edges[0]) & (b.t < edges[-1]) & (b.m >= target)
    t, y, x = b.t[take], panel.snap(b.la[take]), panel.snap(b.lo[take])
    cell = [cell_fraction(y, x)*b.bg_day_R, auxiliary_map(b, y, x)*b.bg_day_R]
    ground = [np.full(t.size, b.bg_day_R)] * 2
    charge = [np.diff(edges)*b.bg_day_R] * 2
    names = ["uniform", "auxiliary", "large"]
    masks = [b.m >= target]
    if target > b.mc:
        names.append("small")
        masks.append(b.m < target)
    for mask in masks:
        part = triggered(b, mask)
        cell.append(panel.cells(part, t, y, x))
        ground.append(part.rate(t, y, x)[1])
        charge.append(part.expected_region(edges))
    block = np.searchsorted(edges, t, side="right") - 1
    return names, block, np.column_stack(cell), np.column_stack(ground), np.column_stack(charge)


def fit(cell, charge):
    """Maximize sum log(cell @ a) - charge @ a subject to a >= 0."""
    if np.any(charge <= 0) or np.any(cell < 0) or not np.all(cell.sum(1) > 0):
        raise ValueError("Unusable training exposures or cell terms")
    unit = len(cell) / charge
    z = cell*unit

    def objective(w):
        rate = z @ w
        if np.any(rate <= 0):
            return np.inf, np.zeros_like(w)
        return w.sum()-np.log(rate).mean(), 1 - (z / rate[:, None]).mean(0)

    opt = minimize(objective, np.full(len(unit), 1/len(unit)), jac=True,
                   bounds=[(0, None)] * len(unit), method="L-BFGS-B",
                   options=dict(gtol=1e-10, ftol=1e-15, maxls=60))
    if not opt.success or np.max(np.abs(np.minimum(opt.x, opt.jac))) > 1e-6:
        raise RuntimeError(f"Amplitude fit failed: {opt.message}")
    return opt.x*unit


def training():
    rows = []
    for cut in panel.HISTORY:
        b, _ = panel.base(cut, "refit")
        if b.t.max() >= STOP:
            raise ValueError("History extends beyond fitting boundary")
        for target, c in panel.PAIRS:
            if cut != c:
                continue
            names, _, cell, _, charge = design(b, target, np.array([START, STOP]))
            weights = fit(cell, charge.sum(0))
            row = dict(target=target, cut=cut/10, n_fit=len(cell), small=0.)
            row.update(zip(names, weights, strict=True))
            rows.append(row)
            print(f"Calibrated M{target}+ from M{cut/10}+, {len(cell)} fit targets", flush=True)
    return pd.DataFrame(rows)


def evaluate(b, row, period):
    _, first, end, _ = panel.WINDOWS[period]
    edges = np.r_[np.arange(day(first), day(end), 30.), day(end)]
    names, block, cell, ground, charge = design(b, row.target, edges)
    weights = np.array([getattr(row, k) for k in names])
    expected = charge @ weights
    size = len(expected)
    def reward(mat):
        rate = mat @ weights
        if not np.all(rate > 0):
            raise ValueError("Nonpositive rate in target evaluation")
        return np.bincount(block, weights=np.log(rate), minlength=size)
    return pd.DataFrame(dict(period=period, cut=row.cut, target=row.target, model="calibrated",
                             block=np.arange(size), start=edges[:-1], end=edges[1:],
                             n=np.bincount(block, minlength=size), reward=reward(cell),
                             expected=expected, temporal_reward=reward(ground),
                             expected_1=expected, expected_2=expected))


def main():
    coefs = training()
    coefs.to_csv(panel.OUT / "calibrated_coefficients.csv", index=False)
    frames = []
    for period in panel.EVAL:
        for cut in panel.HISTORY:
            b, _ = panel.base(cut, period)
            for row in coefs.loc[coefs.cut == cut/10].itertuples():
                frames.append(evaluate(b, row, period))
        print(f"Computed {period} blocks", flush=True)
    pd.concat(frames, ignore_index=True).to_csv(panel.OUT / "calibrated_blocks.csv", index=False)


if __name__ == "__main__":
    main()
