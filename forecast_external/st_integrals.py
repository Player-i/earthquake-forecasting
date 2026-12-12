"""Independent NumPy score check on a fitted SCEDC point replay.

Call check(*prediction) on the in-memory tuple from st_replay.forecast. This
reuses the fit, predictions, spatial inclusion fractions and integration draws.
It checks point rates, temporal mass, primary scale and full-window score. No
external executable or serialized model is loaded.
"""

from math import fsum

import numpy as np


def _integrate(start, stop, c, tau, omega):
    """Integrate the temporal kernel after substituting v = log(lag + c)."""
    lower = np.log(c + np.maximum(0., start))
    upper = np.log(c + np.maximum(0., stop))
    nodes, weights = np.polynomial.legendre.leggauss(64)
    total = np.zeros_like(lower)
    for node, weight in zip(nodes, weights):
        v = .5 * ((1 - node) * lower + (1 + node) * upper)
        total += weight * np.exp((c - np.exp(v)) / tau - omega * v)
    return total * .5 * (upper - lower)


def check(base, target, test, edges, g, paths, alpha, fit):
    """Recompute every primary point log rate and the two total base exposures."""
    radius = 6378.1
    theta = fit["theta"]
    mag = base.m - fit["m_ref"]
    strength = 10**theta["log10_k0"] * np.exp(theta["a"] * mag)
    width = 10**theta["log10_d"] * np.exp(theta["gamma"] * mag)
    c, tau = 10**theta["log10_c"], 10**theta["log10_tau"]
    omega, rho = theta["omega"], theta["rho"]
    physical_area = radius**2 * np.deg2rad(8) * (np.sin(np.deg2rad(37)) - np.sin(np.deg2rad(32)))
    bg_day = 10**theta["log10_mu"] * base.area
    ids = target.index.to_numpy()
    lat, lon = np.deg2rad(base.la), np.deg2rad(base.lo)
    if np.any(np.diff(base.t) <= 0):
        raise ValueError("Unordered source times")
    is_event = test.is_target.to_numpy()
    np.testing.assert_array_equal(test.ev.to_numpy()[is_event], ids)
    np.testing.assert_allclose(target.time_days - 4018., base.t[ids], rtol=0, atol=1e-10)

    # Sum over the strictly earlier history, one target at a time.
    logs = np.empty(len(ids))
    for j, i in enumerate(ids):
        h = np.sin(.5 * (lat[i] - lat[:i]))**2
        h += np.cos(lat[i]) * np.cos(lat[:i]) * np.sin(.5 * (lon[i] - lon[:i]))**2
        r2 = (2 * radius * np.arcsin(np.sqrt(h)))**2
        dt = base.t[i] - base.t[:i]
        rate = strength[:i] * np.exp(-dt / tau) / (dt + c)**(1 + omega)
        logs[j] = np.log(bg_day / physical_area + (rate / (r2 + width[:i])**(1 + rho)).sum())
    compiled = base.rate(base.t[ids], base.la[ids], base.lo[ids])[0]
    np.testing.assert_allclose(logs, np.log(compiled), rtol=0, atol=1e-7)

    time_mass = _integrate(edges[0] - base.t, edges[-1] - base.t, c, tau, omega)
    mass = time_mass * strength * np.pi / (rho * width**rho)
    region = (mass * base.fin).sum() + bg_day * (edges[-1] - edges[0])
    expected = base.expected_region(edges).sum()
    plane = np.diff(base.cum(edges[[0, -1]])[0]).item()
    np.testing.assert_allclose([mass.sum(), region], [plane, expected], rtol=1e-9, atol=1e-7)

    # Compute the primary full-window likelihood separately from the block reducer.
    count = np.searchsorted(base.t, edges[:-1]) - ids[0]
    prior = paths.v510_previous_mass.to_numpy().cumsum()
    scale = np.clip((200. + count) / (200. + prior), .6, 1.5)
    np.testing.assert_allclose(scale, paths.v510, rtol=0, atol=1e-12)
    blocks = np.floor((test.t.to_numpy() - edges[0]) / 30.).astype(int)
    multiplier = g * scale[blocks]
    offset = np.hypot(target.x.to_numpy(), target.y.to_numpy()) / 6371.
    jac = np.sinc(offset / np.pi) * (radius / 6371.)**2
    cost = region + fsum((multiplier[~is_event] - 1.) * test.L.to_numpy()[~is_event])
    model = (fsum(logs) + fsum(np.log(multiplier[is_event] * jac)) - cost) / len(ids)
    other = (fsum(target.loglam_ts) - fsum(target.intlam)) / len(ids)
    return dict(max_log_rate_error=float(np.abs(logs - np.log(compiled)).max()),
                region_error=float(region - expected), plane_error=float(mass.sum() - plane),
                model_ll=model, stnkf_ll=other, gain=float(np.exp(model - other)))
