"""Calibration of fetas forecast models for a reporting delay: scale factors on the background and on each
parent set, fitted by maximum likelihood of the observed quakes at or above completeness in a training window,
forecast with that delay (only parents reported at least `delay` before each quake count), with the
observable fraction exp(-beta dmc(t)) of the rate during short-term incompleteness taken out of the
expected count (as the time-varying-completeness fit does)."""
import numpy as np
from scipy.optimize import minimize

import betvc as tv


def zone_rate_parts(model, tg, delay):
    out = {"bg": np.full(tg.size, model.bg_day)}
    for name, s in model.ps.items():
        r = np.zeros(tg.size)
        for i, t in enumerate(tg):
            k = s.t < t - delay
            if k.any():
                dt = t - s.t[k]
                r[i] = np.sum(s.prod[k] * np.exp(-dt / model.tau) * (dt + s.c[k]) ** (-1.0 - s.om[k]))
        out[name] = r
    return out


def unobserved(model, drv_t, drv_m, stai, beta, T1, T2, delay):
    """Expected counts hidden by short-term incompleteness in [T1, T2), per part (background, each set)."""
    F, G, H = stai
    tg, dmc = tv.high_mc_grid(drv_t, drv_m, model.mc, G, H, T1, T2, F=F)
    if tg.size < 2:
        return {k: 0.0 for k in ["bg", *model.ps.keys()]}
    wgt = 1.0 - np.exp(-beta * dmc)
    out = {}
    for k, r in zone_rate_parts(model, tg, delay).items():
        y = wgt * r
        out[k] = float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(tg)))
    return out


def terms(model, M, stai, beta, T1, T2, delay):
    """Per-part rates at the window's observed quakes (at or above their mc_current) and expected counts."""
    k = (M["t"] >= T1) & (M["t"] < T2) & (M["m"] >= M["mcc"] - 1e-9)
    qt, qla, qlo = M["t"][k], M["la"][k], M["lo"][k]
    U = unobserved(model, M["t"], M["m"], stai, beta, T1, T2, delay) if stai is not None else None
    out = dict(rate={"bg": model.mu(qla, qlo)}, E={"bg": model.bg_day * (T2 - T1) - (U["bg"] if U else 0.0)})
    for name in model.ps:
        out["rate"][name] = model.trig(qt, qla, qlo, delay, which=name)
        cb = model.comp_bounds([T1, T2], delay, which=name)
        out["E"][name] = float(cb[1] - cb[0]) - (U[name] if U else 0.0)
    return out


def fit_scales(T, parts, fixed=None):
    """Maximise sum over zones of sum log(sum_p k_p rate_p) - sum_p k_p E_p over the log scales of `parts`
    (others fixed at 1 or at `fixed`)."""
    fixed = fixed or {}

    def nll(x):
        k = dict(zip(parts, np.exp(x)))
        ll = 0.0
        for t in T:
            lam = sum((k.get(p, fixed.get(p, 1.0))) * t["rate"][p] for p in t["rate"])
            ll += np.sum(np.log(lam)) - sum(k.get(p, fixed.get(p, 1.0)) * t["E"][p] for p in t["E"])
        return -ll

    base = nll(np.zeros(len(parts)))
    r = minimize(nll, np.zeros(len(parts)), method="Nelder-Mead", options=dict(xatol=1e-5, fatol=1e-4, maxiter=4000))
    return dict(zip(parts, map(float, np.exp(r.x)))), float(base - r.fun)
