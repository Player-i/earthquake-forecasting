"""Checks of the delivered models: rates against brute-force sums, and expected counts against numerical
integrals (time by adaptive quadrature per parent, space by a polar quadrature of each parent's distance kernel
over the zone polygon, background by a grid over the polygon)."""
import numpy as np
import shapely
from scipy.integrate import quad

R_E = 6378.1


def hav_km(la1, lo1, la2, lo2):
    la1, lo1, la2, lo2 = map(np.radians, (la1, lo1, la2, lo2))
    s1, s2 = np.sin(0.5 * (la2 - la1)), np.sin(0.5 * (lo2 - lo1))
    h = np.minimum(s1 * s1 + np.cos(la1) * np.cos(la2) * s2 * s2, 1.0)
    return 2.0 * R_E * np.arcsin(np.sqrt(h))


def brute_rate(model, qt, qla, qlo, delay):
    """mu + sum over parents, written out with plain loops over query points."""
    p = model.parents(delay)
    tau, rho = p["tau"], p["rho"]
    bm = p["bm"]
    out = np.zeros(len(qt))
    for k in range(len(qt)):
        r2 = hav_km(qla[k], qlo[k], bm["la"], bm["lo"]) ** 2
        e = r2 / (2.0 * bm["bw_sq"])
        bg = np.sum(np.where(e < 40.0, bm["w"] * np.exp(-e), 0.0)) / (2.0 * np.pi * bm["bw_sq"])
        s = p["bg_scale"] * bg
        for name, ps in p["sets"].items():
            for j in range(ps["t"].size):
                if not ps["t"][j] < qt[k] - delay:
                    continue
                dt = qt[k] - ps["t"][j]
                r = hav_km(qla[k], qlo[k], ps["la"][j], ps["lo"][j])
                s += np.exp(ps["A"][j] - dt / tau) * (dt + ps["c"][j]) ** (-1.0 - ps["om"][j]) * (r * r + ps["D"][j]) ** (-1.0 - rho)
        out[k] = s
    return out


def spatial_share(la0, lo0, D, rho, poly, nr=400, nth=360):
    """In-polygon share of the normalised distance kernel rho D^rho (r^2 + D)^(-1-rho) / pi around (la0, lo0),
    by a polar quadrature (midpoints in u = 1 - (1 + r^2/D)^-rho, i.e. equal-probability rings, and angle)."""
    u = (np.arange(nr) + 0.5) / nr
    r = np.sqrt(D * ((1.0 - u) ** (-1.0 / rho) - 1.0))
    th = (np.arange(nth) + 0.5) / nth * 2.0 * np.pi
    la = la0 + r[:, None] * np.cos(th)[None, :] / 111.195
    lo = lo0 + r[:, None] * np.sin(th)[None, :] / (111.195 * np.cos(np.radians(la0)))
    return float(shapely.contains_xy(poly, la.ravel(), lo.ravel()).mean())


def time_integral_quad(c, om, tau, lo, hi):
    f = lambda x: np.exp(-x / tau) * (x + c) ** (-1.0 - om)
    pts = [p for p in (lo + c * 10 ** k for k in range(0, 8)) if lo < p < hi]
    v, _ = quad(f, lo, hi, points=pts or None, limit=500, epsabs=0.0, epsrel=1e-10)
    return v


def expected_numeric(model, T1, T2, delay, g, n_space=None, rng=None, grid_deg=0.1):
    """Expected M >= mc count in [T1, T2): background by a grid integral of mu over the polygon; triggered by
    per-parent time quadrature times a polar quadrature of the in-zone share (all parents whose time integral
    is above 1e-9 of the total, or a random n_space of them, scaled)."""
    p = model.parents(delay)
    poly = p["poly"]
    minx, miny, maxx, maxy = poly.bounds                      # (lat, local lon) coordinates
    la = np.arange(minx + grid_deg / 2, maxx, grid_deg)
    lo = np.arange(miny + grid_deg / 2, maxy, grid_deg)
    LA, LO = np.meshgrid(la, lo, indexing="ij")
    inside = shapely.contains_xy(poly, LA.ravel(), LO.ravel())
    qla, qlo = LA.ravel()[inside], LO.ravel()[inside]
    cell = (grid_deg * 111.195) ** 2 * np.cos(np.radians(qla))
    mu = model.mu(qla, qlo, delay)
    bg_num = float(np.sum(mu * cell)) * (T2 - T1)
    trig_num, trig_model = 0.0, 0.0
    for name, ps in p["sets"].items():
        sel = np.nonzero(ps["t"] < T2 - delay)[0]
        if sel.size == 0:
            continue
        tis = np.array([time_integral_quad(ps["c"][j], ps["om"][j], p["tau"], max(T1 - ps["t"][j], delay), T2 - ps["t"][j])
                        if T2 - ps["t"][j] > max(T1 - ps["t"][j], delay) else 0.0 for j in sel])
        unit = np.exp(ps["A"][sel]) * np.pi * ps["D"][sel] ** (-p["rho"]) / p["rho"]      # whole-plane count per unit time integral
        contrib = unit * tis
        keep = sel[contrib > 1e-9 * max(contrib.sum(), 1e-300)]
        kk = np.isin(sel, keep)
        if n_space is not None and keep.size > n_space:
            pick = rng.choice(np.nonzero(kk)[0], n_space, replace=False, p=contrib[kk] / contrib[kk].sum())
            shares = np.array([spatial_share(ps["la"][sel[i]], ps["lo"][sel[i]], ps["D"][sel[i]], p["rho"], poly) for i in pick])
            ratio = np.mean(shares / np.maximum(ps["fin"][sel[pick]], 1e-12))
            trig_num += float(np.sum(contrib[kk] * ps["fin"][sel[kk]])) * ratio
        else:
            shares = np.array([spatial_share(ps["la"][j], ps["lo"][j], ps["D"][j], p["rho"], poly) for j in sel[kk]])
            trig_num += float(np.sum(contrib[kk] * shares))
        trig_model += float(np.sum(contrib * ps["fin"][sel]))
    return dict(bg_num=bg_num, bg_model=p["bg_day"] * (T2 - T1), trig_num=trig_num, trig_model_fin=trig_model)
