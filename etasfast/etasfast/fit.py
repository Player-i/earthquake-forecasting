"""Fast EM inversion of space-time ETAS, reproducing etas.inversion.ETASParameterCalculation (ETH etas 4.1.0).

What is the same as the package: catalog filtering and magnitude rounding, the source-target pairs and
their distance cutoffs (Wells & Coppersmith subsurface rupture length x coppersmith_multiplier), the
triggering kernel, the place-dependent ("free") background, the optional extra background term
(bg_term, with its rate iota), the maximization-step objective and gradient, parameter bounds, and the
stopping rule (sum of parameter changes < 0.001).

What differs: the heavy loops are in C on both cores, and each maximization step is solved in C with
damped Newton steps (exact second derivatives of the pair sums, finite differences of the cheap rest
for the three time parameters) instead of L-BFGS-B. The pair sums at each Newton point come from a
10-term Taylor series around the step's start (one pass over the pairs, redone if a point moves out of
the series' range), so a Newton step costs a loop over sources. mode="reference" uses the package's own
inner optimizer; mode="fast" with a tolerance below 0.001 finishes the outer loop with Anderson
acceleration once the plain EM step is small.
"""
import time as _time

import numpy as np
import pandas as pd
import shapely
from scipy.special import gammaln
from shapely.geometry import Polygon

from etas.inversion import RANGES, polygon_surface, round_half_up
from etas.mc_b_est import estimate_beta_tinti

from .core import C, lib, cd, KM

PARAMS = ("log10_mu", "log10_iota", "log10_k0", "a", "log10_c", "omega", "log10_tau", "log10_d", "gamma", "rho")
LN10 = np.log(10.0)
TOL = 0.001
_STATS = {"eval": 0, "hess": 0, "pass": 0}   # counters of the C maximization steps (diagnostics)


def albers_area_km2(coords):
    """Area (km2) of a (lat, lon) polygon in the Albers equal-area projection that
    etas.inversion.polygon_surface uses (GRS80 ellipsoid, standard parallels at the polygon's latitude
    bounds, lat_0 = lon_0 = 0), computed with Snyder's (1987) formulas instead of building a pyproj
    transformer for each region. Matches polygon_surface to ~1e-12 (checked on every zone)."""
    pts = np.asarray(coords, float)
    a_ax, f = 6378137.0, 1 / 298.257222101
    e2 = 2 * f - f * f
    e = np.sqrt(e2)
    lat1, lat2 = np.radians(pts[:, 0].min()), np.radians(pts[:, 0].max())

    def q(phi):
        s = np.sin(phi)
        return (1 - e2) * (s / (1 - e2 * s * s) - 1 / (2 * e) * np.log((1 - e * s) / (1 + e * s)))

    def m(phi):
        s = np.sin(phi)
        return np.cos(phi) / np.sqrt(1 - e2 * s * s)

    q1, q2, m1, m2 = q(lat1), q(lat2), m(lat1), m(lat2)
    n = (m1 * m1 - m2 * m2) / (q2 - q1) if abs(lat1 - lat2) > 1e-10 else np.sin(lat1)
    Cc = m1 * m1 + n * q1
    rho0 = a_ax * np.sqrt(Cc - n * q(0.0)) / n
    phi, lam = np.radians(pts[:, 0]), np.radians(pts[:, 1])
    rho = a_ax * np.sqrt(Cc - n * q(phi)) / n
    th = n * lam
    x, y = rho * np.sin(th), rho0 - rho * np.cos(th)
    return float(abs(0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)) / 1e6)


class Zone:
    """Prepared data of one region: sources, targets and pairs (ordered by source)."""

    def __init__(self, catalog, shape_coords, mc, delta_m=0.1, auxiliary_start="1990-01-01 00:00:00",
                 timewindow_start="2000-01-01 00:00:00", timewindow_end="2020-01-01 00:00:00",
                 coppersmith_multiplier=100, earth_radius=6378.1, bw_sq=900.0, bg_term=None):
        t_prep = _time.perf_counter()
        self.aux0, self.tw0, self.tw1 = (pd.Timestamp(x) for x in (auxiliary_start, timewindow_start, timewindow_end))
        self.mc, self.m_ref, self.delta_m, self.bw_sq = float(mc), float(mc), float(delta_m), float(bw_sq)
        self.mc_min = self.m_ref - self.delta_m / 2
        self.earth_radius = float(earth_radius)
        cat = catalog.copy()
        cat["time"] = pd.to_datetime(cat["time"])
        cat = cat[(cat.time >= self.aux0) & (cat.time < self.tw1)]
        self.poly = Polygon(shape_coords)
        self.area = float(polygon_surface(self.poly))
        cat = cat[shapely.intersects_xy(self.poly, cat.latitude.to_numpy(float), cat.longitude.to_numpy(float))]
        cat = cat.sort_values(by="time")
        if self.delta_m > 0:
            cat["magnitude"] = round_half_up(cat["magnitude"] / self.delta_m) * self.delta_m
        cat = cat[cat.magnitude >= self.mc]
        if (cat.time == self.tw0).any():
            raise ValueError("an event at exactly timewindow_start: the package treats it inconsistently")
        self.catalog = cat
        tns = cat.time.to_numpy().astype("datetime64[ns]").astype(np.int64)
        tgt_mask = (cat.time > self.tw0).to_numpy()
        self.n_s, self.n_t = len(cat), int(tgt_mask.sum())
        # sources: every event above completeness from auxiliary_start on
        self.s_t = C(tns, np.int64)
        self.s_mag = C(cat.magnitude.to_numpy(float))
        self.s_lat, self.s_lon = C(np.radians(cat.latitude.to_numpy(float))), C(np.radians(cat.longitude.to_numpy(float)))
        self.s_m = C(self.s_mag - self.mc_min)
        self.s_end = C((self.tw1.value - tns) / 86400e9)
        self.s_start = C(np.clip((self.tw0.value - tns) / 86400e9, 0, None))
        ssrl = np.power(10, 0.59 * self.s_mag - 2.44)
        self.s_range_sq = C(np.square(ssrl * coppersmith_multiplier))
        self.s_tgt = C(np.where(tgt_mask, np.cumsum(tgt_mask) - 1, -1), np.int32)
        # targets: events after timewindow_start
        self.t_t = C(tns[tgt_mask], np.int64)
        self.t_lat, self.t_lon = self.s_lat[tgt_mask].copy(), self.s_lon[tgt_mask].copy()
        self.t_mag = self.s_mag[tgt_mask].copy()
        self.t_ids = cat.index.to_numpy()[tgt_mask]
        self.zeta = np.ones(self.n_t)
        self.xi = np.ones(self.n_s)
        self.T = (self.tw1 - self.tw0) / pd.Timedelta(days=1)
        self.beta = float(estimate_beta_tinti(self.t_mag - self.mc, mc=0, delta_m=self.delta_m))
        self.bg_term = None
        if bg_term is not None:
            b = np.asarray(bg_term, float)[tgt_mask] if len(bg_term) == len(cat) else np.asarray(bg_term, float)
            self.bg_term = C(b / b.sum() * len(b))
        # pairs
        offs = np.zeros(self.n_s + 1, np.int64)
        lib.ef_build_pairs(0, self.n_s, self.s_t, self.s_lat, self.s_lon, self.s_range_sq, self.n_t, self.t_t, self.t_lat,
                           self.t_lon, self.earth_radius, offs, None, None, None)
        offs = np.cumsum(offs)
        self.offs = C(offs, np.int64)
        n_p = int(offs[-1])
        self.p_tgt, self.p_s2, self.p_dt = np.empty(n_p, np.int32), np.empty(n_p), np.empty(n_p)
        lib.ef_build_pairs(1, self.n_s, self.s_t, self.s_lat, self.s_lon, self.s_range_sq, self.n_t, self.t_t, self.t_lat,
                           self.t_lon, self.earth_radius, self.offs, self.p_tgt.ctypes.data, self.p_s2.ctypes.data,
                           self.p_dt.ctypes.data)
        self.n_pairs = n_p
        # fixed by the pairs: which targets have one, each source's nearest pair (squared km), the shortest delay
        self.has_pair = C(np.bincount(self.p_tgt, minlength=self.n_t) > 0, np.int8)
        cnt = np.diff(self.offs)
        self.mins2 = np.zeros(self.n_s)
        if n_p:
            nz = cnt > 0
            self.mins2[nz] = np.minimum.reduceat(self.p_s2, self.offs[:-1][nz])
        self.mins2 = C(self.mins2)
        self.mindt = float(self.p_dt.min()) if n_p else 1.0
        self.start_u, self.start_inv = np.unique(self.s_start, return_inverse=True)
        self.end_u, self.end_inv = np.unique(self.s_end, return_inverse=True)
        self.start_u, self.end_u = C(self.start_u), C(self.end_u)
        self.start_inv, self.end_inv = C(self.start_inv, np.int32), C(self.end_inv, np.int32)
        self.prepare_s = _time.perf_counter() - t_prep


class _MStep:
    """Objective of the maximization step (to maximize), with gradient and Hessian, by the 8 parameters
    log10_k0, a, log10_c, omega, log10_tau, log10_d, gamma, rho."""

    H_FD = np.array([1e-4, 1e-4, 1e-4])   # steps for the time columns (log10_c, omega, log10_tau)

    def __init__(self, z, w, lhat, sums3=None):
        self.z, self.w, self.lhat = z, C(w), C(lhat)
        self.gl = float(gammaln(self.lhat + 1).sum())
        if sums3 is None:
            acc = np.empty(12)
            lib.ef_pair_sums(z.n_s, z.offs, z.p_s2, z.p_dt, self.w, z.s_m, 1.0, 0.0, 1.0, acc)
            sums3 = acc[9:12]
        self.W, self.Wm, self.Wt = sums3
        self.n_eval = 0
        self._cols = None        # time columns of the rest's Hessian, computed once per maximization step

    def rest(self, x):
        z = self.z
        xx = C(x)
        val, grad, out8 = np.empty(1), np.empty(8), np.empty(8)
        lib.ef_rest(xx.ctypes.data, z.n_s, z.s_m.ctypes.data, self.lhat.ctypes.data, self.gl, len(z.start_u), z.start_u.ctypes.data,
                    z.start_inv.ctypes.data, len(z.end_u), z.end_u.ctypes.data, z.end_inv.ctypes.data, self.W, self.Wm, self.Wt,
                    val.ctypes.data, grad.ctypes.data, out8.ctypes.data)
        return float(val[0]), grad, out8

    def __call__(self, x, hess=True):
        z = self.z
        self.n_eval += 1
        log10_k0, a, log10_c, om, log10_tau, log10_d, gam, rho = x
        c, d = 10.0 ** log10_c, 10.0 ** log10_d
        acc = np.empty(9)
        lib.hot_pair_sums(z.n_s, z.offs.ctypes.data, z.p_s2.ctypes.data, z.p_dt.ctypes.data, self.w.ctypes.data, z.s_m.ctypes.data,
                          d, gam, c, acc.ctypes.data)
        S_lq, S_r, S_mr, S_rr, S_mrr, S_m2rr, S_ltc, S_itc, S_itc2 = acc[:9]
        vr, gr, o8 = self.rest(x)
        val = vr - (1 + rho) * S_lq - (1 + om) * S_ltc
        g = gr.copy()
        g[2] += -(1 + om) * S_itc * LN10 * c
        g[3] += -S_ltc
        g[5] += -(1 + rho) * S_r * LN10
        g[6] += -(1 + rho) * S_mr
        g[7] += -S_lq
        if not hess:
            return val, g, None
        H = np.zeros((8, 8))

        def add(p, q, v):
            H[p, q] += v
            if p != q:
                H[q, p] += v
        # pair sums, exact
        add(5, 5, -(1 + rho) * S_rr * LN10 ** 2)
        add(5, 6, -(1 + rho) * S_mrr * LN10)
        add(6, 6, -(1 + rho) * S_m2rr)
        add(5, 7, -S_r * LN10)
        add(6, 7, -S_mr)
        d1, d2 = -(1 + om) * S_itc, (1 + om) * S_itc2
        add(2, 2, LN10 ** 2 * (c * d1 + c * c * d2))
        add(2, 3, LN10 * c * (-S_itc))
        # the rest, exact for log10_k0, a, log10_d, gamma, rho
        A, Am, Amm, Aq, Amq, Aqq, E, Em = o8
        W, Wm = self.W, self.Wm
        idx = [0, 1, 5, 6, 7]
        Hn = np.array([
            [-A, -Am, rho * A, rho * Am, -Aq],
            [-Am, -Amm, rho * Am, rho * Amm, -Amq],
            [rho * A, rho * Am, -rho ** 2 * A, -rho ** 2 * Am, rho * Aq - E + W],
            [rho * Am, rho * Amm, -rho ** 2 * Am, -rho ** 2 * Amm, rho * Amq - Em + Wm],
            [-Aq, -Amq, rho * Aq - E + W, rho * Amq - Em + Wm, -Aqq + E / rho ** 2 - W / rho ** 2]])
        sc = np.array([LN10, 1.0, LN10, 1.0, 1.0])
        Hn = Hn * sc[:, None] * sc[None, :]
        for ii, p in enumerate(idx):
            for jj in range(ii, len(idx)):
                add(p, idx[jj], Hn[ii, jj])
        # the rest, time columns (log10_c, omega, log10_tau) by forward differences of its (cheap) gradient
        cols = {}
        for k, kk in enumerate((2, 3, 4)):
            xp = np.array(x, float)
            xp[kk] += self.H_FD[k]
            cols[kk] = (self.rest(xp)[1] - gr) / self.H_FD[k]
        for kk in (2, 3, 4):
            for p in idx:
                add(p, kk, cols[kk][p])
        for p in (2, 3, 4):
            for q in (2, 3, 4):
                if q >= p:
                    add(p, q, 0.5 * (cols[q][p] + cols[p][q]))
        return val, g, H


def ctypes_byref(x):
    import ctypes
    return ctypes.byref(x)


def _newton(f, x0, lo, hi, max_it=200):
    """Maximize f (value, gradient, Hessian) within bounds by damped (Levenberg) Newton steps with an
    active set. Stops at the noise floor: predicted gain below 1e-13 of |value| (and >= 1e-10 absolute)."""
    x = np.clip(np.array(x0, float), lo, hi)
    val, g, H = f(x)
    lam = 0.0
    for _ in range(max_it):
        at_lo = (x <= lo + 1e-12) & (g < 0)
        at_hi = (x >= hi - 1e-12) & (g > 0)
        free = ~(at_lo | at_hi)
        if not free.any():
            break
        gf, Hf = g[free], -H[np.ix_(free, free)]          # minimize -value: Hessian -H
        dscale = np.maximum(np.abs(np.diag(Hf)), 1e-12)
        accepted = False
        for _try in range(60):
            M = Hf + lam * np.diag(dscale)
            try:
                L = np.linalg.cholesky(M)
            except np.linalg.LinAlgError:
                lam = max(4 * lam, 1e-8)
                continue
            p = np.linalg.solve(L.T, np.linalg.solve(L, gf))   # ascent direction for value
            pred = gf @ p - 0.5 * p @ Hf @ p
            if pred < max(1e-13 * abs(val), 1e-10):
                return x, val, g
            xn = x.copy()
            xn[free] = np.clip(x[free] + p, lo[free], hi[free])
            vn, gn, Hn = f(xn)
            gain = vn - val
            if np.isfinite(vn) and (gain >= 1e-4 * pred or (pred < 1e-9 * abs(val) and gain >= -1e-12 * abs(val))):
                x, val, g, H = xn, vn, gn, Hn
                lam = lam / 4 if lam > 1e-10 else 0.0
                accepted = True
                break
            lam = max(4 * lam, 1e-6)
        if not accepted:
            break
    return x, val, g


def _conv_diff(old, new, volume_time):
    """The package's stopping measure (etas.inversion._convergence_difference)."""
    diff = float(np.sum(np.abs(np.asarray(old[2:], float) - np.asarray(new[2:], float))))
    for k in (0, 1):
        a, b = old[k], new[k]
        if a is None or b is None or not (np.isfinite(a) and np.isfinite(b)):
            continue
        diff += min(abs(a - b), volume_time * abs(10.0 ** a - 10.0 ** b))
    return diff


def estep(z, theta, pbg_prev, free_background=True, moments=True):
    """One expectation step. theta: 10 values in PARAMS order. Returns a dict. With moments=True the same
    pass over the pairs also gives the maximization step's series moments at theta (ms, mt)."""
    n_s, n_t, n_p = z.n_s, z.n_t, z.n_pairs
    w, lhat = np.empty(n_p), np.empty(n_s)
    mu, tot, pbg, pind, ptrig = (np.empty(n_t) for _ in range(5))
    ih = np.empty(1)
    sums3 = np.empty(3)
    ms, mt = np.empty(n_s * (KM + 1)), np.full(KM + 1, np.nan)
    mu_const = 10.0 ** theta[0] if theta[0] is not None and np.isfinite(theta[0]) else 0.0
    iota = 10.0 ** theta[1] if (z.bg_term is not None and theta[1] is not None) else 0.0
    bgp = z.bg_term.ctypes.data if z.bg_term is not None else None
    pb, th = C(pbg_prev), C(np.asarray(theta[2:], float))
    p = lambda a_: a_.ctypes.data
    n_hat = lib.ef_estep_fast(n_s, p(z.offs), p(z.p_tgt), p(z.p_s2), p(z.p_dt), p(z.s_m), p(z.xi), p(z.s_tgt), n_t, p(z.zeta), p(pb),
                              int(free_background), z.bw_sq, z.T, mu_const, bgp, iota, p(th),
                              p(w), p(lhat), p(mu), p(tot), p(pbg), p(pind), p(ptrig), p(ih), p(sums3), p(z.has_pair),
                              int(bool(np.all(z.xi == 1.0))), p(ms) if moments else None, p(mt) if moments else None)
    return dict(w=w, lhat=lhat, mu=mu, tot=tot, P_background=pbg, P_induced=pind, P_triggered=ptrig, n_hat=n_hat, i_hat=float(ih[0]),
                sums3=sums3, ms=ms, mt=mt)


_LO = C([r[0] for r in RANGES[2:]])
_HI = C([r[1] for r in RANGES[2:]])


def _mstep(z, theta_old, e, inner="newton"):
    """One maximization step. inner="newton": all in C (ef_mstep: pair sums by series from one pass
    over the pairs, damped Newton); "newton_py": the same Newton steps driven from Python with a pass
    over the pairs per evaluation (the earlier version, kept as a check); "lbfgsb": the package's own
    inner optimizer (scipy L-BFGS-B, tol 1e-12) on the C objective."""
    lo, hi = _LO, _HI
    x0 = C(np.asarray(theta_old[2:], float))
    if inner == "newton":
        lhat, w = e["lhat"], e["w"]
        gl = float(gammaln(lhat + 1).sum())
        W, Wm, Wt = e["sums3"]
        x = np.empty(8)
        info = np.zeros(4, np.int32)
        lib.ef_mstep(z.n_s, z.offs.ctypes.data, z.p_s2.ctypes.data, z.p_dt.ctypes.data, w.ctypes.data, z.s_m.ctypes.data,
                     lhat.ctypes.data, gl, len(z.start_u), z.start_u.ctypes.data, z.start_inv.ctypes.data, len(z.end_u),
                     z.end_u.ctypes.data, z.end_inv.ctypes.data, W, Wm, Wt, z.mins2.ctypes.data, z.mindt, x0.ctypes.data,
                     lo.ctypes.data, hi.ctypes.data, x.ctypes.data, info.ctypes.data, e["ms"].ctypes.data, e["mt"].ctypes.data)
        with np.errstate(divide="ignore"):
            log10_mu = float(np.log10(e["n_hat"] / (z.area * z.T)))
            log10_iota = float(np.log10(e["i_hat"] / (z.area * z.T))) if z.bg_term is not None else None
        _STATS["eval"] += int(info[0]); _STATS["hess"] += int(info[1]); _STATS["pass"] += int(info[2])
        return [log10_mu, log10_iota, *map(float, x)], int(info[0])
    obj = _MStep(z, e["w"], e["lhat"], e.get("sums3"))
    if inner == "lbfgsb":
        # the package's own inner optimizer and settings (scipy L-BFGS-B, tol 1e-12), on the C objective
        from scipy.optimize import minimize

        def fun(x):
            v, g, _ = obj(x, hess=False)
            return -v, -g
        x = minimize(fun, x0=x0, jac=True, bounds=list(zip(lo, hi)), tol=1e-12).x
    elif inner == "newton_py":
        x, val, g = _newton(obj, x0, lo, hi)
    else:
        raise ValueError(inner)
    with np.errstate(divide="ignore"):
        log10_mu = float(np.log10(e["n_hat"] / (z.area * z.T)))
        log10_iota = float(np.log10(e["i_hat"] / (z.area * z.T))) if z.bg_term is not None else None
    return [log10_mu, log10_iota, *map(float, x)], obj.n_eval


def fit(z, theta0, free_background=True, mode="fast", max_iterations=500, tol=None, inner=None, switch_tol=1e-3,
        verbose=False):
    """EM inversion. theta0: dict with the package's parameter names.

    mode="fast" (default): exact Newton maximization steps on the package's EM path. With the default
    tol=0.001 this is the package's stopping rule; with a smaller tol, once the step falls below
    switch_tol the outer loop is finished by Anderson acceleration (tol=1e-6 reaches the fixed point
    itself, about 1000x more tightly than the package's rule).
    mode="reference": the package's inner optimizer too (scipy L-BFGS-B, tol 1e-12), on the C objective.
    Returns a dict with the parameters, iterations, the last expectation step and timings."""
    if tol is None:
        tol = TOL
    if inner is None:
        inner = "lbfgsb" if mode == "reference" else "newton"
    t0 = _time.perf_counter()
    theta = [theta0.get(k) for k in PARAMS]
    if z.bg_term is not None and theta[1] is None:
        theta[1] = -6.5
    pbg = np.full(z.n_t, 0.1)
    n_eval = 0
    i = 0
    diff = 100.0
    history = []
    if mode == "reference":
        while diff >= tol:
            if max_iterations is not None and i >= max_iterations:
                break
            e = estep(z, theta, pbg, free_background, moments=(inner == "newton"))
            pbg = e["P_background"]
            new, ne = _mstep(z, theta, e, inner)
            n_eval += ne
            diff = _conv_diff(theta, new, z.area * z.T)
            theta = new
            history.append(diff)
            i += 1
            if verbose:
                print(i, round(diff, 6), [round(v, 5) for v in theta[2:]])
    elif mode == "fast":
        # follow the plain EM path (Newton inner steps) until its step falls below switch_tol, so the
        # fit stays in the basin of the fixed point the package's own path leads to; then finish with
        # Anderson acceleration to a tight tolerance
        while diff >= max(switch_tol, tol) and i < max_iterations:
            e = estep(z, theta, pbg, free_background)
            pbg = e["P_background"]
            new, ne = _mstep(z, theta, e, "newton")
            n_eval += ne
            diff = _conv_diff(theta, new, z.area * z.T)
            theta = new
            history.append(diff)
            i += 1
        if diff >= tol:
            theta, pbg, i2, ne, h2 = _anderson(z, theta, pbg, free_background, max_iterations - i, tol, verbose)
            i += i2
            n_eval += ne
            history += h2
    else:
        raise ValueError(mode)
    e = estep(z, theta, pbg, free_background, moments=False)
    out = dict(theta=dict(zip(PARAMS, theta)), iterations=i, n_eval=n_eval, n_hat=e["n_hat"], i_hat=e["i_hat"],
               P_background=e["P_background"], P_triggered=e["P_triggered"], lhat=e["lhat"], history=history,
               invert_s=_time.perf_counter() - t0, beta=z.beta, area=z.area)
    return out


def _em_map(z, theta, pbg, free_background):
    """One EM iteration as a map on (theta, P_background)."""
    e = estep(z, theta, pbg, free_background)
    new, ne = _mstep(z, theta, e)
    return new, e["P_background"], ne


FAST_TOL = 1e-6


def _anderson(z, theta, pbg, free_background, max_iterations, tol, verbose, m=5):
    """Anderson acceleration (type II, memory m, Walker & Ni 2011) of the EM map on the state
    (8 kernel parameters, background probabilities). Stops when a plain EM step from the current
    point changes the parameters by less than tol (the package's measure), and returns that step."""
    lo = np.array([r[0] for r in RANGES[2:]], float)
    hi = np.array([r[1] for r in RANGES[2:]], float)
    vol = z.area * z.T
    n_eval, history = 0, []
    finite = None
    X, Fx = [], []          # history of states and their images

    def pack(th, pb):
        return np.concatenate([np.asarray(th[2:], float), pb[finite]])

    def unpack(v, th_ref, pb_ref):
        th = [th_ref[0], th_ref[1], *np.clip(v[:8], lo, hi)]
        pb = pb_ref.copy()
        pb[finite] = np.clip(v[8:], 0.0, 1.0)
        return th, pb

    it = 0
    best = np.inf
    while it < max_iterations:
        th1, pb1, ne = _em_map(z, theta, pbg, free_background)
        n_eval += ne
        it += 1
        if finite is None:
            finite = np.isfinite(pb1)
            pbg = np.where(finite, pbg, np.nan)
        d = _conv_diff(theta, th1, vol)
        history.append(d)
        if verbose:
            print(it, f"{d:.3e}", len(X))
        if d < tol:
            theta, pbg = th1, pb1
            break
        x, fx = pack(theta, pbg), pack(th1, pb1)
        if d > 10 * best and X:            # safeguard: restart the memory after a bad extrapolation
            X, Fx = [], []
        best = min(best, d)
        X.append(x)
        Fx.append(fx)
        if len(X) > m + 1:
            X.pop(0)
            Fx.pop(0)
        if len(X) == 1:
            theta, pbg = th1, pb1
            continue
        Rk = [f - x_ for f, x_ in zip(Fx, X)]
        dR = np.stack([Rk[j + 1] - Rk[j] for j in range(len(Rk) - 1)], 1)
        dF = np.stack([Fx[j + 1] - Fx[j] for j in range(len(Fx) - 1)], 1)
        gam, *_ = np.linalg.lstsq(dR, Rk[-1], rcond=None)
        xn = Fx[-1] - dF @ gam
        theta, pbg = unpack(xn, th1, pb1)
    return theta, pbg, it, n_eval, history


def _squarem(z, theta, pbg, free_background, max_iterations, tol, verbose):
    """SQUAREM (scheme S3) on the state (8 kernel parameters, background probabilities), with the
    package's stopping measure applied to plain EM steps."""
    lo = np.array([r[0] for r in RANGES[2:]], float)
    hi = np.array([r[1] for r in RANGES[2:]], float)
    n_eval, i, history = 0, 0, []
    vol = z.area * z.T

    def pack(th, pb):
        return np.concatenate([np.asarray(th[2:], float), np.nan_to_num(pb, nan=0.0)])

    nanmask = None
    while i < max_iterations:
        th1, pb1, ne = _em_map(z, theta, pbg, free_background); n_eval += ne; i += 1
        d1 = _conv_diff(theta, th1, vol)
        history.append(d1)
        if d1 < tol:
            theta, pbg = th1, pb1
            break
        th2, pb2, ne = _em_map(z, th1, pb1, free_background); n_eval += ne; i += 1
        d2 = _conv_diff(th1, th2, vol)
        history.append(d2)
        if d2 < tol:
            theta, pbg = th2, pb2
            break
        x0, x1, x2 = pack(theta, pbg), pack(th1, pb1), pack(th2, pb2)
        r, v = x1 - x0, x2 - 2 * x1 + x0
        nv = np.linalg.norm(v)
        alpha = -np.linalg.norm(r) / nv if nv > 0 else -1.0
        alpha = min(alpha, -1.0)
        while True:
            xa = x0 - 2 * alpha * r + alpha ** 2 * v
            ka = np.clip(xa[:8], lo, hi)
            pa = np.clip(xa[8:], 0.0, 1.0)
            pa = np.where(np.isnan(pb2), np.nan, pa)
            th_a = [th2[0], th2[1], *ka]
            th_s, pb_s, ne = _em_map(z, th_a, pa, free_background); n_eval += ne; i += 1
            ds = _conv_diff(th_a, th_s, vol)
            history.append(ds)
            if np.isfinite(ds) and ds <= max(d2, 1e-12) * 1.0 or alpha == -1.0:
                theta, pbg = th_s, pb_s
                break
            alpha = (alpha - 1.0) / 2.0 if alpha < -1.0 else -1.0
            if alpha > -1.0:
                alpha = -1.0
        if verbose:
            print(i, round(history[-1], 6), round(alpha, 3), [round(v_, 5) for v_ in theta[2:]])
        if history[-1] < tol:
            break
    return theta, pbg, i, n_eval, history
