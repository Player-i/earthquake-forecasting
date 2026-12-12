"""Forecast v3, steps 3-5: fit each structural upgrade on 2000-2009 (instant likelihood of all M >= mc quakes,
like the ETAS fit itself) and score it against the identically fitted baseline on 2010-2019 (M6+ quakes,
1-hour reporting delay), per week, for 13-week block bootstrap intervals."""
import numpy as np
from scipy.optimize import minimize, minimize_scalar

FIT1, FIT2 = 3652.0, 7305.0          # 2000-01-01, 2010-01-01 (days since 1990-01-01)
EV1, EV2 = 7305.0, 10959.0           # 2010-01-01, 2020-01-03 (the study's week grid)


def fit_targets(zm):
    k = (zm.t >= FIT1) & (zm.t < FIT2)
    return zm.t[k], zm.la[k], zm.lo[k]


def eval_targets(zm, mt=6.0):
    k = (zm.t >= EV1) & (zm.t < EV2) & (zm.m >= mt - 0.05)
    return zm.t[k], zm.la[k], zm.lo[k]


def weeks():
    return EV1 + 7.0 * np.arange(int(round((EV2 - EV1) / 7.0)))


# ---- step 3: sub-completeness parents, weight s, triggering scale kappa ---------------------------------
def fit_sub(P):
    """P: per zone dict(mu, tm, ts, bgL, cm, cs) at the 2000-2009 targets / window. Maximize over (s, kappa)."""
    def nll(x):
        s, kap = np.exp(x)
        ll = 0.0
        for p in P:
            ll += np.sum(np.log(p["mu"] + kap * (p["tm"] + s * p["ts"]))) - (p["bgL"] + kap * (p["cm"] + s * p["cs"]))
        return -ll
    r = minimize(nll, np.log([0.5, 1.0]), method="Nelder-Mead", options=dict(xatol=1e-4, fatol=1e-3))
    s, kap = np.exp(r.x)
    base = -nll(np.log([1e-12, 1.0]))
    return dict(s=float(s), kappa=float(kap), dll=float(-r.fun - base))


# ---- step 4: magnitude-dependent Omori exponent -----------------------------------------------------
def best_kappa(P_w1):
    def nll(lk):
        k = np.exp(lk)
        return -sum(np.sum(np.log(p["mu"] + k * p["tm"])) - (p["bgL"] + k * p["cm"]) for p in P_w1)
    r = minimize_scalar(nll, bounds=(-1.5, 1.5), method="bounded", options=dict(xatol=1e-5))
    return float(np.exp(r.x)), float(-r.fun)


# ---- step 5: tectonic background ----------------------------------------------------------------------
def fit_bg(P, n_cov):
    """P: per zone dict(mu, trig, Z (targets x n_cov), Zb (background draws x n_cov)). Maximize over theta;
    the compensator is unchanged (each zone keeps its background total)."""
    def nll(th):
        ll, gr = 0.0, np.zeros(n_cov)
        for p in P:
            eb = np.exp(p["Zb"] @ th)
            norm = eb.mean()
            et = np.exp(p["Z"] @ th)
            mu2 = p["mu"] * et / norm
            lam = mu2 + p["trig"]
            ll += np.sum(np.log(lam))
            dnorm = (p["Zb"] * eb[:, None]).mean(0) / norm
            gr += ((mu2 / lam)[:, None] * (p["Z"] - dnorm[None, :])).sum(0)
        return -ll, -gr
    base = nll(np.zeros(n_cov))[0]
    r = minimize(nll, np.zeros(n_cov), jac=True, method="L-BFGS-B")
    return dict(theta=r.x, dll=float(base - r.fun))


def bg_draws(zm, rng, n=3000):
    """Points from the zone's background density (inside the zone)."""
    import shapely
    bm = zm.bm
    p = bm["w"] / bm["w"].sum()
    sd = np.sqrt(bm["bw_sq"])
    la_o, lo_o = [], []
    need = n
    while need > 0:
        j = rng.choice(p.size, size=2 * need, p=p)
        la = bm["la"][j] + rng.normal(0, sd, j.size) / 111.195
        lo = bm["lo"][j] + rng.normal(0, sd, j.size) / (111.195 * np.cos(np.radians(bm["la"][j])))
        k = shapely.contains_xy(zm.poly, la, lo)
        la_o.append(la[k][:need]); lo_o.append(lo[k][:need]); need -= int(min(k.sum(), need))
    return np.concatenate(la_o), np.concatenate(lo_o)
