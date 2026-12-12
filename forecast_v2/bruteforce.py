"""Brute-force check of the forecast-v2 engine: scalar Python loops for every rate and adaptive quadrature
(scipy.integrate.quad) for every time integral, with nothing shared with engine.py except the zone data and
the rupture-line formula written out again here."""
import math

import numpy as np
from scipy.integrate import quad

R = 6378.1


def hav(la1, lo1, la2, lo2):
    p1, p2, l1, l2 = map(math.radians, (la1, la2, lo1, lo2))
    s1, s2 = math.sin(0.5 * (p2 - p1)), math.sin(0.5 * (l2 - l1))
    return 2 * R * math.asin(math.sqrt(min(s1 * s1 + math.cos(p1) * math.cos(p2) * s2 * s2, 1.0)))


def lines_for(zd, stretch, nline=11, a=-2.44, b=0.59):
    out = {}
    for k, i in enumerate(zd["big"]):
        phi = zd["strike"][k]
        if not np.isfinite(phi) or stretch <= 0:
            continue
        L = stretch * 10 ** (a + b * zd["m"][i])
        pts = []
        for q in range(nline):
            s = ((q + 0.5) / nline - 0.5) * L
            pts.append((zd["la"][i] + s * math.cos(math.radians(phi)) / 111.195,
                        zd["lo"][i] + s * math.sin(math.radians(phi)) / (111.195 * math.cos(math.radians(zd["la"][i])))))
        out[int(i)] = pts
    return out


def rate_at(zd, j, lines, delay=0.0):
    k0, a, c, om, tau, d, gm, rh = zd["par"]
    s = 0.0
    for i in range(len(zd["t"])):
        dt = zd["t"][j] - zd["t"][i]
        if dt <= delay:
            continue
        D = d * math.exp(gm * zd["mp"][i])
        if i in lines:
            sp = sum((hav(zd["la"][j], zd["lo"][j], p[0], p[1]) ** 2 + D) ** (-(1 + rh)) for p in lines[i]) / len(lines[i])
        else:
            sp = (hav(zd["la"][j], zd["lo"][j], zd["la"][i], zd["lo"][i]) ** 2 + D) ** (-(1 + rh))
        s += k0 * math.exp(a * zd["mp"][i]) * math.exp(-dt / tau) * (dt + c) ** (-(1 + om)) * sp
    return zd["mu_ev"][j] + s


def expected(zd, prod, T1, T2, delay=0.0):
    k0, a, c, om, tau, d, gm, rh = zd["par"]
    f = lambda x: math.exp(-x / tau) * (x + c) ** (-(1 + om))
    tot = zd["bg_day"] * (T2 - T1)
    for i in range(len(zd["t"])):
        lo, hi = max(T1 - zd["t"][i], delay), T2 - zd["t"][i]
        if hi > lo:
            pts = [p for p in (1e-3, 1e-1, 1.0, 10.0, 100.0, 1000.0) if lo < p < hi]
            tot += prod[i] * quad(f, lo, hi, points=pts or None, limit=500, epsabs=0, epsrel=1e-12)[0]
    return tot


def basic_at(zd, j, delay=0.0):
    b = zd["basic"]
    s = 0.0
    for i in range(len(zd["t"])):
        dt = zd["t"][j] - zd["t"][i]
        if dt > delay:
            s += b["w"][i] * (dt + b["c"]) ** (-b["p"])
    return b["mu"] + b["K"] * s


def basic_expected(zd, T1, T2, delay=0.0):
    b = zd["basic"]
    f = lambda x: (x + b["c"]) ** (-b["p"])
    tot = b["mu"] * (T2 - T1)
    for i in range(len(zd["t"])):
        lo, hi = max(T1 - zd["t"][i], delay), T2 - zd["t"][i]
        if hi > lo:
            pts = [p for p in (1e-3, 1e-1, 1.0, 10.0, 100.0, 1000.0) if lo < p < hi]
            tot += b["K"] * b["w"][i] * quad(f, lo, hi, points=pts or None, limit=500, epsabs=0, epsrel=1e-12)[0]
    return tot
