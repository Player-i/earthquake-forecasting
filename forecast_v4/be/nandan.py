"""Nandan-style global ETAS (after Nandan et al. 2021, EPJ ST, the RichterX model) on the 57 zones, and the
shared input builders for the flexible-ETAS (fetas) fits.

  - one kernel parameter set for all zones (global), fitted jointly by EM;
  - magnitude-dependent Omori kernel: c(m) = 10^(c0 + c1 m'), omega(m) = omega0 + omega1 m', m' = m - M0;
  - M4 auxiliary sources: ComCat quakes from M4.0 to below the zone's completeness trigger but are never targets;
  - each zone's own spatially varying (free) background;
  - short-term aftershock incompleteness as the ETH etas package's mc = "var" (mc_current per quake, zeta, xi),
    with the USGS WORLD form of Page et al. (2016): mc(t) = max(mc_z, 0.5 M - 0.25 - log10 t), t in days;
  - productivity counted above a common M0 + 0.05 = 4.7, each zone's share above its own completeness from
    its Gutenberg-Richter beta (offset -beta_z (mc_z - 0.05 - M0)).
"""
import numpy as np

import belib as bl
import betvc as tv
import fetas as fe
import final as fn
from etas.mc_b_est import estimate_beta_tinti

WORLD = (0.5, 0.25, 1.0)          # F, G, H
M0_GLOBAL = 4.65


def zone_inputs(g, A, z, mode, stai=WORLD):
    """main (with mc_current) and auxiliary quakes of a zone. mode 'dev': the study's zone catalogue from 1990
    plus ComCat M4.0 to mc not in it (as forecast_v3 development); 'final': ComCat from 1973 for both."""
    mc = float(g["ZMC"][z])
    if mode == "dev":
        main, sub = bl.dev_parents(g, A, z, mc)
    else:
        main = fn.parents_from(A, z, mc)
        sub = fn.parents_from(A, z, mc, lo_mag=4.0)
    m = np.round(np.asarray(main["m"], float), 1)
    o = np.argsort(main["t"], kind="stable")
    M = dict(t=np.asarray(main["t"], float)[o], la=np.asarray(main["la"], float)[o], lo=np.asarray(main["lo"], float)[o], m=m[o])
    F, G, H = stai if stai is not None else (1.0, None, None)
    M["mcc"] = tv.mc_current(M["t"], M["m"], mc, G, H, F=F)
    X = dict(t=np.asarray(sub["t"], float), la=np.asarray(sub["la"], float), lo=np.asarray(sub["lo"], float),
             m=np.round(np.asarray(sub["m"], float), 1))
    return M, X, mc


def var_beta(M, tw0, tw1):
    """Tinti's beta of the window's targets above their mc_current (the package's var mode)."""
    k = (M["t"] > tw0) & (M["t"] < tw1) & (M["m"] >= M["mcc"] - 1e-9)
    return float(estimate_beta_tinti(M["m"][k] - M["mcc"][k], mc=0, delta_m=0.1))


def build_zones(g, A, ZN, mode, tw0, tw1, aux0=0.0, stai=WORLD, with_aux=True, M0=M0_GLOBAL):
    zones, inputs = [], {}
    for z in ZN:
        M, X, mc = zone_inputs(g, A, z, mode, stai)
        beta = var_beta(M, tw0, tw1)
        m0 = mc - 0.05 if M0 is None else M0
        lw = -beta * (mc - 0.05 - m0)
        fz = fe.FZone(z, M, X if with_aux else None, mc, beta, tw0, tw1, aux0=aux0, M0=m0, lw_zone=lw)
        zones.append(fz)
        inputs[z] = (M, X)
    return zones, inputs


def start_theta(g, ZN):
    """Medians of the study's per-zone strong-ETAS fits, standard Omori kernel."""
    import json
    P = [json.load(open(f"{g['FITS']}/parameters_{g['safe'](z)}_freebg_full.json"))["final_parameters"] for z in ZN]
    med = lambda k: float(np.median([p[k] for p in P]))
    return dict(log10_k0=med("log10_k0"), a=med("a"), c0=med("log10_c"), c1=0.0, om0=med("omega"), om1=0.0,
                log10_tau=med("log10_tau"), log10_d=med("log10_d"), gamma=med("gamma"), rho=med("rho"))


def models(g, zones, inputs, thetas, with_aux=True, name="", mult_main=1.0, mult_aux=1.0):
    """Forecast models per zone from fitted parameters (one dict for all zones, or a list per zone)."""
    out = {}
    for i, fz in enumerate(zones):
        th = thetas if isinstance(thetas, dict) else thetas[i]
        M, X = inputs[fz.z]
        out[fz.z] = fe.model_from_fit(g, fz, th, M, X if with_aux else None, lw_zone=float(fz.lw0[0]) if fz.ns else 0.0,
                                      name=name, mult_main=mult_main, mult_aux=mult_aux)
    return out
