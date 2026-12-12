"""Checks of etasfast against the ETH etas package (4.1.0) on one small zone of the project catalogue.

Run with pytest from a kernel that has the project's data (QUAKE_WORKDIR set) and the `etas` package:
    python -m pytest -q etasfast/tests
Each test compares with the package's own code, not with stored numbers.
"""
import json
import logging
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import etasfast as ef  # noqa: E402
from etasfast import core  # noqa: E402

etas_inv = pytest.importorskip("etas.inversion")
for _nm in list(logging.root.manager.loggerDict):
    if _nm.startswith("etas"):
        logging.getLogger(_nm).setLevel(logging.WARNING)

WORK = os.environ.get("QUAKE_WORKDIR")
ZDIR = os.path.join(WORK, ".cache", "global", "zones") if WORK else None
ZONE = "NA/RI#0"
THETA0 = {"log10_mu": -6.5, "log10_k0": -0.7, "a": 1.8, "log10_c": -2.0, "omega": 0.0, "log10_tau": 3.5,
          "log10_d": 2.0, "gamma": 1.0, "rho": 0.6}
K8 = ef.PARAMS[2:]
efit = sys.modules["etasfast.fit"]


def safe(z):
    return z.replace("/", "-").replace("\\", "_").replace("#", "_")


@pytest.fixture(scope="module")
def setup():
    if not ZDIR or not os.path.exists(ZDIR):
        pytest.skip("project data not found (QUAKE_WORKDIR)")
    zones = json.load(open(os.path.join(ZDIR, "zones.json")))
    mc = pd.read_csv(os.path.join(ZDIR, "zone_table.csv")).set_index("zone").mc.to_dict()[ZONE]
    cz = pd.read_csv(os.path.join(ZDIR, f"cat_{safe(ZONE)}.csv"))
    cz["time"] = pd.to_datetime(cz.time)
    cat = cz[["id", "latitude", "longitude", "time", "magnitude"]]
    coords = zones[ZONE]["coords"]
    zn = ef.Zone(cat, coords, mc=mc)
    md = dict(catalog=cat, shape_coords=coords, auxiliary_start="1990-01-01 00:00:00", timewindow_start="2000-01-01 00:00:00",
              timewindow_end="2020-01-01 00:00:00", delta_m=0.1, coppersmith_multiplier=100, theta_0=THETA0,
              max_iterations=500, mc=mc, free_background=True, bw_sq=900.0)
    calc = etas_inv.ETASParameterCalculation(md)
    calc.prepare()
    return zn, calc


def package_step(calc, theta, pbg):
    """One EM step of the package from (theta, previous background probabilities by catalogue row)."""
    calc.target_events["P_background"] = pbg.reindex(calc.target_events.index).to_numpy()
    th = etas_inv.parameter_dict2array(theta)
    pij, te, se, n_hat, i_hat = calc.expectation_step(th, calc.m_ref - calc.delta_m / 2)
    calc.pij, calc.target_events, calc.source_events, calc.n_hat, calc.i_hat = pij, te, se, n_hat, i_hat
    return etas_inv.parameter_array2dict(calc.optimize_parameters(th)), te, se, n_hat


def test_incomplete_gamma_matches_package():
    for a in (-0.9, -0.3, -1e-6, 0.0, 1e-6, 0.4):
        for x in (1e-6, 0.01, 0.5, 2.0, 30.0):
            ref = etas_inv.upper_gamma_ext(a, x)
            assert abs(core.lib.upper_gamma_ext(a, x) - ref) <= 1e-7 * abs(ref) + 1e-300


def test_pairs_and_areas(setup):
    zn, calc = setup
    assert zn.n_pairs == len(calc.distances)
    assert zn.n_t == len(calc.target_events)
    assert abs(zn.area - calc.area) <= 1e-9 * calc.area


def test_expectation_step_quake_by_quake(setup):
    zn, calc = setup
    rng = np.random.default_rng(0)
    theta = dict(THETA0, log10_iota=None)
    theta.update({k: theta[k] + rng.uniform(-0.05, 0.05) for k in K8})
    pbg = rng.uniform(0.05, 0.9, zn.n_t)
    _, te, se, n_hat = package_step(calc, theta, pd.Series(pbg, index=zn.t_ids))
    e = ef.estep(zn, [theta.get(k) for k in ef.PARAMS], pbg)
    pk = te["P_background"].reindex(zn.t_ids).to_numpy()
    assert np.array_equal(np.isnan(pk), np.isnan(e["P_background"]))
    assert np.nanmax(np.abs(pk - e["P_background"])) < 1e-13
    lh = se["l_hat"].reindex(zn.catalog.index).to_numpy()
    ok = np.isfinite(lh)
    assert np.max(np.abs(lh[ok] - e["lhat"][ok])) < 1e-11
    assert abs(n_hat - e["n_hat"]) <= 1e-12 * n_hat


def test_fit_is_a_fixed_point_of_the_package_step(setup):
    zn, calc = setup
    res = ef.fit(zn, THETA0, mode="fast", tol=1e-10)
    new, _, _, _ = package_step(calc, res["theta"], pd.Series(res["P_background"], index=zn.t_ids))
    moved = sum(abs(new[k] - res["theta"][k]) for k in K8)
    assert moved < 1e-5, moved


def test_package_rule_mode_stops_like_the_package(setup):
    zn, _ = setup
    res = ef.fit(zn, THETA0, mode="fast")          # tol 0.001, the package's rule
    assert res["history"][-1] < 1e-3 <= res["history"][-2]


def test_c_maximization_step_matches_python_newton(setup):
    zn, _ = setup
    rng = np.random.default_rng(1)
    res = ef.fit(zn, THETA0, mode="fast", tol=1e-6)
    th = [res["theta"][k] for k in ef.PARAMS]
    th_start = th[:2] + list(np.asarray(th[2:]) + rng.uniform(-0.01, 0.01, 8))
    e = ef.estep(zn, th_start, res["P_background"])
    new_c, _ = efit._mstep(zn, th_start, e, "newton")
    new_p, _ = efit._mstep(zn, th_start, e, "newton_py")
    assert np.max(np.abs(np.asarray(new_c[2:]) - np.asarray(new_p[2:]))) < 1e-8
