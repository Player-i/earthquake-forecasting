"""Synthetic tests for the weekly transfer. No verification data or model caches."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.integrate import quad
from scipy.optimize import brentq

from oaf import transfer
from stockman import extra, panel
from stockman.catalog import day


def issue(**changes):
    fields = dict(id="synthetic", ms_time=1704067200000, age=2., start=2.25,
                  n3=0, n4=0, n5=0, n6=0, n7=0, mag=5.2, lat=34., lon=-117.,
                  reg_lat=34., reg_lon=-117., radius=20., min_depth=-5., max_depth=700.)
    return SimpleNamespace(**{**fields, **changes})


def test_imputed_history_obeys_clock_disk_and_nested_counts():
    r = issue(n3=30, n4=12, n5=5, n6=3, n7=1, lon=179.98, reg_lon=-179.97)
    t, x, y, m = transfer.history(r, np.random.default_rng(21))
    assert t[0] == day("2024-01-01") and m[0] == r.mag
    assert np.all(np.diff(t) > 0) and t[-1] < t[0] + r.age
    assert np.all(np.hypot(x, y) < r.radius)
    assert [(m[1:] >= k).sum() for k in range(3, 8)] == [30, 12, 5, 3, 1]
    with pytest.raises(ValueError, match="clock"):
        transfer.integrate(issue(start=1.99), seed=21, histories=2, bins=2, samples=2)


@pytest.mark.parametrize("rate", [0., .4])
def test_gap_and_same_bin_descendants(rate):
    # Constant rate inside a unit disk, independent of mark. One unit-long
    # gap and one unit-long target bin. From either midpoint, half a bin
    # remains for offspring that can themselves reproduce in that bin.
    b = SimpleNamespace(d=1., gamma=0., m_ref=3., rho=1., a=0.,
                        k0=2*rate/np.pi, I=lambda x: np.maximum(x, 0.))
    hit = transfer.branch(b, issue(radius=1.), np.arange(3.), ngap=1)
    q = transfer.Q
    low4 = brentq(lambda p: p - (1-np.exp(-rate/2*(q+(1-q)*p))), 0., 1.)
    np.testing.assert_allclose(hit[1], [[1., low4], [1., 1.]], atol=1e-11)
    # Gap roots can contribute through descendants but never directly.
    for k, later in enumerate((1., q+(1-q)*low4)):
        gap = brentq(lambda p: p - (1-np.exp(-rate*(later+p/2))), 0., 1.)
        np.testing.assert_allclose(hit[0, :, k], gap, atol=1e-11)


def test_fitted_mark_dependent_reproduction():
    # A small in-window root can reach M4 only through descendants. Use
    # actual per-mark source strengths from the SCEDC ETAS implementation.
    r = issue()
    marks = np.arange(30, 40)/10
    zeros = np.zeros_like(marks)
    b = transfer.base(r, zeros, zeros, zeros, marks)
    hit = transfer.branch(b, r, np.array([0., .25, 1.25]), ngap=1)
    offspring = b.ASR * quad(b.h, 0., .5)[0]
    weights = np.exp(-transfer.FIT["beta"] * marks)
    q = transfer.FIT["n_m4"] / transfer.FIT["n_m3"]

    def residual(p):
        child_hit = q + (1-q)*p
        return p - np.average(1-np.exp(-offspring * child_hit), weights=weights)

    np.testing.assert_allclose(hit[1, 0, 1], brentq(residual, 0., 1.), atol=1e-11)
    assert np.all(hit[0, 1] > hit[0, 0])  # larger gap roots trigger more


def test_fitted_weekly_exposure_and_scedc_features():
    r = issue()
    f, mass, hit = transfer.integrate(r, seed=12, histories=2, bins=4, samples=2)
    b = transfer.base(r, *transfer.history(r, np.random.default_rng(12)))
    assert transfer.FIT["end"] == "2014-01-01" and b.mc == 3.
    # With one centered source the radial integral and seven-day exposure
    # can be evaluated directly, independently of the disk and time tables.
    radial = quad(lambda x: 2*np.pi*x*b.A[0]/(b.D[0]+x*x)**(1+b.rho), 0., r.radius)[0]
    expected = radial * quad(b.h, r.start, r.start+7)[0] + 7*np.pi*r.radius**2*b.mu
    np.testing.assert_allclose(mass[0, -4:].sum(), expected, rtol=1e-9)
    assert np.all(hit[:, :, 0] >= hit[:, :, 1] - 1e-12)
    assert np.all(hit[-4:, 0, 1] > 0)  # smaller roots have M4+ descendants
    # Rebuild the exact training-time columns at the corresponding query
    # locations. Empty histories pool the spatial draws for each time bin.
    week = f.iloc[-16:].reset_index(drop=True)
    qt = b.t[0] + r.start + np.repeat(np.arange(4)+.5, 4)*7/4
    la, lo = panel.snap(week.lat.astype(float)), panel.snap(week.lon.astype(float))
    reference = pd.concat([panel.features(b, np.column_stack([qt, la, lo])),
                           extra.extra(b, qt, la, lo)], axis=1)
    pd.testing.assert_frame_equal(week, reference.astype(np.float32), check_exact=True)


def test_mark_thinning_and_marginalization_over_histories():
    # Two possible histories, one bin each, two spatial draws per bin.
    # The second M4 intensity exceeds M3 and must be capped before scoring.
    mass = np.array([[.1], [3.]])
    hit = np.array([[[1., .2], [1., 1.]]])
    g3 = np.array([1., 3., .4, .6])
    g4 = np.array([0., 2., 1., 3.])/transfer.Q
    p, clipped = transfer.forecast(mass, hit, g3, g4)
    assert clipped == 1
    expected = 1 - np.exp(-np.array([[.20, .12], [1.5, 1.5]])).mean(axis=0)
    np.testing.assert_allclose(p, expected)
