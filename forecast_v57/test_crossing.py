"""Synthetic checks of source axes, angular controls and both history cutoffs."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from forecast_v54 import features
from forecast_v57 import crossing


def catalog(offsets, times=None, latitude=34.):
    x, y = np.asarray(offsets, dtype=float).reshape(-1, 2).T
    t = np.asarray(times if times is not None else [0.]*(len(x)-1) + [1.])
    return SimpleNamespace(t=t, la=latitude + y / crossing._KM,
                           lo=-117. + x / (crossing._KM * np.cos(np.radians(latitude))),
                           m=np.full(len(t), 2.), mc=2.)


def queries(offsets, t=1.001):
    base = catalog(offsets, np.broadcast_to(t, len(offsets)))
    return pd.DataFrame(dict(t=base.t, la=base.la, lo=base.lo))


def axes(base, minimum=.2):
    return crossing._axes(base.t, base.la, base.lo, 0, minimum)


LINE = [(-1., 0.), (1., 0.)]
CROSS = LINE + [(0., -1.), (0., 1.)]
ORIGIN = [(0., 0.)]


def test_line_cross_and_rotated_cross():
    line = catalog(LINE + ORIGIN)
    cross = catalog(CROSS + ORIGIN)
    np.testing.assert_allclose(axes(line)[-1], [2/10, 2/10], atol=1e-12)
    np.testing.assert_allclose(axes(cross)[-1], [0., 4/12], atol=1e-12)
    diagonal = catalog([(1., 1.), (-1., 1.), (-1., -1.), (1., -1.)] + ORIGIN)
    np.testing.assert_allclose(axes(diagonal)[-1], [0., -4/12], atol=1e-12)
    q = queries([(1., 0.), (0., 1.), (-1., 0.), (1., 1.)])
    a2, a4 = crossing.tilt(line, q)
    assert a2[0] > 0 > a2[1] and abs(a2[3]) < 1e-12
    assert a2[0] == pytest.approx(a2[2])
    assert (a4[:3] > 0).all() and a4[3] < 0
    b2, b4 = crossing.tilt(cross, q)
    np.testing.assert_allclose(b2, 0., atol=1e-12)
    assert (b4[:3] > 0).all() and b4[3] < 0
    # A diagonal line has a nonzero imaginary second harmonic. Its own
    # diagonal is preferred to the perpendicular one, including after rotation.
    tilted = catalog([(-1., -1.), (1., 1.)] + ORIGIN)
    u, v = crossing.tilt(tilted, queries([(1., 1.), (-1., 1.)]))
    assert u[0] > 0 > u[1] and (v > 0).all()


def test_isotropic_weight_and_dilution():
    base = catalog(LINE + ORIGIN)
    q = queries([(1., 0.)])
    # The query coincides with an older report. It has zero direction but
    # that report still dilutes the share carried by the source at x=0.
    age = np.array([[1.001, 1.001, .001]])
    r2 = np.array([[4., 0., 1.]])
    total = np.expm1(features._spatial(base.m[None], np.ones_like(r2), age,
                                       np.sqrt(r2), np.zeros_like(r2), r2)[0])
    own = np.expm1(features._spatial(np.array([[2.]]), np.ones((1, 1)), age[:, 2:],
                                     r2[:, 2:], np.zeros((1, 1)), r2[:, 2:])[0])
    expected = (own / total) * .2 / 1.04
    for a in crossing.tilt(base, q):
        np.testing.assert_allclose(a, expected, rtol=1e-11)


def test_short_distance_exclusion_on_both_legs_and_no_backfill():
    near_history = catalog([(.3, 0.)] + ORIGIN)
    near_query = queries([(.3, 0.)])
    for base, q in [(near_history, queries([(1., 0.)])), (catalog(LINE + ORIGIN), near_query)]:
        assert all(z[0] > 0 for z in crossing.tilt(base, q))
        assert all(z[0] == 0 for z in crossing.tilt(base, q, min_km=.5))
    assert not axes(catalog([(11., 0.)] + ORIGIN)).any()
    # The 33rd nearest is eligible but the first 32 are duplicates.
    assert not axes(catalog([(1., 0.)] + ORIGIN * 33)).any()


def test_ties_and_truncation_at_source_and_query():
    offsets = LINE + ORIGIN + [(0., .3)] * 5 + [(0., 1.)] * 3
    times = [0., 0., 1.] + [1.] * 5 + [2.] * 3
    base = catalog(offsets, times)
    np.testing.assert_allclose(axes(base)[2], axes(catalog(LINE + ORIGIN))[-1])
    q = queries([(1., 0.)] * 5, [2., 0., 1., 3., 2.])
    q.index = [3, 3, 42, 2, 7]
    q["is_target"] = [False, True, True, True, True]
    got = np.array(crossing.tilt(base, q))
    assert not got[:, 1:3].any()
    assert got[:, 0] == pytest.approx(got[:, -1])
    for i in range(len(q)):
        n = np.count_nonzero(base.t < q.t.iloc[i])
        prior = catalog(offsets[:n], times[:n])
        actual = crossing.tilt(prior, q.iloc[[i]][["t", "la", "lo"]])
        np.testing.assert_allclose(np.ravel(actual), got[:, i], atol=1e-13)


def test_batches_bounds_and_96_source_cap(monkeypatch):
    rng = np.random.default_rng(57)
    base = catalog(rng.normal(size=(310, 2)), np.arange(310.))
    q = queries(rng.normal(size=(8, 2)), np.arange(305., 313.))
    a2, a4 = crossing.tilt(base, q)
    assert (np.abs(a2) <= .8 + 1e-12).all() and (np.abs(a4) <= .8 + 1e-12).all()
    assert (1 + .25*a2 - .15*np.abs(a4) >= .68 - 1e-12).all()
    monkeypatch.setattr(crossing, "_BATCH", 3)
    np.testing.assert_allclose(crossing.tilt(base, q), [a2, a4], atol=1e-13)
    # 96 simultaneous, far-away sources erase the last local source.
    gap = catalog(LINE + ORIGIN + [(100., 0.)]*96, [0., 0., 1.] + [2.] * 96)
    assert not np.array(crossing.tilt(gap, queries([(1., 0.)], 3.))).any()


def test_empty_and_invalid():
    q = queries([(1., 0.)])
    assert not np.array(crossing.tilt(catalog([], []), q)).any()
    assert crossing.tilt(catalog(LINE), q.iloc[:0])[0].shape == (0,)
    with pytest.raises(ValueError, match="minimum"):
        crossing.tilt(catalog(LINE), q, 0.)
    with pytest.raises(ValueError, match="finite"):
        crossing.tilt(catalog(LINE), queries([(np.nan, 0.)]))
    with pytest.raises(ValueError, match="sorted"):
        crossing.tilt(catalog(LINE, [1., 0.]), q)
