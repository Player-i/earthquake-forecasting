"""Synthetic direction, null and history tests with no benchmark inputs."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from forecast_v55 import motion


def catalog(minutes, north):
    t = np.asarray(minutes, dtype=float) / 1440
    return SimpleNamespace(t=t, la=34. + np.asarray(north) / motion._KM,
                           lo=np.full_like(t, -117.))


def queries(north, minutes=0.):
    return pd.DataFrame(dict(t=np.asarray(minutes) / 1440, lo=-117.,
                             la=34. + np.asarray(north) / motion._KM))


TIMES = [-50, -49, -48, -20, -19, -18]
PATH = [-1., -1., -1., 1., 1., 1.]


def test_forward_behind_and_between_are_calibrated():
    q = queries([2., -2., 0., .7, -.7, 15.])
    got = motion.log_tilt(catalog(TIMES, PATH), q)
    # A 2 km displacement with the query 1 km beyond the newer centroid.
    w = 3 * np.exp(-9 / 50)
    one = .15 * w / (w + 4) * np.tanh(2 / np.sqrt(.25 * (4 + .5/3)))
    np.testing.assert_allclose(got, [one, -one, 0., 0., 0., 0.], atol=1e-12)
    slower = catalog(np.multiply(TIMES, 12), PATH)
    np.testing.assert_allclose(motion.log_tilt(slower, q), got)
    both = catalog([-500, -499, -498] + TIMES, [-1.] * 3 + PATH)
    np.testing.assert_allclose(motion.log_tilt(both, q), 2 * got)


def test_stationary_exchangeable_cloud_and_reversal():
    rng = np.random.default_rng(55)
    q = queries(np.linspace(-3, 3, 17))
    times = np.r_[np.arange(-59, -39), np.arange(-29, -9)]
    a, b = rng.normal(size=(2, 20))
    first = motion.log_tilt(catalog(times, np.r_[a, b]), q)
    swapped = motion.log_tilt(catalog(times, np.r_[b, a]), q)
    assert np.any(first != 0.) and np.max(abs(first)) <= .30
    np.testing.assert_allclose(swapped, -first, atol=1e-14)
    np.testing.assert_allclose(np.exp(first) * np.exp(swapped), 1.)
    stationary = motion.log_tilt(catalog(times, np.r_[a, a]), q)
    np.testing.assert_allclose(stationary, 0., atol=1e-13)


def test_support_balancing_and_regional_cap():
    q = queries([2.])
    old = catalog([-59] + TIMES, [5.] + PATH)
    recent = catalog(TIMES[:3] + [-25] + TIMES[3:], PATH[:3] + [5.] + PATH[3:])
    for extra in (old, recent):
        np.testing.assert_allclose(motion.log_tilt(extra, q),
                                   motion.log_tilt(catalog(TIMES, PATH), q))
    # Cut to the most recent 192 regionally before the 10 km filter.
    truncated = catalog(TIMES + [-1]*187, PATH + [30.]*187)
    for insufficient in (truncated, catalog(TIMES[1:], PATH[1:]), catalog([], [])):
        assert motion.log_tilt(insufficient, q)[0] == 0.
    assert motion.log_tilt(old, q.iloc[:0]).shape == (0,)


def test_strict_history_ignores_labels_and_batches(monkeypatch):
    times = TIMES + [0, 0, 1, 2, 3]
    path = PATH + [-5., -5., -4., -4., -4.]
    q = queries([2., 2., -2., 2., 2.], [3, -99, 1, 0, 0])
    q.index = [51, 10, 7, 5, 5]
    q["is_target"] = [True, False, False, True, False]
    q["m"] = [8, 1, 8, 1, 8]
    history = catalog(times, path)
    got = motion.log_tilt(history, q)
    assert got[3] == got[4] > 0.
    for i in range(len(q)):
        cut = int((history.t < q.t.iloc[i]).sum())
        result = motion.log_tilt(catalog(times[:cut], path[:cut]),
                                 q.iloc[[i]][["t", "la", "lo"]])
        assert got[i] == pytest.approx(result[0], abs=1e-14)
    monkeypatch.setattr(motion, "_BATCH", 2)
    np.testing.assert_array_equal(got, motion.log_tilt(history, q))


def test_invalid_inputs():
    with pytest.raises(ValueError, match="sorted"):
        motion.log_tilt(catalog([0, -1], [2., 1.]), queries([2.]))
    with pytest.raises(ValueError, match="finite"):
        motion.log_tilt(catalog(TIMES, PATH), queries([np.nan]))
