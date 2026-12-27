"""Synthetic checks for strictly earlier adaptation, scale and shrinkage."""
import numpy as np
import pandas as pd
import pytest

from forecast_v55.ensemble import ARMS, pool


def toy(times, target, first):
    frame = pd.DataFrame({"t": times, "is_target": np.array(target, dtype=bool)})
    mult = {k: np.ones(len(times)) for k in ARMS}
    mult[ARMS[0]] = np.asarray(first, dtype=float)
    return frame, mult


def test_update_math_and_decay():
    f, m = toy([0, 1, 1.5, 2, 3], [1, 1, 0, 1, 0], [1, 2, 99, 2, 99])
    result, w = pool(f, m, return_weights=True)
    np.testing.assert_allclose(w[:2], 1/6)
    # The first timestamp initializes the reference. The second adds ln(2)
    # in relative evidence between the first arm and each other arm.
    d = np.log(2.)
    later = d * (2.**(-1 - 1/16) + 2.**(-1/128))
    for row, evidence in ((2, d/np.sqrt(2)), (3, d/2), (4, later/2)):
        odds = np.exp(.25 * evidence)
        first = .5 / 6 + .5 * odds / (odds + 5)
        assert w[row, 0] == pytest.approx(first)
        np.testing.assert_allclose(w[row, 1:], (1 - first)/5)
        assert result[row] == pytest.approx(1 + first * (m[ARMS[0]][row] - 1))
    np.testing.assert_array_equal(result, pool(f, m))


def test_ties_use_one_vote_and_exclude_all_contemporaries():
    # A 4 and a 1 at the same time produce the same update as a single 2.
    f, m = toy([3, 1, 2, 2, 2, 1], [1, 1, 1, 1, 0, 0], [99, 1, 4, 1, 7, 1])
    _, w = pool(f, m, True)
    np.testing.assert_allclose(w[1:], 1/6)
    single, mm = toy([1, 2, 3], [1, 1, 1], [1, 2, 99])
    np.testing.assert_allclose(w[0], pool(single, mm, True)[1][-1])


def test_prefix_invariance_and_control_immunity():
    rng = np.random.default_rng(107)
    f, m = toy(rng.integers(0, 16, 53), rng.random(53) < .5, np.exp(rng.normal(size=53)))
    f.index += 19
    full, w = pool(f, m, True)
    for i, t in enumerate(f.t):
        # Keep only strictly earlier earthquakes and current query.
        keep = ((f.t < t) & f.is_target).to_numpy(copy=True)
        keep[i] = True
        result, weights = pool(f[keep], {k: a[keep] for k, a in m.items()}, True)
        j = keep[:i].sum()
        np.testing.assert_allclose(w[i], weights[j])
        assert full[i] == pytest.approx(result[j])
    altered = {k: np.where(f.is_target, a, 1e9) for k, a in m.items()}
    np.testing.assert_array_equal(w, pool(f, altered, True)[1])


def test_constant_bias_and_common_time_varying_scales_cancel_in_weights():
    f, m = toy([0, .1, .2, .5, .7], [1, 1, 1, 1, 0], [2, 5, 1, 7, 8])
    scales = np.array([1., 6., .1, 3., 50.])
    changed = {k: a * scales * (i + 1)**2 for i, (k, a) in enumerate(m.items())}
    np.testing.assert_allclose(pool(f, m, True)[1], pool(f, changed, True)[1], atol=1e-14)


def test_shrinkage_in_an_extreme_burst_and_return_to_uniform():
    times = list(np.arange(80) / 86400.) + [200.]
    f, m = toy(times, [1] * 80 + [0], [1] + [1e50] * 80)
    _, w = pool(f, m, True)
    assert w.min() >= .5 / 6
    np.testing.assert_allclose(w.sum(1), 1.)
    high, low = np.exp(2.), np.exp(-2.)
    assert w[-2, 0] == pytest.approx(.5/6 + .5 * high / (high + 5 * low))
    np.testing.assert_allclose(w[-1], 1/6)


def test_empty_history_and_validation():
    f, m = toy([1, 2], [0, 0], [10, 7])
    np.testing.assert_allclose(pool(f, m), [2.5, 2.])
    assert pool(f.iloc[:0], {k: a[:0] for k, a in m.items()}).shape == (0,)
    with pytest.raises(ValueError):
        pool(f, {})
    with pytest.raises(ValueError):
        pool(f.assign(is_target=1), m)
    with pytest.raises(ValueError):
        pool(f.assign(t=np.nan), m)
    with pytest.raises(ValueError):
        pool(f, dict(m, geometry=np.array([1, 0])))
