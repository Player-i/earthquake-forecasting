import itertools
import numpy as np
import pytest

from forecast_v569.stress import curve, first_at_most, logs, paired, reductions


@pytest.mark.parametrize("restricted", [True, False])
def test_matches_exhaustive(restricted):
    delta = np.array([[1, -.2, -.6], [1, .5, -2], [1, .9, -2], [2, 3, 4]])
    y = np.array([0, 1, 0, 2])
    mc = np.array([3.5, 4.6, 2.5, 5])
    x, d = reductions(delta, y, mc, restricted)
    allowed = [[0, 1], [1, 2], [0], [2]] if restricted else [
        [0, 1, 2], [1, 2], [0, 1, 2], [2]]
    expected = [min(np.exp(delta[np.arange(4), list(c)].mean())
                    for c in itertools.product(*allowed) if (y != c).sum() <= k)
                for k in range(5)]
    np.testing.assert_allclose(curve(x, d), expected)


def test_reporting_boundary_and_direction():
    delta = np.array([[0., -1., -3.], [-3., 1., -2.]])
    _, d = reductions(delta, [0, 1], [2.95, 3.95])
    np.testing.assert_array_equal(d, [0., 0.])
    _, d = reductions(delta, [0, 1], [2.951, 3.951])
    np.testing.assert_array_equal(d, [1., 3.])


def test_ordered_bootstrap():
    x, d = np.array([.5, .7, -.3, .2]), np.array([1., 2., 3., .25])
    draws = np.array([curve(x[list(i)], d[list(i)])
                      for i in itertools.product(range(4), repeat=4)])
    np.testing.assert_allclose(paired(x, d),
                               np.quantile(draws, [.025, .975], axis=0, method="inverted_cdf").T)


def test_limits_and_floor():
    assert first_at_most([1.2, 1.0], 1.) == 1
    assert first_at_most([1.2, 1.0], 1.3) == 0
    assert first_at_most([1.2, 1.1], 1.) == -1
    assert np.exp(logs([1., 0.])).sum() == pytest.approx(1)
    with pytest.raises(ValueError):
        logs([.3, .5])
    with pytest.raises(ValueError):
        reductions(np.zeros((1, 3)), [3], [3.5])
