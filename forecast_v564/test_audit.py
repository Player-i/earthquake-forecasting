"""Exact-resampling and independent prediction checks on synthetic inputs."""
from itertools import product

import numpy as np
import pytest

from forecast_v545.horizon import controls
from forecast_v564.audit import bounds, predicted


def test_exact_bootstrap_and_sign_flip():
    d = np.array([0.1, 0.2, 0.3, 0.4])
    x = np.array(list(product(d, repeat=len(d)))).mean(axis=1)
    interval, probability = bounds(d)
    np.testing.assert_allclose(interval, np.exp(np.quantile(x, [.025, .975], method="inverted_cdf")))
    assert probability == 2 / 16


@pytest.mark.parametrize("times, n4", [([], 0), ([0.04, 0.5, 1, 8, 17], 2), ([17], 1)])
def test_independent_integral(times, n4):
    args = (times, n4, 17, 17.01, 3.35)
    actual = predicted(*args)
    expected = controls(*args, 30)
    expected["candidate"] = expected.pop("ungated")
    assert set(actual) == set(expected)
    for key in actual:
        np.testing.assert_allclose(actual[key], expected[key], rtol=0, atol=1e-12)
