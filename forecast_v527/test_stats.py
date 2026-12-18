import numpy as np
import pytest

from forecast_v527.stats import paired


def test_aligned_totals_and_quiet_blocks():
    # Only the target-positive draws contribute. Every retained draw has
    # the same gain because scores and counts are resampled together.
    n = np.array([0] * 10 + [3, 0])
    assert paired(n * np.log(2), n) == pytest.approx(dict(
        nats=3 * np.log(2), gain=2, lo2=2, hi2=2, lo6=2, hi6=2))
    assert paired([2, -1], [1, 0])["gain"] == pytest.approx(np.e)


def test_circular_remainder_against_loop():
    d = np.array([0.8, -0.4, -1.1, 0.5, -1, 0.4, -0.2])
    n = np.array([1, 4, 1, 0, 2, 5, 1])
    result = paired(d, n)
    random = np.random.default_rng(527)
    for length in (2, 6):
        gains = []
        starts = random.integers(len(d), size=(10_000, len(range(0, len(d), length))))
        for row in starts:
            idx = [(s + j) % len(d) for s in row for j in range(length)][:len(d)]
            gains.append(np.exp(sum(d[idx]) / sum(n[idx])))
        assert [result[f"lo{length}"], result[f"hi{length}"]] == pytest.approx(
            np.percentile(gains, [2.5, 97.5]))


@pytest.mark.parametrize("d,n", [
    ([], []), ([1], [1, 1]), ([1], [0]), ([np.inf], [1]), ([1], [np.nan]),
    ([1], [-2]), ([1], [1.5]), ([[1]], [[1]]),
])
def test_reject_invalid_panel(d, n):
    with pytest.raises(ValueError):
        paired(d, n)
