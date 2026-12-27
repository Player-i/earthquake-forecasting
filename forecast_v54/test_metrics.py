"""Synthetic checks of scoring, pairing and whole-sequence resampling."""
import math

import numpy as np
import pandas as pd
import pytest

from .metrics import day, summary


def test_repeated_cells_and_rate_decomposition():
    # Two hits in cell 1, one hit in cell 2. The remainder of each forecast
    # belongs to unobserved cells and contributes to the integrated penalty.
    base = day("A", 1, "base", 2, [.1, .1, .8])
    model = day("A", 1, "test", 4, [.4, .4, .8])
    score = summary(pd.DataFrame([base, model])).iloc[0]
    assert score.n == 3
    assert score.full_delta == pytest.approx(math.log(16) - 2)
    assert score.count_delta == pytest.approx(3 * math.log(2) - 2)
    assert score.spatial_delta == pytest.approx(math.log(2))
    assert score.full_nats == pytest.approx(score.count_nats + score.spatial_nats)
    assert np.isnan(score.omit_gain)


def example():
    # Sequence A has two issues with opposing scores. B has one event and
    # C is entirely quiet, with the challenger predicting fewer events.
    rows = []
    for seq, date, n, expected, shift in [
        ("A", 1, 4, 2., .5), ("A", 2, 0, 3., 0.),
        ("B", 1, 1, 2., -2.), ("C", 1, 0, 1.5, 0.)
    ]:
        rows.extend([day(seq, date, "base", 2., [.1] * n),
                     day(seq, date, "test", expected, [.1 * math.exp(shift)] * n)])
    return pd.DataFrame(rows)


def test_sequence_resampling_quiet_days_and_omission():
    ledger = example()
    score = summary(ledger.sample(frac=1, random_state=9)).iloc[0]
    assert (score.days, score.quiet_days, score.sequences, score.wins) == (4, 2, 3, 2)
    assert (score.n, score.busiest, score.busiest_n, score.omit_n) == (5, "A", 4, 1)
    assert score.spatial_nats == pytest.approx(0.)
    assert score.full_nats == pytest.approx(-.5 / 5)
    assert score.gain == pytest.approx(math.exp(-.5 / 5))
    assert score.omit_gain == pytest.approx(math.exp(-1.5))

    # Recalculate each paired draw explicitly from hand-computed totals.
    rng = np.random.default_rng(54)
    draws = []
    for _ in range(2000):
        ids = rng.choice(3, size=3, replace=True)
        n = sum([4, 1, 0][i] for i in ids)
        if n:
            draws.append(sum([1., -2., .5][i] for i in ids) / n)
    assert score.bootstrap_valid == len(draws) < 2000
    assert (score.gain_lo, score.gain_hi) == pytest.approx(np.exp(np.percentile(draws, [2.5, 97.5])))
    reverse = summary(ledger, reference="test").iloc[0]
    assert reverse.wins == 1
    assert reverse.gain * score.gain == pytest.approx(1.)


def test_no_events_still_scores_expected_counts():
    quiet = day("A", 1, "base", 1., [])
    assert quiet["count"] == quiet["full"] == -1.
    assert quiet["spatial"] == 0.
    score = summary(pd.DataFrame([quiet, day("A", 1, "test", 0., [])])).iloc[0]
    assert score.wins == 1 and score.full_delta == 1.
    assert score.bootstrap_valid == 0
    assert np.isnan(score.gain) and np.isnan(score.gain_lo)


def test_pairing_is_required():
    data = example()
    mismatch = data.copy()
    mismatch.loc[0, "n"] += 1
    for bad in [data.iloc[1:], mismatch, pd.concat([data, data.iloc[:1]])]:
        with pytest.raises(ValueError):
            summary(bad)


@pytest.mark.parametrize("expected,cells", [
    (-1, []), (np.inf, []), (0, [.1]), (1, [2]), (1, [0]), (1, [np.nan]), (1, [[.1]])
])
def test_invalid_intensities(expected, cells):
    with pytest.raises(ValueError):
        day("A", 1, "test", expected, cells)
