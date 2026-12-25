"""Independent checks of the printed paired statistics and block mathematics."""
import math

import numpy as np
import pandas as pd
import pytest

from . import report


def test_past_only_clip_and_previous_indexing():
    previous = np.array([0., 50., 300., 1.])
    counts = np.array([10, 0, 2000, 0])
    s = report.scales(counts, previous)
    np.testing.assert_allclose(s, [1., 210./250., .6, 1.5])
    counts[-1] = 500
    np.testing.assert_array_equal(s, report.scales(counts, previous))
    with pytest.raises(ValueError):
        report.scales(counts, np.array([3., 50., 300., 1.]))


def test_integrate_correction_only_even_in_quiet_block():
    # First period has no observed reports. The base exposure is 8 vs 6 sampled.
    b = pd.DataFrame(dict(events=[0, 1], baseline=[-8., math.log(.5)-2.],
                          boost_log=[0., math.log(3.)]))
    sample = np.array([6., 2.5])
    weighted = np.array([4., 2.])
    scores = report.score(b, sample, weighted, np.array([.75, 1.25]))
    np.testing.assert_allclose(scores, [-5., math.log(.5*3.*1.25)-2.])


def test_paired_interval_and_partial_group():
    events = np.arange(1, 75)
    lo, hi = report.interval(np.log(1.4)*events, events)
    np.testing.assert_allclose([lo, hi], [1.4, 1.4])
    delta = np.zeros(74)
    delta[-1] = 100.
    assert report.interval(delta, events)[1] > 1.


def test_replay_all():
    folder = report.ROOT / "challenge_ml"
    report.write(folder, check=True)
    blocks = report.read(folder / "blocks.csv")
    assert len(blocks) == 86 and (blocks.events == 0).any()
    for row in report.read(folder / "summary.csv").itertuples():
        b = blocks.iloc[report.ERAS[row.window]]
        prefix = "dense_" if row.integration == "dense" else ""
        g = math.exp(math.fsum(x-y for x, y in zip(b[prefix+row.model], b[prefix+row.rival]))
                     / int(b.events.sum()))
        assert math.isclose(g, row.gain, rel_tol=1.e-12)


def test_missing_draws_are_detected(tmp_path):
    folder = report.ROOT / "challenge_ml"
    for path in ("adaptive", "adaptive_draws"):
        table = report.read(folder / f"{path}.csv")
        if path.endswith("_draws"):
            table.loc[0, "draws"] += 1
        table.to_csv(tmp_path / f"{path}.csv", index=False)
    with pytest.raises(ValueError, match="draw"):
        report.estimates(tmp_path, "adaptive", report.archive())
