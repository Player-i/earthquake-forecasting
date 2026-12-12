"""Offline blind-scan and calibration tests. No waveform dependencies required."""
import numpy as np
import pandas as pd
import pytest

from forecast_v55 import weak


def test_hard_is_two_of_three_within_five_seconds():
    p = np.zeros((2, 3, weak.VALID))
    p[:, 0, 0] = .9
    p[0, 1, 500] = p[1, 1, 501] = .4
    p[:, 2, -1] = .6
    scores = weak.scan(p, .1)
    np.testing.assert_allclose(scores["hard"], [.4, 0])
    np.testing.assert_array_equal(scores["soft"], 0.)


def test_soft_uses_weak_evidence_and_slide_breaks_coincidence():
    p = np.zeros((2, 3, weak.VALID))
    p[:, :, 1100] = [[.8, .4, .01], [.8, .4, .05]]
    scores = weak.scan(p, .1)
    assert 0 < scores["soft"][0] < scores["soft"][1]
    np.testing.assert_array_equal(scores["slide"], [0., 0.])
    for name in ("hard", "censored"):
        assert scores[name][0] == scores[name][1]
    # Each score must be independent of the other entries in its batch.
    for name, value in weak.scan(p[:1], .1).items():
        assert value[0] == scores[name][0]
    p[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="probability"):
        weak.scan(p, .1)


def _ledger():
    rows = []
    for event, trials in weak.design(weak.panel()):
        for i, trial in enumerate(trials):
            for level in weak.LEVELS:
                if level == 0:
                    value = .9 if i < 4 else .1
                elif event["split"] == "calibration":
                    value = .99
                else:
                    value = .9 if 1 <= i <= 6 else .1
                rows.append(dict(event=event["event"], split=event["split"], window=i,
                                 bin_start=trial[0], level=level,
                                 **dict.fromkeys(weak.RULES, value)))
    return pd.DataFrame(rows).sample(frac=1, random_state=7)


def test_cutoff_uses_only_unique_calibration_shams_and_strict_ties():
    ledger = _ledger()
    cuts, summary = weak.summarize(ledger)
    assert len(cuts) == 4
    assert (cuts.cutoff == .1).all() and (cuts.calibration_ties == 304).all()
    assert (cuts.calibration_n == 320).all() and (cuts.calibration_alerts == 16).all()
    primary = summary[summary.group == "weak"]
    assert (primary.windows == 320).all() and (primary.probes == 960).all()
    assert (primary.new == 36).all() and (primary.lost == 12).all()
    np.testing.assert_allclose(primary.net, 2 / 80)
    np.testing.assert_allclose(primary.rank_score, .5 * 6 / 80)
    assert (summary[summary.group == "weak_omit"].probes == 720).all()
    ledger.loc[ledger.split == "test", "hard"] = 1.
    revised, _ = weak.summarize(ledger)
    np.testing.assert_array_equal(cuts.cutoff, revised.cutoff)


def test_reject_missing_or_misassigned_windows():
    ledger = _ledger()
    with pytest.raises(ValueError, match="paired"):
        weak.summarize(ledger.iloc[1:])
    with pytest.raises(ValueError, match="paired"):
        weak.summarize(ledger.assign(split="test"))
