"""Synthetic checks for the relative detector, without waveform dependencies."""
import numpy as np
import pandas as pd
import pytest

from forecast_v55 import weak
from forecast_v56 import detector


def test_subthreshold_peaks_can_contribute_and_need_coincidence():
    p = np.full((3, 3, detector.VALID), 1e-5)
    p[0, :, 1300] = .01
    p[1, 0, 1300] = .9
    p[2, 0, 0] = p[2, 1, 501] = .01
    result = detector.scan(p, .1)
    expected = 2*np.arcsinh(np.log(1000.)/np.log(2.))
    np.testing.assert_allclose(result["relative"], [expected, 0., 0.])
    np.testing.assert_array_equal(result["gated"], 0.)
    np.testing.assert_array_equal(result["slide"], 0.)
    np.testing.assert_array_equal(result["hard"], weak.scan(p, .1)["hard"])


def test_scale_is_station_local_and_gate_preserves_normalization():
    p = np.exp(np.linspace(-15., -7., detector.VALID))[None, None, :]
    p = np.tile(p, (1, 3, 1))
    p[0, :, 950] = .01
    other = p * np.array([12., 16., 24.])[None, :, None]
    result = detector.scan(np.concatenate([p, other]), .1)
    np.testing.assert_allclose(result["relative"][0], result["relative"][1])
    assert result["gated"][0] == 0.
    assert result["gated"][1] == result["relative"][1]
    assert result["relative"][0] == detector.scan(p, .1)["relative"][0]
    np.testing.assert_array_equal(detector.scan(np.zeros_like(p), .1)["relative"], 0.)
    p[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="probability"):
        detector.scan(p, .1)


def _ledger():
    rows = []
    for e, trials in detector.design(detector.panel()):
        for i, trial in enumerate(trials):
            for level in detector.LEVELS:
                if level == 0:
                    value = .9 if i < 4 else .1
                elif e["split"] == "calibration":
                    value = 1.
                else:
                    value = .9 if 1 <= i <= 6 else .1
                rows.append(dict(event=e["event"], split=e["split"], window=i,
                                 bin_start=trial[0], level=level, hard=value,
                                 relative=value, gated=.1*value, slide=0.))
    return pd.DataFrame(rows).sample(frac=1, random_state=56)


def test_paired_effects_and_fixed_vs_recalibrated_gate():
    ledger = _ledger()
    operating, summary = detector.summarize(ledger)
    assert (operating.calibration_n == 320).all()
    assert operating.set_index("rule").loc["relative", "calibration_alerts"] == 16
    assert operating.set_index("rule").loc["slide", "calibration_alerts"] == 0
    primary = summary[summary.group == "weak"].set_index("rule")
    assert primary.loc["relative", "new"] == primary.loc["gated", "new"] == 36
    assert primary.loc["relative", "new_requiring_weak"] == 36
    assert primary.loc["relative", "lost"] == 12
    assert primary.loc["relative", "paired_win"] == pytest.approx((3 + .5*76)/80)
    assert primary.loc["slide", "paired_win"] == .5
    ledger.loc[ledger.split == "test", "relative"] = 1.
    revised, _ = detector.summarize(ledger)
    np.testing.assert_array_equal(operating.cutoff, revised.cutoff)


def test_reject_incomplete_pairs_and_gate_inconsistency():
    ledger = _ledger()
    with pytest.raises(ValueError, match="paired"):
        detector.summarize(ledger.iloc[:-1])
    with pytest.raises(ValueError, match="gated"):
        detector.summarize(ledger.assign(gated=2.))
