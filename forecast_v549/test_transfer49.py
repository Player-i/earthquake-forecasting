"""Synthetic weekly transfer checks, independent of the archive."""
import numpy as np
import pandas as pd
import pytest

from forecast_v529.model import predictions
from forecast_v545.horizon import controls
from forecast_v547.audit import probabilities
from forecast_v547.model import forecast


@pytest.mark.parametrize("times,n4,mc", [
    ([], 0, 2.6),
    ([.001, .04, 34.99], 2, 4.4),
    ([35., np.nextafter(35., np.inf), 49.], 1, 3.5),
    ([40., 41., 45., 48.], 4, 3.),
    (np.linspace(.1, 49., 87), 9, 3.2),
])
def test_weekly_transfer(times, n4, mc):
    d, s = 49., 49.025
    args = times, n4, d, s, mc, 7
    candidate = forecast(*args)
    baseline = controls(*args)["nested"]
    rows = pd.DataFrame(dict(d=d, s=s, threshold=[3, 4], n3=len(times), n4=n4, mcat=mc))
    np.testing.assert_allclose(baseline, predictions(rows)["nested"], rtol=0, atol=1e-14)
    actual = np.stack([candidate["candidate"], candidate["always_local"], baseline])
    np.testing.assert_allclose(actual, probabilities(*args), rtol=0, atol=1e-10)
    assert np.all((0 <= actual[:, 1]) & (actual[:, 1] <= actual[:, 0]) & (actual[:, 0] <= 1))


def test_recent_window_left_boundary():
    at = forecast([35.], 0, 49., 49.01, 3., 7)
    before = forecast([34.], 0, 49., 49.01, 3., 7)
    after = forecast([np.nextafter(35., np.inf)], 0, 49., 49.01, 3., 7)
    for key in ("candidate", "always_local"):
        np.testing.assert_array_equal(at[key], before[key])
        assert after[key][0] > at[key][0]


def test_no_reports_in_release_gap():
    with pytest.raises(ValueError):
        forecast([49.005], 0, 49., 49.01, 3., 7)


def test_public_release_deadline():
    from forecast_v549.replay import deadline
    assert deadline(0, 1, 300001) == "ok"
    assert deadline(0, 2, 300001) == "short_lead"
    assert deadline(0, 10, 10) == "late_index"
    assert deadline(5, 1, 300001) == "late_index"
