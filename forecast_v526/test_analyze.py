"""Offline checks of the frozen score attribution and aggregate report."""
import numpy as np
import pandas as pd
import pytest

from forecast_v526 import analyze


def fixture():
    return pd.DataFrame(dict(
        d=[1., 1.], s=[2., 2.], n=[0, 1], threshold=[4, 3], p=[0., 1.],
        y=[1, 0], component=[0, 0], mcat=[4., 3.01], main=[6., 5.9],
        lag=[2*analyze.DAY, 2*analyze.DAY-1], ms_lat=[24., 50.], ms_lon=[-125., -66.]))


def test_horizon_changes_only_future_exposure():
    d = fixture()
    for days in (1, 7):
        history = 2 + np.log(1.05/.05)
        expected = 1 - (history/(history + np.log((2.05+days)/2.05)))**np.array([.025, 1.25])
        np.testing.assert_allclose(analyze.probability(d, days), expected)
        # No influence from the outcome or the reference forecast.
        np.testing.assert_allclose(analyze.probability(d.assign(y=1-d.y, p=1-d.p), days), expected)
    with pytest.raises(ValueError):
        analyze.probability(d, 2)


def test_shared_group_clipping_and_attribution():
    d = fixture()
    out = analyze.attribution(d, 1)
    a, b = analyze.probability(d, 1)
    assert out["hit_nats"] == pytest.approx(np.log(a/1e-6))
    assert out["quiet_nats"] == pytest.approx(np.log((1-b)/1e-6))
    assert out["groups"] == 1
    np.testing.assert_allclose([out["low"], out["high"]], out["gain"])
    assert out["brier"] == pytest.approx(((a-1)**2+b**2)/2)


def test_partition_boundaries():
    parts = dict(analyze.partitions(fixture()))
    assert "us_box_no" not in parts
    assert len(parts["us_box_yes"]) == 2
    for key in ("main_ge6_yes","mcat_gt_target_no","prior_nonzero_no","lag48_yes"):
        assert list(parts[key].index) == [0]


def test_archived_panels_and_additive_splits():
    report = pd.read_csv(analyze.DEST/"summary.csv")
    analyze.verify(report)
    keys = ["panel", "days", "threshold"]
    assert not report.duplicated(keys+["stratum"]).any()
    assert len(report.groupby(keys)) == 8
    cols = ["sequences","hits","expected","usgs_expected","hit_nats","quiet_nats","delta_nats"]
    for _, panel in report.groupby(keys):
        all_rows = panel[panel.stratum=="all"]
        assert len(all_rows) == 1
        for name in ("mcat_gt_target","main_ge6","prior_nonzero","lag48","us_box"):
            parts = panel[panel.stratum.isin([name+"_yes",name+"_no"])]
            np.testing.assert_allclose(parts[cols].sum(), all_rows[cols].iloc[0], atol=1e-10)
