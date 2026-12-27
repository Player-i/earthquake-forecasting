"""Offline checks for the fixed seven-day task, including quiet weeks."""
import json
import numpy as np
import pandas as pd
import pytest

from . import report

OUT = report.DEFAULT


def test_aggregate_and_revisions():
    pairs, audit = report.report()
    assert len(pairs) == 9
    assert pairs.issues.eq(38).all() and pairs.quiet.min() > 0
    assert pairs.gain.iloc[-1] == pairs.gain.min()
    assert list(audit.revised) == [829, 307, 111]
    assert list(audit.unchanged) == [702, 264, 94]
    assert list(audit.missing) == [87, 28, 11]


def test_prior_reconstruction():
    record = json.loads((OUT/"fit.json").read_text())
    prior = record["prior"]
    table = report.read(report.ROOT / "results/forecast_external/transfer/blocks.csv")
    start = table[table.dataset == "SCEDC_30"].iloc[0]
    assert prior["n"] == 1050
    for k, q in prior["q"].items():
        np.testing.assert_allclose((200+prior["n"])/(200+q), start[k+"_scale"], atol=1.e-8)


def test_reject_post_issue_history():
    week = report.read(OUT/"weeks.csv")
    meta = json.loads((OUT/"fit.json").read_text())
    week.loc[0, "latest_origin"] = week.issue.iloc[0]
    with pytest.raises(ValueError, match="historical cutoff"):
        report.verify(week, meta)


def test_reject_future_feedback():
    week = report.read(OUT/"weeks.csv")
    meta = json.loads((OUT/"fit.json").read_text())
    week.loc[2, "closed_blocks"] += 1
    with pytest.raises(ValueError, match="historical cutoff"):
        report.verify(week, meta)


def test_reject_corrupt_scale():
    week = report.read(OUT/"weeks.csv")
    meta = json.loads((OUT/"fit.json").read_text())
    week.loc[4, "adaptive_scale"] *= 1.01
    with pytest.raises(AssertionError):
        report.verify(week, meta)


def test_best_fixed_and_deletion():
    week = report.read(OUT/"weeks.csv")
    result = report.summary(week).iloc[-1]
    def gain(w):
        delta = w.v510.sum()-max(w[k].sum() for k in report.RIVALS)
        return np.exp(delta/w.events.sum())
    np.testing.assert_allclose(result.gain, gain(week), rtol=1.e-11)
    month = pd.to_datetime(week.issue).dt.month
    deleted = [gain(week[month != k]) for k in sorted(month.unique())]
    np.testing.assert_allclose([result.deletion_min, result.deletion_max],
                               [min(deleted), max(deleted)], rtol=1.e-11)


def test_count_conditional_split():
    table = report.read(OUT/"summary.csv")
    np.testing.assert_allclose(table.v510_nats-table.rival_nats,
                               table.count_delta_nats + table.conditional_delta_nats,
                               atol=1.e-10, rtol=0.)
    assert table.v510_expected.gt(0).all() and table.rival_expected.gt(0).all()
