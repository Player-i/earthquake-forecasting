"""Regression tests for the independent replay and extension."""
import json
import numpy as np
import pandas as pd
import pytest

from . import report as r


def inputs():
    return (r.old.read(r.DEFAULT/"weeks.csv"), json.loads((r.DEFAULT/"run.json").read_text()),
            r.old.read(r.DEFAULT/"replay.csv"))


def test_extension():
    tab, pooled = r.report()
    assert len(tab) == 22 and len(pooled) == 6
    assert tab.events.eq(37).all() and pooled.events.eq(144).all()
    assert tab.excluded_draws.eq(0).all()
    counts = tab.reference.isin(r.paired.BASELINES)
    np.testing.assert_allclose(tab.loc[counts, "conditional_delta_nats"], 0, atol=1e-10)
    for k in r.paired.KEYS:
        part = tab[tab.model == k]
        best = part[part.reference == "best_of_eight"].iloc[0]
        arms = part[part.reference.isin(r.old.RIVALS)]
        assert best.gain == pytest.approx(arms.gain.min())
        assert best.low <= arms.low.min()+1e-12


def test_count_and_revision_totals():
    rows, _, _ = inputs()
    assert list(rows.events) == [6, 3, 6, 13, 9]
    audit = r.old.read(r.DEFAULT/"revisions.csv")
    m3 = audit[audit.threshold == 3]
    assert list(m3.current) == [0, 6, 0, 4, 3]
    assert list(m3.revised) == [0, 6, 3, 6, 13]
    assert m3.missing.sum() == 15 and m3.missing_precommit.sum() == 1


@pytest.mark.parametrize("field", ["latest_origin", "closed_blocks", "controls", "max_cell_error"])
def test_impossible_history_or_integration(field):
    rows, meta, checks = inputs()
    rows.loc[0, field] = rows.issue.iloc[0] if field == "latest_origin" else rows.loc[0, field]+1
    with pytest.raises(ValueError):
        r.check(rows, meta, checks)


def test_changed_stream_or_replay():
    rows, meta, checks = inputs()
    checks.loc[0, "max_abs_difference"] = .001
    with pytest.raises(ValueError, match="tolerance"):
        r.check(rows, meta, checks)
    checks.loc[0, "max_abs_difference"] = 0.
    meta["assessment_seeds"][1] = 5100
    with pytest.raises(ValueError, match="inputs"):
        r.check(rows, meta, checks)


def test_zero_report_resamples():
    w = r.paired.ablate(r.old.read(r.old.DEFAULT/"weeks.csv"))
    example = w.loc[w.events == 0].iloc[:2]
    mixed = pd.concat([example, w.loc[w.events > 0].iloc[:3]])
    table = r.weekly(mixed)
    assert table.excluded_draws.eq(2**5).all()
    assert table.excluded_deletions.eq(0).all()
