"""Check calendar, training boundary and direct likelihood identities."""
import json

import numpy as np
import pytest

from . import report as r

old = r.paired.old


def test_vintage():
    fit = json.loads((r.DEFAULT/"run.json").read_text())
    assert fit["annual_state"]["n"] == 726
    assert fit["fits"]["updated"]["fit_end_exclusive"] == "2024-01-01 00:00:00"
    later = json.loads((r.paired.DEFAULT/"run.json").read_text())
    assert fit["fits"]["original"] == later["fits"]["original"]
    assert fit["fits"]["updated"]["csv_sha256"] != later["fits"]["updated"]["csv_sha256"]
    a = old.read(r.DEFAULT/"weeks.csv")
    b = old.read(r.paired.DEFAULT/"weeks.csv")
    assert not set(a.issue).intersection(b.issue)
    assert not set(a.assessment_seed).intersection(b.assessment_seed)


def test_direct_scores():
    w = old.read(r.DEFAULT/"weeks.csv")
    s = r.report()
    assert len(s) == 13 and s.issues.eq(15).all() and s.events.eq(42).all()
    early = w[w.side == "early"].set_index("issue")
    late = w[w.side == "late"].set_index("issue")
    assert (late.events == 0).sum() == 1
    assert [a.prior_week_missing.sum() for a in (early,late)] == [19,9]
    diff = late.v510-early.v510
    assert s.gain.iloc[0] == pytest.approx(np.exp(diff.sum()/late.events.sum()))
    for side, frame in [("early",early), ("late",late)]:
        best = frame[list(old.RIVALS)].sum().idxmax()
        row = s[s.contrast == side].iloc[-1]
        assert row.reference == best
        assert row.delta_nats == pytest.approx((frame.v510-frame[best]).sum())


def test_wrong_feedback_rejected():
    w = old.read(r.DEFAULT/"weeks.csv")
    meta = json.loads((r.DEFAULT/"run.json").read_text())
    schedule = old.read(r.paired.ROOT/"forecast_v515/manifest.csv")
    w.loc[0,"closed_blocks"] += 1
    with pytest.raises(ValueError, match="closed feedback"):
        r.paired.verify_panel(w, meta, schedule, 2024, "2024-09-11T15:37:34Z", 942000)
