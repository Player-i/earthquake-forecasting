from datetime import timedelta

import numpy as np
import pytest

from .panel import panel, release, bootstrap


def test_calendar():
    weeks = list(panel())
    assert len(weeks) == 13
    assert weeks[0].issue.isoformat() == "2026-12-20T00:00:00+00:00"
    assert weeks[-1].label_deadline.isoformat() == "2027-04-18T00:00:00+00:00"
    assert all(a.end == b.issue for a, b in zip(weeks, weeks[1:]))
    assert all(w.issue.weekday() == 6 and w.issue-w.earlier == timedelta(days=1)
               and w.label_deadline-w.end == timedelta(days=28) for w in weeks)
    assert len({k for w in weeks for k in (w.seed, w.repeat_seed)}) == 26


def test_strict_deadlines_and_age():
    w = next(panel())
    old = (w.issue-timedelta(hours=36), "a")
    history = [old, (w.earlier, "b"), (w.issue, "c")]
    assert release(history, w.earlier) == old
    assert release(history, w.issue) == history[1]
    assert release([old], w.issue) == old
    later = w.issue+timedelta(seconds=1)
    with pytest.raises(ValueError, match="stale"):
        release([old], later)
    assert release([old], later, require_fresh=False) == old
    with pytest.raises(ValueError, match="chronology"):
        release([old, old], w.issue)


def test_circular_pairs():
    idx = bootstrap()
    assert idx.shape == (2000, 13) and idx.min() == 0 and idx.max() == 12
    np.testing.assert_array_equal(idx[:, 1::2], (idx[:, :12:2]+1) % 13)
