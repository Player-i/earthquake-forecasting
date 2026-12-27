from datetime import timedelta
import pytest

from .calendar_lock import FINAL, calendar


def chain():
    return [(FINAL-timedelta(days=i),str(i)) for i in range(360)]


def test_no_early_results():
    with pytest.raises(ValueError,match="Incomplete"):
        calendar(chain()[1:])
    with pytest.raises(ValueError,match="Unordered"):
        calendar(chain()[:1]+chain())


def test_original_deadlines_and_age_at_issue():
    rows = calendar(chain())
    assert len(rows)==322 and rows[-1]["label_commit"]=="1"
    assert not any(r["exclude_sensitivity"] for r in rows)
    assert all(r["sunday_age_seconds"]==86400 for r in rows)


def test_joint_exclusion_and_cap():
    # Last label is exactly four days old. No issue falls in the gap.
    rows = calendar(chain()[:1]+chain()[4:])
    assert sum(r["exclude_sensitivity"] for r in rows)==7
    assert rows[-1]["label_age_seconds"]==96*3600
    with pytest.raises(ValueError,match="Stale"):
        calendar(chain()[:1]+chain()[5:])
    # A missing midweek update excludes both policies for that entire week.
    rows = calendar(chain()[:46]+chain()[47:])
    assert sum(r["exclude_sensitivity"] for r in rows)==7
