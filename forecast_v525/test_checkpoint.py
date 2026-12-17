from datetime import datetime, timedelta, timezone
import pytest

from .checkpoint import FIRST, END, FINAL, status


def test_deadline():
    assert FIRST < END and FINAL == datetime(2027,5,6,tzinfo=timezone.utc)
    assert status(FINAL-timedelta(microseconds=1)).startswith("Sealed")
    assert status(FINAL).startswith("Verify")
    with pytest.raises(ValueError):
        status(FIRST.replace(tzinfo=None))
