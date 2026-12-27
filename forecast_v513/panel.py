"""Offline calendar, cutoff selection and paired indices. No forecast generation."""
from datetime import datetime, timedelta, timezone
from typing import NamedTuple

import numpy as np

DAY = timedelta(days=1)
FIRST = datetime(2026, 12, 20, tzinfo=timezone.utc)


class Window(NamedTuple):
    issue: datetime
    earlier: datetime
    end: datetime
    label_deadline: datetime
    seed: int
    repeat_seed: int


def panel():
    for i in range(13):
        issue = FIRST + 7*i*DAY
        yield Window(issue, issue-DAY, issue+7*DAY, issue+35*DAY, 931043+i, 1031043+i)


def release(history, deadline, *, require_fresh=True):
    """Select (aware UTC commit timestamp, SHA) from a verified oldest-first chain.

    Caller must first establish ancestry and complete coverage through the
    deadline. Require freshness only for current-year issue histories.
    """
    if deadline.utcoffset() != timedelta(0):
        raise ValueError("UTC deadline required")
    selected = None
    for stamp, sha in history:
        if stamp.utcoffset() != timedelta(0) or not sha:
            raise ValueError("Invalid release")
        if stamp >= deadline:
            continue
        if selected is not None and stamp <= selected[0]:
            raise ValueError("Ambiguous chronology")
        selected = stamp, sha
    if selected is None or (require_fresh and deadline-selected[0] > timedelta(hours=36)):
        raise ValueError("Unavailable or stale release")
    return selected


def bootstrap():
    starts = np.random.default_rng(1).integers(13, size=(2000, 7))
    pairs = (starts[:, :, None] + np.arange(2)) % 13
    return pairs.reshape(2000, 14)[:, :13]


if __name__ == "__main__":
    for window in panel():
        print(*(x.isoformat() if isinstance(x, datetime) else x for x in window))
