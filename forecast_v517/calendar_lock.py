"""Build only the historical replay calendar. No catalogs or forecasts."""
from datetime import datetime, timedelta, timezone
from typing import NamedTuple

START = datetime(2026,2,1,tzinfo=timezone.utc)
DAY = timedelta(days=1)
FINAL = datetime(2027,1,17,tzinfo=timezone.utc)


class Window(NamedTuple):
    issue: datetime
    frozen: datetime
    deadline: datetime
    seed: int
    check_seed: int


def windows():
    for i in range(322):
        week = START+(i//7)*7*DAY
        yield Window(START+i*DAY,week,week+35*DAY,945000+i,1045000+i)


def select(chain, cutoff, max_age):
    """Caller verifies first-parent chain through FINAL before selection."""
    selected = None
    for stamp, sha in chain:
        if stamp.utcoffset() != timedelta(0) or not sha:
            raise ValueError("Expected UTC archive")
        if selected is not None and selected[0] <= stamp:
            raise ValueError("Expected newest first")
        if stamp < cutoff:
            if cutoff-stamp > max_age:
                raise ValueError("Stale archive")
            return stamp, sha
        selected = stamp, sha
    raise ValueError("No release")


def lock(chain):
    if not chain or chain[0][0] < FINAL:
        raise ValueError("Incomplete label history")
    if any(a[0] <= b[0] for a,b in zip(chain,chain[1:])):
        raise ValueError("Ambiguous chronology")
    return [(w,select(chain,w.issue,4*DAY),select(chain,w.frozen,4*DAY),
             select(chain,w.deadline,36*timedelta(hours=1))) for w in windows()]
