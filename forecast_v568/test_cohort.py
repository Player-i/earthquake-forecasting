"""Metadata-only clock, reservation, alias and pinned screen checks."""
from hashlib import sha256
import os
from pathlib import Path

import pandas as pd
import pytest

from forecast_v568.cohort import DAY, END, START, eligible, screen, select


def issue(start=START, age=9, event="x", lon=175.):
    update = start - 300000
    return dict(event=event, vid=event + "/1", code=event, source="us", has_fd=True,
                region_filled=False, model_name="Reasenberg-Jones",
                region_class="['SphRegionCircle']", reg_lat=40., reg_lon=lon,
                reg_radius=50., t0=start, t1=start+7*DAY, age=age,
                ms_time=update-age*DAY, cat_end=update, creation_time=update,
                update_time=update, ms_id=event, all_ids=None, ms_ids=None)


def test_maturity_and_publication_boundaries():
    last = END - 7*DAY
    x = issue()
    rows = [x, issue(START-1), issue(last), issue(last+1),
            dict(x, update_time=x["update_time"]+1),
            dict(x, cat_end=x["creation_time"]+1),
            issue(age=0), issue(age=60), issue(age=59.5)]
    assert eligible(pd.DataFrame(rows), set()).tolist() == [
        True, False, True, False, False, False, False, True, True]


def test_protected_population():
    rows = [issue(), issue(event="etas"), dict(issue(), reg_lat=34.5, reg_lon=-118.)]
    assert eligible(pd.DataFrame(rows), {"etas"}).tolist() == [True, False, False]


def test_first_nonoverlap_and_alias_exclusions():
    x = dict(issue(), all_ids='["alias"]')
    duplicate = dict(issue(START+DAY, event="d", lon=165.), ms_ids='["alias"]')
    nearby = issue(START+DAY, event="n")
    sealed = dict(issue(event="s", lon=170.), ms_id="protected")
    other = issue(START+DAY, event="o", lon=150.)
    frame = pd.DataFrame([nearby, sealed, other, duplicate, x])
    picks = select(frame, [(START-DAY, START, 40., 175., 50.)], {"protected"}, {"alias"})
    assert picks.event.tolist() == ["x", "o"]
    assert picks.new_mainshock.tolist() == [False, True]
    blocked = select(frame, [(START-DAY, START+1, 40., 175., 50.)], {"protected"}, set())
    assert blocked.event.tolist() == ["d", "n", "o"]


@pytest.mark.skipif(not (os.getenv("OAF_ARCHIVE") and os.getenv("OAF_AUTUMN_RAW")),
                    reason="requires original archive and autumn issue cache")
def test_pinned_screen():
    frame = screen(Path(os.environ["OAF_ARCHIVE"]), Path(os.environ["OAF_AUTUMN_RAW"]))
    assert frame.event.nunique() == len(frame) == 48
    assert not frame.new_mainshock.any()
    assert sha256(frame.to_csv(index=False).encode()).hexdigest() == (
        "56f22594e255ef9be1c1c8f093f54ccefc561a776470f5ede275f2f7aba5203a")


def test_query_padding_excludes_protected_cap():
    # At this longitude, one degree of latitude is 111.12 km.
    def at(distance):
        return dict(issue(), reg_lon=-118., reg_lat=34.5+distance/111.12)
    rows = pd.DataFrame([at(652.), at(654.)])
    assert eligible(rows, set()).tolist() == [False, True]
