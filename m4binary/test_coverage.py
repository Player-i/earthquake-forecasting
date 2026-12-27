"""Boundary tests for the outcome-blind local archive audit."""
from hashlib import sha256
import json

import pandas as pd
import pytest

from m4binary import coverage
from oaf.panel import DAY, WEEK


START = 20 * DAY
EXTRACT = START + WEEK + 28 * DAY


def sample(delay=-1, age=DAY):
    vid = f"event/{START+delay}"
    release = dict(event="event", vid=vid, source="us", update_time=START+delay,
                   creation_time=START-100, ms_time=START-100-age, cat_end=START-100,
                   has_fd=True, region_filled=False, region_class="['SphRegionCircle']",
                   reg_radius=25, min_depth=0, max_depth=700,
                   obs=json.dumps([dict(magnitude=3, count=1)]))
    windows = [dict(vid=vid, kind="issued", mag=m, above_main=False,
                    t0=START, t1=START+WEEK) for m in (3, 4)]
    return pd.DataFrame([release]), pd.DataFrame(windows)


def test_strict_update_inclusive_age_and_maturity():
    v, w = sample()
    assert coverage.weekly(v, w, EXTRACT).timely.item()
    assert not coverage.weekly(v, w, EXTRACT-1).mature.item()
    assert not coverage.weekly(*sample(age=DAY-1), EXTRACT).candidate.item()
    assert coverage.weekly(*sample(age=WEEK), EXTRACT).candidate.item()
    assert not coverage.weekly(*sample(age=WEEK+1), EXTRACT).candidate.item()
    g = coverage.weekly(*sample(delay=0), EXTRACT)
    assert g.active.item() and not g.timely.item()
    assert coverage.closest(g)["delay_ms"] == 0


def test_only_unambiguous_same_window_pairs():
    assert coverage.WINDOW == ["vid", "kind", "mag", "above_main", "t0", "t1"]
    v, w = sample()
    for column, value in [("kind", "other"), ("above_main", True), ("t1", START + DAY)]:
        changed = w.copy()
        changed.loc[1, column] = value
        assert not coverage.weekly(v, changed, EXTRACT).paired.item()
    w.loc[1, ["t0", "t1"]] += 1
    assert not coverage.weekly(v, w, EXTRACT).paired.item()
    with pytest.raises(ValueError, match="Duplicate"):
        coverage.weekly(v, pd.concat([w, w]), EXTRACT)


def test_saved_coverage():
    summary = json.loads((coverage.OUT / "coverage.json").read_text())
    path = coverage.OUT / "coverage.csv"
    assert sha256(path.read_bytes()).hexdigest() == summary["sha256"]["coverage.csv"]
    rows = pd.read_csv(path)
    assert rows.id.is_unique and len(rows) == 53
    assert summary["us"]["ids"] == len(rows) + sum(
        summary[k] for k in ("prior_ids_including_embargo", "autumn_ids", "late_ids"))
    assert rows.mature.sum() == rows.mature_late.sum() == 217
    assert rows.mature_active.sum() == 84
    assert rows.mature_prestart.sum() == 0
    assert rows.nearest_mature_delay_ms.min() == 34433
    assert len(summary["autumn_active"]) == 2
    assert not any(item["mature"] for item in summary["autumn_active"])
