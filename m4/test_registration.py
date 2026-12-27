"""Synthetic release selection and maturity tests. No verification files."""
import json

import pandas as pd
import pytest

from m4 import registration as reg
from oaf.panel import DAY, WEEK


START = pd.Timestamp("2026-10-01T00:00:00Z").value // 1_000_000


def release(event="new", start=START, n3=1, lag=2 * DAY):
    return dict(event=event, vid=f"{event}/{start-10}", code=event, source="us",
                update_time=start-10, creation_time=start-20, cat_end=start-20,
                ms_time=start-20-lag, has_fd=True, region_class="['SphRegionCircle']",
                region_filled=False, reg_radius=8, min_depth=-5, max_depth=700,
                obs=json.dumps([dict(magnitude=3, count=n3)]))


def windows(*versions):
    return pd.DataFrame(
        [dict(vid=v["vid"], kind="issued", label="1 Week", mag=m, above_main=False,
              t0=v["update_time"]+10, t1=v["update_time"]+10+WEEK)
         for v in versions for m in (3, 4)])


def manifest(*versions):
    return pd.DataFrame([dict(**v, t0=v["update_time"]+10, index_time=v["update_time"]+1,
                              status="ok") for v in versions], columns=reg.MANIFEST_COLUMNS)


def test_only_same_window_issued_threshold_pairs():
    assert reg.WINDOW_COLUMNS == ["vid", "kind", "label", "mag", "above_main", "t0", "t1"]
    v = release()
    pair = windows(v)
    versions = pd.DataFrame([v])
    assert reg.candidates(versions, pair.iloc[:1]).empty
    for column, value in [("above_main", True), ("label", "1 Day"), ("kind", "other"),
                          ("t0", START+1), ("t1", START+WEEK+1)]:
        w = pair.copy()
        w.loc[1, column] = value
        assert reg.candidates(versions, w).empty
    with pytest.raises(ValueError, match="Ambiguous"):
        reg.candidates(versions, pd.concat([pair, pair]))


def test_inclusive_age_and_strict_publication():
    rows = [release(str(i), lag=lag) for i, lag in enumerate([DAY-1, DAY, WEEK, WEEK+1])]
    assert set(reg.candidates(pd.DataFrame(rows), windows(*rows)).event) == {"1", "2"}
    v = release()
    for changes in [dict(update_time=START), dict(cat_end=START-19), dict(source="other"),
                    dict(has_fd=False), dict(region_filled=True), dict(reg_radius=0)]:
        assert reg.candidates(pd.DataFrame([{**v, **changes}]), windows(v)).empty
    for changes in [dict(index_time=START), dict(index_time=START-11), dict(status="late")]:
        assert reg.public(manifest(v).assign(**changes)).empty


def test_old_ids_excluded_no_substitution_and_exact_maturity():
    old = release("old", pd.Timestamp("2025-12-03T00:00:00Z").value // 1_000_000)
    first, later = release("twice"), release("twice", START+DAY)
    active, inactive = release(), release("quiet", START-1, n3=0)
    rows = [later, old, inactive, first, active]
    candidates = reg.candidates(pd.DataFrame(rows), windows(*rows))
    prior = manifest(old)
    autumn = manifest(old, later, active, inactive)
    cutoff = START + 5*WEEK
    result = reg.summarize(candidates, prior, autumn, cutoff)
    assert result["prior_embargo_ids"] == 1
    assert result["autumn_manifest_overlap_prior_ids"] == ["old"]
    assert result["new_public_overlap_prior_ids"] == []
    assert result["new_without_public_match"] == ["twice"]
    assert result["new_public_mature_ids"] == 2
    assert result["new_public_mature_active_ids"] == 1
    earlier = reg.summarize(candidates, prior, autumn, cutoff-1)
    assert earlier["new_public_mature_ids"] == 1
    assert earlier["new_public_mature_active_ids"] == 0
    wrong = reg.summarize(candidates, prior, autumn.assign(code="wrong"), cutoff)
    assert wrong["new_public_ids"] == 0
    with pytest.raises(ValueError, match="Prior"):
        reg.summarize(candidates, prior.assign(vid="wrong"), autumn, cutoff)
