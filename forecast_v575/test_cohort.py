import os
from pathlib import Path

import pytest

from .cohort import merge_clipped, possible_free_week, run, START, END


def test_touching_half_open_intervals_cover():
    assert merge_clipped([(0, 5), (5, 11), (15, 16)], 1, 10) == [[1, 10]]
    assert not possible_free_week([(0, 5), (5, 11)], 1, 10, horizon=2)


def test_exact_gap_is_a_whole_eligible_window():
    assert possible_free_week([(0, 2), (9, 12)], 0, 12, horizon=7)
    assert not possible_free_week([(0, 2), (9, 12)], 0, 12, horizon=8)


def test_straddling_or_empty():
    assert merge_clipped([(-3, 2), (5, 8), (1, 7)], 0, 6) == [[0, 6]]
    assert possible_free_week([], 0, 7, horizon=7)
    assert not possible_free_week([], 0, 6, horizon=7)


@pytest.mark.skipif(not os.environ.get("OAF_ARCHIVE"), reason="pinned archive external")
def test_pinned_reservations():
    result = run(Path(os.environ["OAF_ARCHIVE"]))
    assert result["archive"]["v543_exact_vid_matches"] == 0
    assert result["clipped_unknown_geometry_union"] == [[START, END]]
    assert result["certifiable_new_forecast_windows"] == 0
    assert result["score"] is None
