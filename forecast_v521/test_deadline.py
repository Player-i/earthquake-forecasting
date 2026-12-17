from datetime import datetime

import pytest

from forecast_v521.deadline import compare, targets


def test_time_rounding_and_week_boundaries():
    start = datetime(2025, 1, 5)
    data = (b"2025/01/04 23:59:59.9996 eq l 2.95 l 32.0005 -118.0005 3 A 1 2 3\n"
            b"2025/01/11 23:59:59.9996 eq l 3.00 l 34.0000 -116.0000 3 A 2 2 3\n"
            b"2025/01/05 00:00:00.0005 eq l 3.01 l 37.0000 -114.0000 3 A 3 2 3\n"
            b"2025/01/05 00:00:00.0000 eq l 2.94 l 36.0000 -114.0000 3 A 4 2 3\n"
            b"### Number of rows returned: 4\n")
    assert targets(data, start) == {b"1": (start, 32001, -118000), b"3": (start, 37000, -114000)}
    with pytest.raises(ValueError, match="Incomplete"):
        targets(data[:-2], start)
    with pytest.raises(ValueError, match="repeated"):
        targets(data.replace(b"A 2 ", b"A 1 "), start)


def test_distinguish_revision_types():
    a = {"a": (0, 1, 2), "b": (0, 1, 2), "c": (0, 1, 2)}
    b = {"a": (1, 1, 2), "b": (0, 1, 3), "d": (0, 1, 2)}
    assert compare(a, b) == dict(d28=3, annual=3, only_d28=1, only_annual=1,
                                 changed_ms=1, changed_cell=1, mismatched_weeks=1)
    assert compare(a, a)["mismatched_weeks"] == 0
