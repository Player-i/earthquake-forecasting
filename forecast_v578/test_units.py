from datetime import date, timedelta
from fractions import Fraction
import pytest

from .units import configured_scale, round_bounds, synthetic_log_gain, demonstrate


def test_all_2017_daily_windows():
    for i in range(90):
        start=date(2017,1,1)+timedelta(days=i)
        assert configured_scale(start,start+timedelta(days=1),1)==Fraction(1,365)
        assert configured_scale(start,start+timedelta(days=1),None)==1


def test_leap_calendar_and_inverse_rounding():
    day=date(2016,2,29)
    assert configured_scale(day,day+timedelta(days=1),1)==Fraction(1,366)
    lo,hi=round_bounds(.0041,1/365)
    assert lo <= 1.5 <= hi
    assert hi-lo == pytest.approx(.0001*365)


def test_wrong_unit_can_reverse_scalar_advantage():
    assert synthetic_log_gain(1.5,1) > 0
    assert synthetic_log_gain(1.5/365,1) < 0
    assert demonstrate()["assessment_score"] is None


def test_invalid_scale_and_zero_rate_fail_closed():
    day=date(2017,1,1)
    with pytest.raises(ValueError):
        configured_scale(day,day,1)
    with pytest.raises(ValueError):
        round_bounds(.1,0)
    with pytest.raises(ValueError):
        synthetic_log_gain(0,1)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf"), -1, 0])
def test_nonfinite_unit_or_scale_fails_closed(bad):
    day=date(2017,1,1)
    with pytest.raises(ValueError):
        configured_scale(day,day+timedelta(days=1),bad)
    with pytest.raises(ValueError):
        round_bounds(.1,bad)
    with pytest.raises(ValueError):
        synthetic_log_gain(1.5,1,bad)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf"), -1])
def test_nonfinite_header_or_report_fails_closed(bad):
    with pytest.raises(ValueError):
        round_bounds(bad,1/365)
    with pytest.raises(ValueError):
        synthetic_log_gain(1.5,bad)
