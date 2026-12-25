"""Conditional daily-unit arithmetic; not a CSEP data loader."""
from datetime import date, datetime, timedelta
from fractions import Fraction
import math


def decimal_fraction(day):
    start = date(day.year, 1, 1)
    end = date(day.year+1, 1, 1)
    return Fraction(day.year) + Fraction((day-start).days, (end-start).days)


def configured_scale(start, end, forecast_unit=1):
    """Exact arithmetic for documented floatCSEP loader, UTC day edges.

    Source loader uses floating-point decimal_year; this computes its
    mathematically equivalent value for dates at midnight.
    """
    if (not isinstance(start, date) or isinstance(start, datetime)
            or not isinstance(end, date) or isinstance(end, datetime)
            or end <= start
            or (forecast_unit is not None and (
                not math.isfinite(forecast_unit) or forecast_unit <= 0))):
        raise ValueError("bad interval or unit")
    return Fraction(1) if forecast_unit is None else (
        (decimal_fraction(end)-decimal_fraction(start)) / forecast_unit)


def round_bounds(header, scale, decimals=4):
    """Conditional inverse interval for pre-quantization rounded scalar.

    Does not authenticate that the scale was used. Converter rounding
    must be applied separately before inferring actual archival rates.
    """
    if (not math.isfinite(header) or header < 0
            or not math.isfinite(scale) or scale <= 0
            or not isinstance(decimals, int) or not 0 <= decimals <= 15):
        raise ValueError("invalid header or scale")
    half = 0.5 * (10.0 ** -decimals)
    return max(0., header-half)/scale, (header+half)/scale


def synthetic_log_gain(rate, reported, factor=.95):
    if (not math.isfinite(rate) or rate <= 0
            or not math.isfinite(reported) or reported < 0
            or not math.isfinite(factor) or factor <= 0):
        raise ValueError("positive finite rate and scale required")
    return reported*math.log(factor)+(1-factor)*rate


def demonstrate():
    start, end = date(2017,1,1), date(2017,4,1)
    scales = {configured_scale(start+timedelta(days=i),
                               start+timedelta(days=i+1), 1)
              for i in range((end-start).days)}
    if scales != {Fraction(1,365)}:
        raise ValueError("Unexpected calendar")
    scale = scales.pop()
    # Arbitrary synthetic daily count, not a measured forecast or event.
    rate = 1.5
    scaled = rate * float(scale)
    header = round(scaled, 4)
    lo, hi = round_bounds(header, float(scale))
    return {
        "conditional_scale": str(scale),
        "configured_no_unit_scale": str(configured_scale(start,start+timedelta(days=1),None)),
        "calendar_days": (end-start).days,
        "synthetic_rate": rate,
        "synthetic_scaled_rate": scaled,
        "synthetic_header": header,
        "synthetic_inverse_bounds": [lo, hi],
        "synthetic_original_delta_for_one_report": synthetic_log_gain(rate,1),
        "synthetic_wrong_unit_delta_for_one_report": synthetic_log_gain(scaled,1),
        "warning": "All rates and counts are synthetic; actual viewer generation and original HDF5 unverified.",
        "assessment_score": None,
    }


if __name__ == "__main__":
    import json
    print(json.dumps(demonstrate(),sort_keys=True,indent=2))
