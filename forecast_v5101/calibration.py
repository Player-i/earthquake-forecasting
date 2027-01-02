"""Explicitly classified GeoNet earthquake calibration; unresolved-type diagnostic.

Use only after V5.101 protocol and source gate commit. Unknown or missing
classification is excluded from the primary *confirmed* cohort, not called a
non-earthquake. All diagnostics are counts, never individual reports or IDs.
"""
from collections import Counter
import csv
from datetime import date
from pathlib import Path
from decimal import DecimalException

from forecast_v596.prepare import CAL_START, CAL_END, event_key, need, as_decimal
from forecast_v5100.acquire import ROLLINS_COLUMNS

YEARS = tuple(range(CAL_START.year, CAL_END.year))
MISSING = frozenset(("", "unknown", "nan", "null", "none", "na"))
MISSING_ID = MISSING | {"n/a"}
UNKNOWN_CATEGORIES = (
    "physically_eligible_valid_preferred",
    "physically_ineligible_valid_preferred",
    "invalid_or_missing_preferred",
    "invalid_or_missing_calendar",
    "invalid_or_missing_identity",
)


def _int(s):
    n = as_decimal(s)
    need(n == n.to_integral_value(), "nonintegral calendar component")
    return int(n)


def _year(row):
    year = _int(row["year"])
    need(1 <= year <= 9999, "invalid calendar year")
    return year


def _calendar(row, year):
    d = date(year, _int(row["month"]), _int(row["day"]))
    need(CAL_START <= d < CAL_END, "calibration calendar mismatch")
    h, m, s = _int(row["hour"]), _int(row["min"]), as_decimal(row["sec"])
    need(0 <= h < 24 and 0 <= m < 60 and 0 <= s < 60, "invalid calibration UTC time")
    return d


def _identity(value):
    ident = value.strip()
    need(ident.lower() not in MISSING_ID, "empty preferred event ID")
    return ident


def _key(row, active_cells):
    return event_key(row["lon_GN"], row["lat_GN"], row["depth_GN"], row["mag_GN"], active_cells)


FIELD_ERRORS = (DecimalException, ValueError, OverflowError, TypeError)


def _unknown_category(row, y, active_cells):
    """Mutually exclusive row partition; no preferred-field imputation."""
    try:
        _calendar(row, y)
    except FIELD_ERRORS:
        return "invalid_or_missing_calendar", None
    try:
        ident = _identity(row["id"])
    except FIELD_ERRORS:
        return "invalid_or_missing_identity", None
    try:
        key = _key(row, active_cells)
    except FIELD_ERRORS:
        return "invalid_or_missing_preferred", None
    if key is None:
        return "physically_ineligible_valid_preferred", None
    return "physically_eligible_valid_preferred", ident


def calibration_count(path, active_cells):
    """Return confirmed-event count, eligible/coverage year counts and diagnostics.

    Confirmed earthquake fields are strictly checked before geographic cuts.
    Confirmed eligible IDs must be unique. Missing/unknown types are excluded
    as unconfirmed and classified under an explicit priority:
      uncertain year (archive scope) > outside calibration year > invalid UTC
      calendar > invalid identity > incomplete/invalid preferred coordinates,
      depth or magnitude > exact physical support membership.
    Unknown-type eligibility is only a row-based sensitivity scenario, not a
    bound on true earthquake rates, and is never used for the primary count.
    """
    by_year = Counter()
    coverage = Counter()
    seen = set()
    diagnostics = {y: Counter({key: 0 for key in UNKNOWN_CATEGORIES}) for y in YEARS}
    missing_year = 0
    outside_year = 0
    unknown_eligible_ids = Counter()
    with Path(path).open(newline="", encoding="utf-8-sig") as f:
        r = csv.DictReader(f)
        need(r.fieldnames is not None and len(r.fieldnames) == len(set(r.fieldnames))
             and set(ROLLINS_COLUMNS) <= set(r.fieldnames), "preferred calibration schema")
        for row in r:
            need(None not in row and all(row[k] is not None for k in ROLLINS_COLUMNS),
                 "short or oversized CSV row")
            typ = row["eventtype"].strip().lower()
            if typ in MISSING:
                try:
                    y = _year(row)
                except FIELD_ERRORS:
                    missing_year += 1
                    continue
                if y not in YEARS:
                    outside_year += 1
                    continue
                category, ident = _unknown_category(row, y, active_cells)
                diagnostics[y][category] += 1
                if ident is not None:
                    unknown_eligible_ids[ident] += 1
                continue
            if typ != "earthquake":
                continue
            # All confirmed-earthquake fields within calibration must resolve.
            y = _year(row)
            if y not in YEARS:
                continue
            _calendar(row, y)
            coverage[y] += 1
            key = _key(row, active_cells)
            if key is not None:
                ident = _identity(row["id"])
                need(ident not in seen, "duplicate eligible preferred ID")
                seen.add(ident)
                by_year[y] += 1
    need(set(by_year) == set(coverage) == set(YEARS), "missing eligible calibration year")
    n = sum(by_year.values())
    category_totals = {k: sum(d[k] for d in diagnostics.values()) for k in UNKNOWN_CATEGORIES}
    plausible = category_totals["physically_eligible_valid_preferred"]
    need(plausible == sum(unknown_eligible_ids.values()), "unconfirmed inventory mismatch")
    unresolved = sum(category_totals[k] for k in (
        "invalid_or_missing_preferred", "invalid_or_missing_calendar", "invalid_or_missing_identity"
    ))
    extra = plausible + unresolved + missing_year
    report = {
        "unknown_or_missing_type_by_year": {str(y): dict(diagnostics[y]) for y in YEARS},
        "unknown_or_missing_type_category_totals": category_totals,
        "unknown_or_missing_type_rows_in_calibration_years": sum(category_totals.values()),
        "unknown_or_missing_type_invalid_year_rows_archive_scope": missing_year,
        "unknown_or_missing_type_valid_year_outside_calibration_rows": outside_year,
        "unknown_physically_eligible_distinct_valid_ids": len(unknown_eligible_ids),
        "unknown_physically_eligible_repeated_id_excess_rows": plausible - len(unknown_eligible_ids),
        "unknown_physically_eligible_rows_shared_with_confirmed_eligible_id":
            sum(count for ident, count in unknown_eligible_ids.items() if ident in seen),
        "primary_confirmed_count": n,
        "valid_preferred_in_support_only_sensitivity_count": n + plausible,
        "hypothetical_extra_rows": extra,
        "row_addition_sensitivity_count": n + extra,
        "row_addition_sensitivity_is_true_earthquake_upper_bound": False,
        "unknown_type_rows_added_to_primary": 0,
        "raw_events_or_identifiers_emitted": False,
    }
    return (n, {str(y): by_year[y] for y in YEARS}, {str(y): coverage[y] for y in YEARS}, report)
