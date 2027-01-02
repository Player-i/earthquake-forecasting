"""Strict Global CMT NDK records for internal matched-cell scoring.

NDK format: https://www.ldeo.columbia.edu/~gcmt/projects/CMT/catalog/allorder.ndk_explained
Mw convention: https://www.globalcmt.org/CMTsearch.html
Use the reference origin calendar/time, but the centroid's geographic and depth
marks. Retain unrounded moment magnitude (scalar moment in dyne-cm).
The standard monthly files use final S- solutions; historical old O- solutions
are permitted only before an explicit final_since cutoff (e.g. the start of
a calibration window). Q- solutions are never permitted.
No individual target event is emitted to logs or aggregate result files.
An exact reference time ending in seconds 60 or 60.0 is represented as the start of
the next minute only if that minute is on the nominal reference calendar day.
This convention is deliberately restricted to day-indexed evaluation; no
resolution of the ambiguous physical second or leap-second label is claimed.
"""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
import gzip
import math
from pathlib import Path
import re
from typing import Iterator, NamedTuple


class Event(NamedTuple):
    event_id: str
    origin: datetime
    lon: float
    lat: float
    depth: float
    mw: float


def _need(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _finite(s: str) -> float:
    try:
        x = float(s)
    except (ValueError, OverflowError):
        raise ValueError("invalid numeric field") from None
    _need(math.isfinite(x), "nonfinite numeric field")
    return x


def _cutoff(value: date | datetime | None) -> datetime | None:
    if isinstance(value, datetime):
        _need(value.tzinfo is not None and value.utcoffset() is not None,
              "final_since must be timezone-aware")
        return value.astimezone(timezone.utc)
    if isinstance(value, date):
        return datetime(value.year, value.month, value.day, tzinfo=timezone.utc)
    _need(value is None, "invalid final_since")
    return None


def _calendar_date(first: str) -> date:
    ds = first[5:15]
    _need(bool(re.fullmatch(r"[0-9]{4}/[0-9]{2}/[0-9]{2}", ds)),
          "invalid reference calendar date layout")
    try:
        return date.fromisoformat(ds.replace("/", "-"))
    except ValueError:
        raise ValueError("invalid reference calendar date") from None


def _date_limit(value: date | None) -> date | None:
    _need(value is None or (isinstance(value, date) and not isinstance(value, datetime)),
          "calendar limits must be date objects")
    return value


def _parse(lines: list[str], final_since: datetime | None) -> Event:
    # Five fixed-width records, not an inferred whitespace layout.
    _need(len(lines) == 5 and all(len(line) == 80 for line in lines),
          "record is not five 80-character lines")
    l1, l2, l3, l4, l5 = lines
    ds, ts = l1[5:15], l1[16:26]
    _need(bool(re.fullmatch(r"[0-9]{4}/[0-9]{2}/[0-9]{2}", ds))
          and bool(re.fullmatch(r"[0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]+)?", ts.strip())),
          "invalid reference UTC date or time layout")
    try:
        # NDK PDE time is a fixed decimal seconds field. Accept only an
        # exact displayed 60 or 60.0, never an over-range fraction or clock field.
        # This does not alter the nominal UTC calendar-day reporting cell.
        clock = ts.strip()
        if re.fullmatch(r"[0-9]{2}:[0-9]{2}:60(?:\.0+)?", clock):
            before = datetime.fromisoformat(ds.replace("/", "-") + "T" +
                                           clock[:6] + "59+00:00")
            origin = before + timedelta(seconds=1)
            if origin.date() != before.date():
                raise ValueError("rounded second crosses nominal date")
        else:
            origin = datetime.fromisoformat(ds.replace("/", "-") + "T" + clock
                                            + "+00:00")
    except (ValueError, OverflowError):
        # Reject cross-day clocks or other invalid fields without raw values.
        raise ValueError("invalid reference UTC time or seconds=60 crossing day") from None
    eid = l2[:16].strip()
    _need(bool(re.fullmatch(r"[A-Z](?:[0-9]{6}[A-Za-z]|[0-9]{12}[A-Za-z])", eid)),
          "invalid CMT event identifier")
    _need(l3[:9] == "CENTROID:", "invalid centroid marker")
    fields = l3[:58].split()
    _need(len(fields) == 9 and fields[0] == "CENTROID:",
          "invalid centroid fields")
    delta, deltaerr, lat, laterr, lon, lonerr, depth, deptherr = map(_finite, fields[1:])
    _need(all(x >= 0 for x in (deltaerr, laterr, lonerr, deptherr)),
          "negative centroid standard error")
    _need(-90 <= lat <= 90 and -180 <= lon <= 180 and 0 <= depth <= 1000,
          "invalid centroid location/depth")
    _need(l3[59:63].strip() in {"FREE", "FIX", "BDY"}, "invalid centroid depth type")
    version = l3[64:80].strip()
    standard = version.startswith("S-") and len(version) > 2
    old = version.startswith("O-") and len(version) > 2
    _need(standard or (old and final_since is not None and origin < final_since),
          "nonfinal or inadmissible historical CMT solution")
    try:
        exponent = int(l4[:2])
    except ValueError:
        raise ValueError("invalid scalar moment exponent") from None
    # Validate tensor row and principal-axis record shape too, rather than
    # accidentally interpreting a shifted record as a scalar moment.
    tensor = l4[2:].split()
    _need(len(tensor) == 12, "invalid tensor component fields")
    for item in tensor:
        _finite(item)
    _need(bool(l5[:3].strip()), "missing moment tensor version")
    axes = l5[3:48].split()
    _need(len(axes) == 9, "invalid principal-axis fields")
    for item in axes:
        _finite(item)
    mantissa = _finite(l5[49:56])
    _need(mantissa > 0, "nonpositive scalar moment")
    mw = (2.0 / 3.0) * (math.log10(mantissa) + exponent - 16.1)
    _need(math.isfinite(mw) and 0 < mw <= 10, "invalid moment magnitude")
    return Event(eid, origin, lon, lat, depth, mw)


def read_ndk(path: str | Path, *, final_since: date | datetime | None = None,
             start: date | None = None, end: date | None = None,
             source_start: date | None = None,
             source_end: date | None = None,
             clock_audit: dict | None = None) -> Iterator[Event]:
    """Yield strictly validated records; reject duplicate IDs within one file.

    final_since must be an explicit UTC-aware datetime or date if old O-
    solutions should be accepted only before that date. All assessment files
    use default strict S- mode. Callers must also verify unique IDs across
    files. UTC calendar belongs to the reference origin, never the centroid
    time shift. Accept plain text or a .gz snapshot, never untrusted pickles.

    Optional [start, end) reference-date selection reads only the fixed L1
    date from out-of-scope records (plus fixed five-line grouping), never
    their marks, IDs, solution or time of day. All selected records are
    strictly parsed. Independently optional [source_start, source_end)
    requires *every* record's reference date inside the source's declared
    calendar bounds, even if outside the selected sample. Use this to reject,
    not ignore, out-of-month assessment rows or a bulk archive with later data.
    All calendar limits are datetime.date values, not times.
    """
    cutoff = _cutoff(final_since)
    start, end, source_start, source_end = map(
        _date_limit, (start, end, source_start, source_end))
    _need(start is None or end is None or start < end, "empty calendar selection")
    _need(source_start is None or source_end is None or source_start < source_end,
          "empty source calendar bounds")
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    seen: set[str] = set()
    with opener(path, "rt", encoding="ascii", errors="strict", newline=None) as f:
        block: list[str] = []
        record_index = 0
        for line in f:
            block.append(line.rstrip("\r\n"))
            if len(block) == 5:
                record_index += 1
                try:
                    day = _calendar_date(block[0])
                    _need((source_start is None or day >= source_start)
                          and (source_end is None or day < source_end),
                          "reference date outside declared source bounds")
                    if (start is not None and day < start) or (end is not None and day >= end):
                        # No fields beyond reference date inspected outside
                        # requested selection, even if legacy records differ.
                        block = []
                        continue
                    event = _parse(block, cutoff)
                    _need(event.origin.date() == day, "reference date mismatch")
                    _need(event.event_id not in seen, "duplicate CMT event ID")
                except ValueError as e:
                    # Never include the raw record, ID, or individual marks.
                    raise ValueError(f"NDK record {record_index}: {e}") from None
                seen.add(event.event_id)
                if clock_audit is not None and re.fullmatch(r"[0-9]{2}:[0-9]{2}:60(?:\.0+)?", block[0][16:26].strip()):
                    clock_audit["same_day_carries"] = clock_audit.get("same_day_carries", 0) + 1
                yield event
                block = []
        _need(not block, "truncated NDK record at EOF")
        _need(record_index > 0, "empty NDK file")
