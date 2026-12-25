"""QuakeML linkage/recount for V5.71. Pure parser; never fetches data.

Only aggregate results leave this function. A class of zero means no
qualifying positive report, not a demonstrated absence of earthquakes.
"""

from collections import Counter
from datetime import datetime, timezone
import math
import xml.etree.ElementTree as ET


EXCLUDED_AGENCIES = frozenset({"NEIC", "US", "USGS", "ISC"})
UNKNOWN_TYPES = frozenset({"", "not reported", "unknown"})
EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


def magnitude_class(magnitude):
    """Native magnitude; archived reporting bins, not a conversion."""
    if not math.isfinite(magnitude):
        raise ValueError("nonfinite magnitude")
    return int(magnitude >= 2.95) + int(magnitude >= 3.95)


def _local(element):
    return element.tag.rsplit("}", 1)[-1]


def _children(node, name):
    if node is None:
        return []
    return [c for c in node if _local(c) == name]


def _child(node, name):
    children = _children(node, name)
    if len(children) > 1:
        raise ValueError(f"ambiguous QuakeML field: {name}")
    return children[0] if children else None


def _text(node, *names):
    for name in names:
        node = _child(node, name)
    return (node.text or "").strip() if node is not None else ""


def _number(node, name):
    try:
        x = float(_text(node, name, "value"))
    except (ValueError, OverflowError):
        return None
    return x if math.isfinite(x) else None


def _time_ms(origin):
    raw = _text(origin, "time", "value")
    if "T" not in raw:
        return None
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        # ISC documents UTC for unqualified timestamps.
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        delta = dt - EPOCH
        # This preserves sub-millisecond comparison precision near endpoints.
        return (delta.days * 86400 + delta.seconds) * 1000 + delta.microseconds / 1000
    except (ValueError, OverflowError):
        return None


def _origin(element):
    """Finite valid coordinates, QuakeML depth in metres (convert to km)."""
    t = _time_ms(element)
    lat, lon, depth = (_number(element, name) for name in ("latitude", "longitude", "depth"))
    if any(x is None for x in (t, lat, lon, depth)):
        return None
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        return None
    return t, lat, lon, depth / 1000


def _inside(origin, geometry, t0, t1):
    t, lat, lon, depth = origin
    c_lat, c_lon, radius, low_depth, high_depth = geometry
    if not (t0 <= t < t1 and low_depth <= depth <= high_depth):
        return False
    a, b = math.radians(lat), math.radians(c_lat)
    dl = math.radians(lon - c_lon)
    h = math.sin((a - b) / 2) ** 2 + math.cos(a) * math.cos(b) * math.sin(dl / 2) ** 2
    angular = 2 * math.asin(math.sqrt(min(1.0, max(0.0, h))))
    return math.degrees(angular) * 111.12 <= radius


def _indexed(nodes):
    """QuakeML public IDs are required and must be unique within the list."""
    out = {}
    for node in nodes:
        key = (node.get("publicID") or "").strip()
        if not key or key in out:
            raise ValueError("missing or duplicate QuakeML publicID")
        out[key] = node
    return out


def _agency(node):
    return _text(node, "creationInfo", "agencyID").upper()


def parse(raw, circle, t0, t1):
    """Strict, aggregate-only QuakeML parser for an original release cell.

    circle = latitude, longitude, radius_km, min_depth_km, max_depth_km.
    t0 and t1 are epoch milliseconds; the time interval is half-open.
    all_class: max on valid identical-agency origin-linked magnitudes.
    alternate_class and other_class: max on the same pairs excluding
      NEIC, US, USGS, ISC. preferred_class is independently computed.
    `n_*_linked` counts events with at least one finite, linked solution
    irrespective of cell. `n_*_in_cell` counts events with such a solution
    in the original cell (irrespective of magnitude threshold).
    agency/magnitude statistics refer to positive, compatible solutions
    (not necessarily distinct events). Missing, invalid or ambiguous
    individual associations cannot assert a positive report.
    """
    g = tuple(map(float, circle))
    if (len(g) != 5 or not all(math.isfinite(x) for x in g) or
            not -90 <= g[0] <= 90 or not -180 <= g[1] <= 180 or
            not 0 < g[2] <= 180 * 111.12 or g[3] > g[4] or
            not math.isfinite(t0) or not math.isfinite(t1) or t1 <= t0):
        raise ValueError("invalid circle or time interval")
    try:
        root = ET.fromstring(raw)
    except ET.ParseError as exc:
        raise ValueError("invalid QuakeML") from exc
    if _local(root) != "quakeml":
        raise ValueError("unexpected document root")
    ep = _child(root, "eventParameters")
    if ep is None:
        raise ValueError("missing eventParameters")
    events = _indexed(_children(ep, "event"))
    counts = dict.fromkeys((
        "n_events", "n_unknown_events", "n_excluded_events",
        "n_preferred_linked", "n_preferred_in_cell", "n_all_linked", "n_all_in_cell",
        "n_other_linked", "n_other_in_cell", "n_unresolved_preferred",
        "n_unresolved_magnitude_links", "n_invalid_origins", "n_invalid_magnitudes",
        "preferred_class", "all_class", "other_class",
    ), 0)
    counts["n_events"] = len(events)
    agencies, magtypes, agency_types = Counter(), Counter(), set()
    # Accept a document only when its event IDs are unique. Associations
    # are resolved locally within each event; no cross-event linking.
    for event in events.values():
        typ = _text(event, "type").lower()
        if typ in UNKNOWN_TYPES:
            counts["n_unknown_events"] += 1
        elif typ != "earthquake":
            counts["n_excluded_events"] += 1
            continue
        origins = _indexed(_children(event, "origin"))
        magnitudes = _indexed(_children(event, "magnitude"))
        positions = {key: _origin(val) for key, val in origins.items()}
        values = {key: _number(val, "mag") for key, val in magnitudes.items()}
        counts["n_invalid_origins"] += sum(x is None for x in positions.values())
        counts["n_invalid_magnitudes"] += sum(x is None for x in values.values())
        poi = _text(event, "preferredOriginID")
        pmi = _text(event, "preferredMagnitudeID")
        if (poi in origins and pmi in magnitudes and
                _text(magnitudes[pmi], "originID") == poi and
                positions[poi] is not None and values[pmi] is not None):
            counts["n_preferred_linked"] += 1
            if _inside(positions[poi], g, t0, t1):
                counts["n_preferred_in_cell"] += 1
                counts["preferred_class"] = max(counts["preferred_class"], magnitude_class(values[pmi]))
        else:
            counts["n_unresolved_preferred"] += 1
        all_linked = all_inside = other_linked = other_inside = False
        for mid, mag in magnitudes.items():
            oid = _text(mag, "originID")
            ag = _agency(mag)
            if (oid not in origins or not ag or ag != _agency(origins[oid]) or
                    positions[oid] is None or values[mid] is None):
                counts["n_unresolved_magnitude_links"] += 1
                continue
            other = ag not in EXCLUDED_AGENCIES
            all_linked = True
            other_linked |= other
            if not _inside(positions[oid], g, t0, t1):
                continue
            all_inside = True
            other_inside |= other
            cl = magnitude_class(values[mid])
            counts["all_class"] = max(counts["all_class"], cl)
            if other:
                counts["other_class"] = max(counts["other_class"], cl)
            if cl > 0:
                mt = _text(mag, "type") or "UNKNOWN"
                agencies[ag] += 1
                magtypes[mt] += 1
                agency_types.add((ag, mt))
        counts["n_all_linked"] += int(all_linked)
        counts["n_all_in_cell"] += int(all_inside)
        counts["n_other_linked"] += int(other_linked)
        counts["n_other_in_cell"] += int(other_inside)
    counts.update(unknown_types=counts["n_unknown_events"],
                  alternate_class=counts["other_class"],
                  agency_types=sorted(agency_types), agency_counts=dict(agencies),
                  magtype_counts=dict(magtypes))
    return counts
