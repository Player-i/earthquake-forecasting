"""Independent preferred-report membership and conditional-mark check.

Pure library to be called *only after* a frozen protocol, source/forecast
ledger, and target-receipt gate have been committed and replayed by the
primary runner. No acquisition, CLI, source values, or raw row output here.
"""
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal, ROUND_FLOOR, localcontext
import math
import random
import re
import xml.etree.ElementTree as ET

START = date(2026, 7, 1)
END = date(2026, 11, 1)
NDAYS = (END - START).days
D = Decimal
SEED = 596
NBOOT = 10_000
ROW_LIMIT = 20_000
ID_FORMAT = re.compile(r"[0-9]{4}p[0-9]{6}\Z")


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def decimal(value):
    try:
        number = D(str(value))
    except (ArithmeticError, ValueError):
        raise ValueError("invalid numeric preferred-event field") from None
    require(number.is_finite(), "nonfinite preferred-event field")
    return number


def utc_time(value):
    value = value.strip()
    # Only membership by UTC day is gated; submicrosecond display
    # differences do not affect date.
    try:
        t = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        raise ValueError("invalid preferred UTC time") from None
    require("T" in value or " " in value, "timestamp lacks time of day")
    if t.tzinfo is None:
        # GeoNet's documented preferred origin time is UTC.
        t = t.replace(tzinfo=timezone.utc)
    require(t.utcoffset() == timedelta(0), "non-UTC preferred origin")
    return t.astimezone(timezone.utc)


def event_id(value, resource_uri=False):
    value = value.strip()
    if resource_uri:
        # GeoNet's modern public ID is YYYYpCCCCCC. Resource wrappers
        # can use path or query-value suffixes; do not strip arbitrary
        # leading or trailing characters from the normalized token.
        value = value.rsplit("/", 1)[-1].rsplit("=", 1)[-1]
    require(ID_FORMAT.fullmatch(value) is not None, "invalid modern GeoNet event ID")
    return value


def event_type(value):
    result = (value or "").strip().lower()
    require(result not in ("", "unknown", "nan", "null", "none", "na"), "missing/unknown preferred event type")
    return result


def magnitude_type(value):
    val = (value or "").strip()
    return val or "unknown"


@dataclass(frozen=True)
class Report:
    ident: str
    time: datetime
    longitude: Decimal
    latitude: Decimal
    depth_km: Decimal
    magnitude: Decimal
    eventtype: str
    magtype: str

    def __post_init__(self):
        require(-180 <= self.longitude <= 360 and -90 <= self.latitude <= 90,
                "preferred report coordinate outside domain")


def parse_wfs(path):
    required = {"publicid", "origintime", "longitude", "latitude", "depth", "magnitude",
                "eventtype"}
    reports = []
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        require(reader.fieldnames is not None and required <= set(reader.fieldnames) and
                len(reader.fieldnames) == len(set(reader.fieldnames)), "invalid WFS schema")
        for row in reader:
            require(None not in row and all(row[k] is not None for k in required), "invalid WFS row schema")
            reports.append(Report(event_id(row["publicid"]), utc_time(row["origintime"]),
                                  decimal(row["longitude"]), decimal(row["latitude"]),
                                  decimal(row["depth"]), decimal(row["magnitude"]),
                                  event_type(row["eventtype"]), magnitude_type(row.get("magnitudetype"))))
            require(len(reports) < ROW_LIMIT, "WFS row cap reached")
    return reports


def _ltag(element):
    return element.tag.rsplit("}", 1)[-1]


def _child(parent, label, optional=False):
    children = [node for node in parent if _ltag(node) == label]
    require(len(children) == 1 or optional and len(children) == 0,
            "unexpected multiplicity in QuakeML field " + label)
    return children[0] if children else None


def _text(parent, label, optional=False):
    child = _child(parent, label, optional)
    if child is None:
        return None
    require(child.text is not None, "empty QuakeML field " + label)
    return child.text


def _value(parent, label):
    return _text(_child(parent, label), "value")


def _preferred(event, label, preference):
    ref = _text(event, preference)
    choices = [node for node in event if _ltag(node) == label and node.get("publicID") == ref]
    require(len(choices) == 1, "ambiguous preferred QuakeML resource")
    return choices[0]


def parse_fdsn(path):
    root = ET.parse(path).getroot()
    require(_ltag(root) == "quakeml", "not QuakeML")
    event_parameters = _child(root, "eventParameters")
    reports = []
    for event in event_parameters:
        if _ltag(event) != "event":
            continue
        origin = _preferred(event, "origin", "preferredOriginID")
        magnitude = _preferred(event, "magnitude", "preferredMagnitudeID")
        require(event.get("publicID") is not None, "QuakeML event lacks public ID")
        reports.append(Report(event_id(event.get("publicID"), True), utc_time(_value(origin, "time")),
                              decimal(_value(origin, "longitude")), decimal(_value(origin, "latitude")),
                              decimal(_value(origin, "depth")) / D(1000), decimal(_value(magnitude, "mag")),
                              event_type(_text(event, "type", True)), magnitude_type(_text(magnitude, "type", True))))
        require(len(reports) < ROW_LIMIT, "FDSN row cap reached")
    return reports


def report_bin(row, cells):
    """Independent exact integer lower-corner bin calculation, not V596 code."""
    if not START <= row.time.date() < END or not D(0) <= row.depth_km < D(40) or row.magnitude < D("4.95"):
        return None
    x = int((row.longitude * 10).to_integral_value(rounding=ROUND_FLOOR)) % 3600
    y = int((row.latitude * 10).to_integral_value(rounding=ROUND_FLOOR))
    if (x, y) not in cells:
        return None
    m = min(40, int(((row.magnitude - D("4.95")) * 10).to_integral_value(rounding=ROUND_FLOOR)))
    return x, y, m


def _inventory(rows, cells):
    found = {}
    seen = set()
    excluded_type = 0
    for row in rows:
        require(row.ident not in seen, "duplicate preferred-report identity")
        seen.add(row.ident)
        require(row.eventtype not in ("", "unknown", "nan", "null", "none", "na"), "missing/unknown preferred event type")
        key = report_bin(row, cells)
        if key is not None:
            if row.eventtype == "earthquake":
                found[row.ident] = (row, key)
            else:
                excluded_type += 1
    return found, excluded_type


def reconcile(wfs, fdsn, cells):
    """Require exact selected ID, UTC day and native-bin agreement.

    This is the V5100 frozen eligibility rule. Compare full preferred
    origin/depth/magnitude/magnitude-type and coordinates for selected IDs
    as aggregate diagnostics, not as additional target selection. GeoNet
    WFS and FDSN are different encodings of the same agency's data and may
    render the preferred origin/magnitude with different precision.
    """
    left, w_excl = _inventory(wfs, cells)
    right, f_excl = _inventory(fdsn, cells)
    require(left.keys() == right.keys(), "WFS/FDSN selected earthquake ID inventory mismatch")
    days = [Counter() for _ in range(NDAYS)]
    differences = Counter({k: 0 for k in ("origin_time", "depth_km", "magnitude", "magnitude_type", "latitude", "longitude")})
    for ident, (a, ka) in left.items():
        b, kb = right[ident]
        require(ka == kb, "WFS/FDSN native bin mismatch")
        require(a.time.date() == b.time.date(), "WFS/FDSN preferred UTC day mismatch")
        differences["origin_time"] += a.time != b.time
        differences["depth_km"] += a.depth_km != b.depth_km
        differences["magnitude"] += a.magnitude != b.magnitude
        differences["magnitude_type"] += a.magtype != b.magtype
        differences["latitude"] += a.latitude != b.latitude
        differences["longitude"] += (a.longitude - b.longitude) % D(360) != 0
        days[(a.time.date() - START).days][ka] += 1
    return days, {"non_earthquake_physically_eligible_WFS_excluded": w_excl,
                  "non_earthquake_physically_eligible_FDSN_excluded": f_excl,
                  "earthquake_reports": sum(sum(x.values()) for x in days),
                  "full_field_representation_differences": dict(differences),
                  "selected_identity_day_native_bin_concordance": True,
                  "target_records_emitted": False}


def independent_membership(wfs_path, fdsn_path, cells):
    return reconcile(parse_wfs(wfs_path), parse_fdsn(fdsn_path), cells)


def _probabilities(rates, wanted):
    """Normalize full native support; retain observed bin and cell masses."""
    bins, spatial = {}, defaultdict(Decimal)
    cells = {k[:2] for k in wanted}
    total = D(0)
    for key, value in rates.items():
        v = decimal(value)
        require(v >= 0, "negative forecast rate")
        total += v
        if key in wanted:
            bins[key] = v
        if key[:2] in cells:
            spatial[key[:2]] += v
    require(total > 0 and bins.keys() == wanted, "incomplete forecast support")
    require(all(v > 0 for v in bins.values()), "target outside positive common support")
    return {k: r / total for k, r in bins.items()}, {k: r / total for k, r in spatial.items()}


def _logfact(n):
    return D(math.factorial(n)).ln()


def _conditional_scores(shape, rows):
    p, s = shape
    result = []
    for c in rows:
        n = sum(c.values())
        counts = Counter()
        for k, v in c.items():
            counts[k[:2]] += v
        coef = _logfact(n)
        marks = coef + sum((v * p[k].ln() - _logfact(v) for k, v in c.items()), D(0))
        spatial = coef + sum((v * s[k].ln() - _logfact(v) for k, v in counts.items()), D(0))
        # Conditional space-magnitude multinomial; no Poisson rate invented.
        result.append((marks, spatial, marks - spatial))
    return result


def _gain(delta, n):
    return math.exp(float(delta / n)) if n else None


def _percentiles(xs):
    if not xs:
        return None
    xs.sort()
    i = len(xs)-1
    return [xs[i//40], xs[(39*i+39)//40]]


def _compare(mix, base, days, p, q):
    rows = []
    for m, b, day in zip(mix, base, days, strict=True):
        n = sum(day.values())
        # This direct mark ratio verifies the subtraction of full
        # conditional multinomial log probabilities and both factorials.
        direct = sum((v * (p[0][k]/q[0][k]).ln() for k, v in day.items()), D(0))
        require(abs(m[0]-b[0]-direct) < D("1e-34"), "conditional mark contrast algebra mismatch")
        rows.append((n, direct, m[1]-b[1], m[2]-b[2]))
    total = tuple(sum(row[j] for row in rows) for j in range(4))
    n, marks, spatial, magnitude = total
    require(abs(marks-spatial-magnitude) < D("1e-34"), "mark decomposition mismatch")
    blocks = []
    for i in range(0, len(rows), 7):
        block = rows[i:i+7]
        blocks.append((len(block), sum(r[0] for r in block), sum((r[1] for r in block), D(0))))
    require([k for k, _, _ in blocks] == [7]*17+[4], "fixed block geometry mismatch")
    rand = random.Random(SEED)
    gains, perday, zero = [], [], 0
    for _ in range(NBOOT):
        sampled = [blocks[rand.randrange(len(blocks))] for _ in blocks]
        n_days, nn, delta = (sum(item[i] for item in sampled) for i in range(3))
        perday.append(_gain(delta, n_days))
        if nn:
            gains.append(_gain(delta, nn))
        else:
            zero += 1
    loo = [_gain(marks-delta, n-nn) for _, nn, delta in blocks if n > nn]
    return {
        "reports": n, "conditional_mark_delta_nats": float(marks),
        "conditional_spatial_delta_nats": float(spatial), "conditional_magnitude_delta_nats": float(magnitude),
        "common_count_delta_nats": 0.0,
        "active_day_delta_nats": float(sum((r[1] for r in rows if r[0]), D(0))),
        "quiet_day_delta_nats": float(sum((r[1] for r in rows if not r[0]), D(0))),
        "per_report_gain": _gain(marks, n), "per_report_paired_95": _percentiles(gains),
        "per_day_gain": _gain(marks, NDAYS), "per_day_paired_95": _percentiles(perday),
        "zero_report_draws": zero, "weekly_blocks": len(blocks),
        "leave_one_week_out_per_report": [min(loo), max(loo)] if loo else None,
    }


def _calculate(ppe, sup, days, ncal=None):
    """Scoring-independent check of the conditional allocation contrast.

    For any identical positive daily Poisson exposure, the full integrated
    joint log likelihood difference equals this conditional mark difference.
    This identity does not identify an absolute joint likelihood or count
    calibration. No candidate weights, issue times or rates are adapted.
    """
    require(ppe.keys() == sup.keys() and len(days) == NDAYS, "matched full support and period required")
    require(all(type(v) is int and v > 0 for d in days for v in d.values()), "invalid observed bin count")
    wanted = {k for d in days for k in d}
    with localcontext() as ctx:
        ctx.prec = 50
        shapes = {"PPE": _probabilities(ppe, wanted), "SUP": _probabilities(sup, wanted)}
        shapes["mixture"] = tuple({k: (x[k]+y[k])/2 for k in x} for x, y in zip(shapes["PPE"], shapes["SUP"]))
        cond = {arm: _conditional_scores(shape, days) for arm, shape in shapes.items()}
        diagnostic = {
            "status": "conditional_check_complete", "score_semantics": "space_magnitude_multinomial_given_daily_count",
            "absolute_joint_poisson_score_computed": False, "rate_calibration_computed": False,
            "matched_common_rate_cancellation": True, "assessment_days": NDAYS,
            "conditional_scores_nats": {arm: {key: float(sum((r[i] for r in rr), D(0)))
                                               for i, key in enumerate(("marks", "spatial", "conditional_magnitude"))}
                                        for arm, rr in cond.items()},
            "mixture_vs": {b: _compare(cond["mixture"], cond[b], days, shapes["mixture"], shapes[b]) for b in ("PPE", "SUP")},
        }

        if ncal is None:
            return diagnostic
        require(type(ncal) is int and ncal > 0, "nonpositive calibration count")
        calibration_days = (date(2022, 1, 1)-date(2014, 1, 1)).days
        lam = D(ncal)/calibration_days
        count_log = sum((-lam + sum(day.values())*lam.ln() - _logfact(sum(day.values())) for day in days), D(0))
        absolute = {}
        for arm, rr in cond.items():
            j, sp, mag = (sum((r[i] for r in rr), D(0)) for i in range(3))
            absolute[arm] = {"joint": float(j + count_log), "count": float(count_log),
                             "spatial": float(sp + count_log), "conditional_magnitude": float(mag)}
        aliases = {"conditional_mark_delta_nats": "joint_delta_nats",
                   "conditional_spatial_delta_nats": "spatial_delta_nats",
                   "common_count_delta_nats": "count_delta_nats"}
        comparisons = {base: {aliases.get(k, k): val for k, val in result.items()}
                       for base, result in diagnostic["mixture_vs"].items()}
        good = lambda r: r["reports"] > 0 and r["per_report_gain"] > 1 and r["per_report_paired_95"][0] > 1 and r["active_day_delta_nats"] > 0
        return {"calibration_reports": ncal, "calibration_days": calibration_days,
                "assessment_days": NDAYS, "active_days": sum(bool(r) for r in days),
                "reports": sum(sum(r.values()) for r in days), "expected_count_all_arms": float(lam*NDAYS),
                "absolute_scores": absolute, "mixture_vs": comparisons,
                "advancement_gate": all(good(r) for r in comparisons.values()),
                "diagnostic_1_30_point_gate": all(r["reports"] > 0 and r["per_report_gain"] >= 1.30 for r in comparisons.values()),
                "diagnostic_1_30_gate": all(good(r) and r["per_report_paired_95"][0] >= 1.30 for r in comparisons.values())}


def conditional_check(ppe, sup, days):
    return _calculate(ppe, sup, days)


def independent_calculate(ppe, sup, days, ncal):
    """Independent full joint score via conditional allocation + count mass."""
    return _calculate(ppe, sup, days, ncal)


def _approximately(a, b):
    if a is None or b is None:
        return a is b
    if isinstance(a, list) or isinstance(b, list):
        return isinstance(a, list) and isinstance(b, list) and len(a) == len(b) and all(_approximately(x, y) for x, y in zip(a, b))
    return math.isclose(a, b, abs_tol=2e-9, rel_tol=2e-11)


def check_primary_contrasts(conditional, primary):
    """Verify every contrast and uncertainty leaf against V596-style output."""
    require(conditional["status"] == "conditional_check_complete", "conditional check not complete")
    require(primary["assessment_days"] == NDAYS, "primary period mismatch")
    mapping = {"conditional_mark_delta_nats": "joint_delta_nats",
               "conditional_spatial_delta_nats": "spatial_delta_nats",
               "common_count_delta_nats": "count_delta_nats"}
    for base, c in conditional["mixture_vs"].items():
        p = primary["mixture_vs"][base]
        require(c["reports"] == primary["reports"] == p["reports"], "matched report count differs")
        for key, value in c.items():
            primary_key = mapping.get(key, key)
            require(primary_key in p and _approximately(value, p[primary_key]),
                    "independent conditional/primary contrast mismatch: " + primary_key)
    return {"conditional_joint_contrasts_and_uncertainty_agree": True,
            "no_absolute_joint_or_count_calibration_claim": True, "target_records_emitted": False}


def compare(expected, primary, path="aggregate"):
    """Recursively check all full integrated-score aggregate output leaves."""
    if isinstance(expected, dict):
        require(isinstance(primary, dict) and expected.keys() == primary.keys(), path + " keys differ")
        for k, v in expected.items():
            compare(v, primary[k], path + "." + k)
    elif isinstance(expected, list):
        require(isinstance(primary, list) and len(expected) == len(primary), path + " lengths differ")
        for i, (x, y) in enumerate(zip(expected, primary)):
            compare(x, y, path + "." + str(i))
    elif isinstance(expected, (int, bool)) or expected is None:
        require(type(expected) is type(primary) and expected == primary, path + " exact value differs")
    elif isinstance(expected, float):
        require(type(primary) in (int, float) and _approximately(expected, primary), path + " numerical mismatch")
    else:
        require(expected == primary, path + " value differs")
