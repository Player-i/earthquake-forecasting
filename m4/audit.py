"""Run python -m m4.audit from the repository root after the frozen assessment.

Independently reproduce V5.30 point estimates from the paired export.
Bootstrap interval endpoints are outside the scope of this check.
"""
import csv
import math

MODELS = ("climbed", "corrected", "selected")
SIZES = {"history": (152, 47), "early": (85, 25), "recent": (67, 22), "late": (26, 10)}
EPS = 1e-6


def read(name):
    with open(f"results/m4/{name}.csv", newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        if not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise ValueError(f"Invalid header in {name}")
        return list(reader)


def by_id(name):
    rows = read(name)
    index = {row["id"]: row for row in rows}
    if len(index) != len(rows) or not all(index):
        raise ValueError(f"Duplicate or missing ID in {name}")
    return index


def forecast(row, model):
    p3, p4 = float(row[model + "3"]), float(row[model + "4"])
    if not 0 <= p4 <= p3 <= 1:
        raise ValueError(f"Invalid {model} forecast for {row['id']}")
    return p3, p4


def predictions(panel):
    frozen = by_id(panel + "_predictions")
    if any("y3" in row or "y4" in row for row in frozen.values()):
        raise ValueError(f"Verification columns in {panel} predictions")
    return frozen


def panels():
    paired = by_id("paired")
    autumn = by_id("autumn_issues")
    pending = predictions("autumn")
    if len(autumn) != 11 or set(pending) != set(autumn) or autumn.keys() & paired.keys():
        raise ValueError("Expected eleven unscored autumn releases")
    for i, row in pending.items():
        forecasts = {forecast(row, m) for m in MODELS}
        if float(autumn[i]["n3"]) == 0 and len(forecasts) != 1:
            raise ValueError(f"Changed inactive forecast for {i}")
    groups = {key: [] for key in SIZES}
    for panel, periods in (("history", ("early", "recent")), ("late", ("late",))):
        frozen = predictions(panel)
        if set(frozen) != {i for i, r in paired.items() if r["panel"] == panel}:
            raise ValueError(f"Changed release IDs in {panel}")
        for i, original in frozen.items():
            row = paired[i]
            if row["period"] not in periods:
                raise ValueError(f"Invalid period for {i}")
            row["n3"] = float(row["n3"])
            if not row["n3"].is_integer() or row["n3"] < 0:
                raise ValueError(f"Invalid issue count for {i}")
            if "n3" in original and float(original["n3"]) != row["n3"]:
                raise ValueError(f"Changed issue count for {i}")
            row["y3"], row["y4"] = float(row["y3"]), float(row["y4"])
            if (row["y3"], row["y4"]) not in ((0, 0), (1, 0), (1, 1)):
                raise ValueError(f"Invalid verification for {i}")
            for model in MODELS:
                p = forecast(row, model)
                if p != forecast(original, model):
                    raise ValueError(f"Changed {model} forecast for {i}")
                if not row["n3"] and p != forecast(row, "climbed"):
                    raise ValueError(f"Changed inactive forecast for {i}")
            if "usgs3" in original and forecast(row, "usgs") != forecast(original, "usgs"):
                raise ValueError(f"Changed USGS forecast for {i}")
            groups[panel].append(row)
            if panel == "history":
                groups[row["period"]].append(row)
    if len(paired) != len(groups["history"]) + len(groups["late"]):
        raise ValueError("Unexpected scored panel")
    return groups


def score(row, model, target):
    p3, p4 = forecast(row, model)
    if target == "joint":
        q = [max(EPS, p) for p in (1 - p3, p3 - p4, p4)]
        total = sum(q)
        q = [p / total for p in q]
        hit = int(row["y3"] + row["y4"])
        return math.log(q[hit]), sum((p - (i == hit)) ** 2 for i, p in enumerate(q))
    p, y = (p3, row["y3"]) if target == "M3" else (p4, row["y4"])
    p = min(1 - EPS, max(EPS, p))
    return (math.log(p) if y else math.log1p(-p)), (p - y) ** 2


def estimates(rows, model, target):
    n = len(rows)
    log, brier = zip(*(score(r, model, target) for r in rows))
    ref, usgs_brier = zip(*(score(r, "usgs", target) for r in rows))
    delta = math.fsum(a - b for a, b in zip(log, ref))
    return dict(n=n, hits3=sum(r["y3"] for r in rows), hits4=sum(r["y4"] for r in rows),
                gain=math.exp(delta / n), ceiling=math.exp(-math.fsum(ref) / n),
                brier=math.fsum(brier) / n, usgs_brier=math.fsum(usgs_brier) / n)


def audit():
    expected = {}
    for panel, rows in panels().items():
        active = [r for r in rows if r["n3"] >= 1]
        if (len(rows), len(active)) != SIZES[panel]:
            raise ValueError(f"Unexpected release or active count in {panel}")
        for stratum, subset in (("all", rows), ("active", active)):
            for model in MODELS:
                for target in ("joint", "M3", "M4"):
                    expected[model, panel, stratum, target] = estimates(subset, model, target)
    count = len(expected)
    for row in read("scores"):
        key = tuple(row[k] for k in ("model", "panel", "stratum", "target"))
        if key not in expected:
            raise ValueError(f"Unexpected or repeated score {key}")
        for field, value in expected.pop(key).items():
            if not math.isclose(float(row[field]), value, rel_tol=1e-12, abs_tol=1e-14):
                raise ValueError(f"{key} {field}: found {row[field]}, expected {value}")
    if expected:
        raise ValueError(f"Missing scores: {list(expected)}")
    print(f"Verified all {count} point estimates and 178 paired releases. Autumn excluded.")


if __name__ == "__main__":
    audit()
