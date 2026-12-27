"""Independently check the published weekly point scores with the standard library.

Run python -m oaf.check_scores after assessment. This checks the CSVs, including
coverage of every nonempty stratum. It does not reproduce the bootstrap.
"""
import csv
import math
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path


OUT = Path(__file__).resolve().parents[1] / "results" / "oaf"
PANELS = {"dev": (85, "2024-12", "2025-12"), "test": (67, "2026-01", "2026-10")}
MODELS = ("selected", "v3", "etas", "climbed", "v529", "single", "refined",
          "no_learning", "count_only")
DAY = 86_400_000
EPS = 1e-6


def read(path, keys=("id",)):
    rows = {}
    with path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        if not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise ValueError(f"{path}: missing or repeated column names")
        for row in reader:
            parts = tuple(row[field] for field in keys)
            key = parts[0] if len(parts) == 1 else parts
            if not all(parts) or key in rows or None in row or None in row.values():
                raise ValueError(f"{path}:{reader.line_num}: malformed or repeated {key}")
            rows[key] = row
    return rows


def integer(row, field):
    x = float(row[field])
    if not x.is_integer():
        raise ValueError(f"{row['id']}: invalid {field}")
    return int(x)


def close(name, actual, expected):
    if not math.isclose(float(actual), expected, rel_tol=1e-12, abs_tol=1e-12):
        raise ValueError(f"{name}: reported {actual}, independently computed {expected}")


def strata(r, y):
    main, end, made, update, index, start, stop = (
        integer(r, k) for k in ("ms_time", "cat_end", "creation_time", "update",
                                "index_time", "t0", "t1"))
    month = datetime.fromtimestamp(start // 1000, timezone.utc).strftime("%Y-%m")
    _, first, limit = PANELS[r["split"]]
    if not (first <= month < limit and main < end <= made <= update <= index < start
            and DAY <= made - main <= 7 * DAY and stop - start == 7 * DAY):
        raise ValueError(f"{r['id']}: invalid panel or chronology")
    close(r["id"] + " age", r["age"], (end - main) / DAY)
    close(r["id"] + " start", r["start"], (start - main) / DAY)
    close(r["id"] + " lead", r["lead"], (start - update) / 1000)
    counts = [integer(r, f"n{k}") for k in range(3, 8)]
    if counts != sorted(counts, reverse=True) or counts[-1] < 0:
        raise ValueError(f"{r['id']}: invalid nested issue counts")
    yield "all"
    yield "active" if counts[0] else "no_prior"
    if made - main == 2 * DAY:
        yield "lag48"
    if start - index >= 300_000:
        yield "lead300"
    yield "hit3" if y[0] else "quiet"
    if y[0]:
        yield "hit4" if y[1] else "hit3only"


def pair(row, prefix):
    p3, p4 = (float(row[prefix + m]) for m in "34")
    if not 0 <= p4 <= p3 <= 1:
        raise ValueError(f"{row['id']}: invalid nested {prefix} forecast")
    return p3, p4


def score(p, y, target):
    """Return probability of the realized outcome and its squared error."""
    if target == "joint":
        masses = [max(EPS, x) for x in (1 - p[0], p[0] - p[1], p[1])]
        total = math.fsum(masses)
        observed = sum(y)
        loss = math.fsum((x / total - (i == observed))**2 for i, x in enumerate(masses))
        return masses[observed] / total, loss
    i = 0 if target == "M3" else 1
    z = min(1 - EPS, max(EPS, p[i]))
    return (z if y[i] else 1 - z), (z - y[i])**2


def verify(key, row, cases):
    _, model, _, target = key
    n = len(cases)
    candidate, baseline, gains, losses, ref_losses = [], [], [], [], []
    for y, u, forecasts in cases:
        prob, loss = score(forecasts[model], y, target)
        ref, ref_loss = score(u, y, target)
        candidate.append(math.log(prob))
        baseline.append(math.log(ref))
        gains.append(math.log(prob / ref))
        losses.append(loss)
        ref_losses.append(ref_loss)
    delta = math.fsum(gains)
    reference = math.fsum(baseline) / n
    expected = dict(n=n, logscore=math.fsum(candidate) / n, usgs_logscore=reference,
                    nats=delta, gain=math.exp(delta / n), ceiling=math.exp(-reference),
                    brier=math.fsum(losses) / n, usgs_brier=math.fsum(ref_losses) / n)
    for i, m in enumerate("34"):
        expected["hits" + m] = sum(y[i] for y, _, _ in cases)
        expected["expected" + m] = math.fsum(f[model][i] for _, _, f in cases)
        expected["usgs" + m] = math.fsum(u[i] for _, u, _ in cases)
    for field, value in expected.items():
        close(f"{key} {field}", row[field], value)


def check(directory=OUT):
    issues = read(directory / "issues.csv")
    controls = read(directory / "controls.csv")
    labels = read(directory / "labels.csv")
    table = read(directory / "scores.csv", ("panel", "model", "stratum", "target"))
    if not issues.keys() == controls.keys() == labels.keys():
        raise ValueError("Unmatched issue, control or label IDs")
    if {r["split"] for r in issues.values()} != PANELS.keys():
        raise ValueError("Unexpected panel membership")
    starts = [integer(r, "t0") for r in issues.values()]
    if starts != sorted(starts):
        raise ValueError("Issues are out of chronological order")
    count = len(table)
    for panel, (size, _, _) in PANELS.items():
        forecasts = read(directory / f"predictions_{panel}.csv")
        ids = [k for k in issues if issues[k]["split"] == panel]
        if len(ids) != size or list(forecasts) != ids:
            raise ValueError(f"{panel}: incorrect size, IDs or prediction order")
        subsets = defaultdict(list)
        for k in ids:
            y = tuple(integer(labels[k], m) for m in ("y3", "y4"))
            if forecasts[k]["split"] != panel or not 0 <= y[1] <= y[0] <= 1:
                raise ValueError(f"{k}: invalid prediction panel or nested labels")
            u = pair(controls[k], "p")
            f = {model: pair(forecasts[k], model) for model in MODELS}
            f["v530_blend"] = tuple((a + b) / 2 for a, b in zip(u, f["v529"]))
            for name in strata(issues[k], y):
                subsets[name].append((y, u, f))
        for name, cases in subsets.items():
            for model in (*MODELS, "v530_blend"):
                for target in ("joint", "M3", "M4"):
                    key = panel, model, name, target
                    if key not in table:
                        raise ValueError(f"Missing score {key}")
                    verify(key, table.pop(key), cases)
    if table:
        raise ValueError(f"Unexpected score {next(iter(table))}")
    print(f"Verified {len(issues)} issues and {count} weekly point-score rows.")


if __name__ == "__main__":
    check()
