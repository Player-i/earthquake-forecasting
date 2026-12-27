"""Independently replay V5.10 score arithmetic with the Python standard library.

Run from the project root with the optional path to results/v5.10. An optional
--rivals CSV must contain dataset,start,end,events plus one or more columns
of full block log likelihoods on the same 222 rows, in the same order.

This verifies stored block scores and descriptive summaries. It cannot attest
to data provenance, model fitting, event intensities or forecast availability.
It does not regenerate bootstrap or integration uncertainty.
"""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median


TASKS = ("SCEDC_20", "SCEDC_25", "SCEDC_30")
BASES = ("adaptive", "regional", "supplied")
ETAS = tuple(b + suffix for b in BASES for suffix in ("", "_online"))
KEYS = ("dataset", "start", "end", "events")
# Days since 1981-01-01. The last two days contribute to the overall score.
START, STOP = 14244, 16436
STARTS = range(START, STOP, 30)
N_FULL = (STOP - START) // 30


def read_csv(path, required):
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        names = reader.fieldnames or []
        if (len(set(names)) != len(names) or not set(required) <= set(names)
                or any(not name.strip() for name in names)):
            raise ValueError(f"Invalid columns in {path}")
        rows = list(reader)
        if not rows or any(None in r or None in r.values() for r in rows):
            raise ValueError(f"Missing or malformed records in {path}")
        return rows


def number(value):
    x = float(value)
    if not math.isfinite(x):
        raise ValueError(f"Nonfinite input {value}")
    return x


def check(actual, expected, label, tol=1e-9):
    if not math.isclose(number(actual), number(expected), abs_tol=tol, rel_tol=0):
        raise ValueError(f"{label} differs. Found {actual}, expected {expected}")


def panels(path, state=False):
    records = read_csv(path, KEYS[:2] if state else KEYS)
    if len(records) != len(TASKS) * len(STARTS):
        raise ValueError(f"Wrong number of blocks in {path}")
    result = {task: [] for task in TASKS}
    for raw in records:
        task = raw.pop("dataset")
        if task not in result:
            raise ValueError(f"Unexpected dataset {task}")
        result[task].append({k: number(v) for k, v in raw.items()})
    for task, rows in result.items():
        if [r["start"] for r in rows] != list(STARTS):
            raise ValueError(f"Missing, duplicated or disordered {task} blocks")
        if state:
            continue
        for row in rows:
            if row["end"] != min(row["start"] + 30, STOP):
                raise ValueError("Incorrect block end")
            if row["events"] < 0 or not row["events"].is_integer():
                raise ValueError("Invalid report count")
            row["events"] = int(row["events"])
    if not state:
        for a, b, c in zip(*result.values()):
            if not a["events"] >= b["events"] >= c["events"]:
                raise ValueError("Counts at nested thresholds disagree")
    return result


def scale(n, mass):
    return max(0.6, min(1.5, (200 + n) / (200 + mass)))


def adjusted(score, n, mass, s):
    if mass <= 0:
        raise ValueError("Nonpositive exposure")
    return score + n * math.log(s) + (1 - s) * mass


def replay(new, old, states):
    """Reconstruct each forecast scale using only preceding blocks."""
    n = previous_n = 0
    masses = dict.fromkeys((*BASES, "v510", "repeat"), 0.0)
    for row, original, state in zip(new, old, states):
        for key in ("events", "v510", "repeat", "adaptive"):
            check(row[key], original[key], key)
        count = row["events"]
        for base in BASES:
            exposure = row[base + "_exposure"]
            s = scale(n, masses[base])
            check(row[base + "_scale"], s, base + " multiplier", 1e-12)
            ll = adjusted(row[base], count, exposure, s)
            check(row[base + "_online"], ll, base + " updated score")
            masses[base] += exposure

        # The fixed 5% reduction identifies the evaluation exposure. Calibration
        # uses a different integration sample stored one block behind in state.
        exposure = (original["down"] - original["v54"] - count * math.log(.95)) / .05
        check(state["previous_n"], previous_n, "previous count", 0)
        for model in ("v510", "repeat"):
            prior = state[model + "_previous_mass"]
            if (row["start"] == START and prior != 0) or (row["start"] > START and prior <= 0):
                raise ValueError("Invalid prior exposure")
            masses[model] += prior
            s = scale(n, masses[model])
            check(state[model], s, model + " multiplier", 1e-12)
            check(row[model], adjusted(original["v54"], count, exposure, s), model, 1e-8)
        previous_n = count
        n += count


def difference(rows, reference, model="v510"):
    return math.fsum(r[model] - r[reference] for r in rows)


def check_summary(path, data, pairs, comparison=False):
    seen = set()
    for record in read_csv(path, ("dataset", "model", "reference", "events", "nats", "gain")):
        key = record["dataset"], record["model"], record["reference"]
        task, model, ref = key
        if key in seen or task not in data or (model, ref) not in pairs:
            raise ValueError(f"Duplicate or unexpected comparison {key}")
        seen.add(key)
        rows = data[task]
        n = sum(r["events"] for r in rows)
        if not n:
            raise ValueError("No reports")
        d = difference(rows, ref, model) / n
        check(record["events"], n, "summary count", 0)
        check(record["nats"], d, "summary nats", 1e-11)
        check(record["gain"], math.exp(d), "summary gain", 1e-11)
        if comparison and record["best_etas"] != min(ETAS, key=lambda k: difference(rows, k)):
            raise ValueError("Incorrect best ETAS")
    if len(seen) != len(TASKS) * len(pairs):
        raise ValueError(f"Missing comparisons in {path}")


def evaluate(data, rivals):
    """Reselect the strongest whole-window rival for each task and window."""
    by_task, omitted = {}, []
    for task, rows in data.items():
        def margin(part):
            return min(difference(part, k) for k in rivals)

        def gain(part):
            return math.exp(margin(part) / sum(r["events"] for r in part))

        events = sum(r["events"] for r in rows)
        gains = {k: math.exp(difference(rows, k) / events) for k in rivals}
        result = dict(events=events, best_rival=min(gains, key=gains.get),
                      gain=min(gains.values()), gains=gains)
        for width in (1, 6):
            total = N_FULL // width
            wins = sum(margin(rows[i:i + width]) > 0 for i in range(0, total * width, width))
            result[f"complete_{30 * width}d"] = dict(wins=wins, total=total)
        by_task[task] = result
        # Drop 180 days of scoring at each 30-day boundary. Keep the realized
        # history, including those days, when scoring all subsequent blocks.
        omitted.append([gain(rows[:i] + rows[i+6:]) for i in range(N_FULL - 6 + 1)])
    values = [median(v) for v in zip(*omitted)]
    return dict(tasks=by_task, median_gain=median(r["gain"] for r in by_task.values()),
                omit_180d=dict(windows=len(values), min_median_gain=min(values),
                               max_median_gain=max(values)))


def verify(folder=Path("results/v5.10"), rivals=None):
    benchmark, comparison = Path(folder) / "benchmark", Path(folder) / "comparison"
    new, old = panels(comparison / "blocks.csv"), panels(benchmark / "blocks.csv")
    states = panels(benchmark / "state.csv", state=True)
    for task in TASKS:
        replay(new[task], old[task], states[task])
    orig = {("v510", k) for k in ("v54", "v58", "down", "adaptive")}
    orig.update({("repeat", "down"), ("repeat", "v54")})
    check_summary(benchmark / "summary.csv", old, orig)
    pairs = {("v510", k) for k in ETAS}
    pairs.update({("repeat", "adaptive_online"), ("adaptive_online", "adaptive")})
    check_summary(comparison / "summary.csv", new, pairs, comparison=True)
    report = {"six_etas": evaluate(new, ETAS)}
    if rivals is not None:
        extra = panels(Path(rivals))
        names = tuple(k for k in extra[TASKS[0]][0] if k not in KEYS)
        if not names or set(names).intersection(new[TASKS[0]][0]):
            raise ValueError("Supply distinct additional rival names")
        for task in TASKS:
            for row, added in zip(new[task], extra[task]):
                check(added["events"], row["events"], "rival report count", 0)
                row.update({k: added[k] for k in names})
        report["expanded"] = evaluate(new, ETAS + names)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=Path("results/v5.10"))
    parser.add_argument("--rivals", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.folder, args.rivals), allow_nan=False, indent=2))
