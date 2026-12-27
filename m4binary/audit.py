"""Offline arithmetic audit of the frozen historical M4+ development run.

Run python -m m4binary.audit. This reads only locks, frozen binary source
files and historical tables. It does not import the model or refit steps.
"""

import csv
import hashlib
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LOCK = "7cf6fb59df61cd414d850ced194048edc83e5ed1fcc93408a93f433cfd038002"
EPS = 1e-6
SIZES = {"gain": (47, 8), "early": (25, 3), "recent": (22, 5)}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def close(a, b, field):
    check(math.isclose(a, b, rel_tol=0, abs_tol=1e-12), f"{field} mismatch: {a} vs {b}")


def verify(name, expected):
    data = (ROOT / name).read_bytes()
    check(hashlib.sha256(data).hexdigest() == expected, f"Changed file: {name}")
    return data


def locks():
    binary = json.loads(verify("results/m4binary/lock.json", LOCK))
    for name, digest in binary["hashes"].items():
        verify(name, digest)
    # Follow the source chain only for the historical tables used here.
    source = json.loads(verify("results/m4/lock.json", binary["source"]))["hashes"]
    oaf = json.loads(verify("results/oaf/lock.json", source["results/oaf/lock.json"]))["hashes"]
    for name in ("results/m4/history_predictions.csv", "results/oaf/labels.csv"):
        verify(name, source[name])
    for name in ("results/oaf/issues.csv", "results/oaf/controls.csv"):
        verify(name, oaf[name])
    return binary


def read(name):
    with (ROOT / "results" / (name + ".csv")).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def index(name):
    rows = read(name)
    table = {r["id"]: r for r in rows}
    check(len(table) == len(rows) == 152 and all(table), f"Invalid release IDs in {name}")
    return table


def pair(row, prefix):
    p3, p4 = float(row[prefix + "3"]), float(row[prefix + "4"])
    check(0 <= p4 <= p3 <= 1, f"Invalid probabilities for {row['id']}")
    return p3, p4


def panel():
    issues, labels, controls = [index("oaf/" + f) for f in ("issues", "labels", "controls")]
    old, new = [index(f + "/history_predictions") for f in ("m4", "m4binary")]
    check(issues.keys() == labels.keys() == controls.keys() == old.keys() == new.keys(),
          "Historical release sets differ")
    groups = {key: [] for key in SIZES}
    for i, issue in issues.items():
        active = int(issue["n3"]) >= 1
        for row in (new[i], old[i]):
            check(all(row[k] == issue[k] for k in ("t0", "t1", "cat_end", "index_time", "n3", "n4"))
                  and row["active"] == str(active), f"Changed issue or activity flag for {i}")
        prev = pair(old[i], "selected")
        check(pair(new[i], "previous") == prev, f"Changed starting forecast for {i}")
        candidate = pair(new[i], "binary")
        if not active:
            check(candidate == prev, f"Changed inactive forecast for {i}")
            continue
        # Preserve P(M3-only | no M4+) without dividing by small survival probabilities.
        close((prev[0] - prev[1]) * (1 - candidate[1]),
              (candidate[0] - candidate[1]) * (1 - prev[1]), f"Conditional M3 for {i}")
        y = int(labels[i]["y4"])
        check(y in (0, 1), f"Invalid outcome for {i}")
        period = {"dev": "early", "test": "recent"}[issue["split"]]
        # Round 25 halved the odds. Invert it to check the preceding score independently.
        p = candidate[1]
        record = dict(y=y, usgs=pair(controls[i], "p")[1], previous=prev[1],
                      binary=p, penultimate=2 * p / (1 + p))
        groups["gain"].append(record)
        groups[period].append(record)
    for key, rows in groups.items():
        check((len(rows), sum(r["y"] for r in rows)) == SIZES[key], f"Changed cohort for {key}")
    return groups


def log_score(p, y):
    p = min(1 - EPS, max(EPS, p))
    return math.log(p) if y else math.log1p(-p)


def gains(groups, model):
    def delta(r):
        return log_score(r[model], r["y"]) - log_score(r["usgs"], r["y"])
    return {key: math.exp(math.fsum(map(delta, rows)) / len(rows)) for key, rows in groups.items()}


def audit():
    lock = locks()
    groups = panel()
    rounds = read("m4binary/rounds")
    check(lock["rounds"] == len(rounds) == len(lock["weights"]) == 25, "Changed round count")
    check(len({r["sha256"] for r in rounds}) == 25, "Repeated proposal code")
    start = gains(groups, "previous")
    current = start
    for i, row in enumerate(rounds, 1):
        check(int(row["round"]) == i and row["agent"] == f"binary{i:02d}"
              and row["sha256"] == lock["hashes"][f"m4binary/r{i:02d}.py"],
              f"Invalid proposal identity at round {i}")
        weight, delta = float(row["weight"]), float(row["delta_nats"])
        check(weight == lock["weights"][i - 1] and weight in (0, .25, .5, .75, 1),
              f"Invalid weight at round {i}")
        check(delta >= .0005 if weight else delta == 0, f"Invalid step at round {i}")
        check(current["gain"] < 1.30, f"Threshold reached before round {i}")
        step = {key: float(row[key]) for key in SIZES}
        close(step["gain"], current["gain"] * math.exp(delta), f"Round {i} gain")
        pooled = math.fsum(len(groups[k]) * math.log(step[k]) for k in ("early", "recent"))
        close(step["gain"], math.exp(pooled / len(groups["gain"])), f"Round {i} periods")
        for key in ("early", "recent"):
            change = math.log(step[key] / current[key])
            check(change >= -.01 if weight else change == 0, f"Invalid {key} change at round {i}")
        current = step
    final = gains(groups, "binary")
    prior = gains(groups, "penultimate")
    check(weight == 1 and prior["gain"] < 1.30 <= final["gain"], "Invalid stopping point")
    for key in SIZES:
        close(prior[key], float(rounds[-2][key]), f"Round 24 {key}")
        close(final[key], current[key], f"Round 25 {key}")
    rows = groups["gain"]
    close(math.fsum(r["binary"] for r in rows), float(rounds[-1]["expected"]), "Expected count")
    brier = math.fsum((r["binary"] - r["y"]) ** 2 for r in rows) / len(rows)
    close(brier, float(rounds[-1]["brier"]), "Brier")
    print("Verified binary lock, 25 unique ledger agents and code hashes, 105 unchanged inactive rows.")
    print("Historical M4+ gains vs issued USGS")
    print("period   weeks hits     previous     round 24     round 25")
    for key, (n, hits) in SIZES.items():
        label = "active" if key == "gain" else key
        print(f"{label:8} {n:5} {hits:4} {start[key]:12.9f} {prior[key]:12.9f} {final[key]:12.9f}")
    print("First historical development gain >= 1.30 at round 25.")


if __name__ == "__main__":
    audit()
