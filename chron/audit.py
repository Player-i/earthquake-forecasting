"""Read-only scalar replay of the historical experiment. Run python -m chron.audit."""
import csv
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/chron"
OAF = ROOT / "results/oaf"
PLAN = "a370582392aee20e8f2b1adbcb4a311c1e1d5e364c3ff3aa29b7ae5d790e3d07"
DAY = 86_400_000
JAN = 1767225600000
FEATURES = ["start"] + [f"r{i:02}" for i in range(1, 31)]


def check(ok, context):
    if not ok:
        raise ValueError(f"Audit mismatch: {context}")


def close(actual, expected, context):
    check(abs(float(actual) - expected) <= 1e-12, (context, actual, expected))


def rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def index(path):
    data = rows(path)
    result = {r["id"]: r for r in data}
    check(len(result) == len(data) and all(result), path)
    return result


def verify(path, expected):
    check(hashlib.sha256(path.read_bytes()).hexdigest() == expected, path)


def integrity():
    verify(OUT / "plan.json", PLAN)
    plan = json.loads((OUT / "plan.json").read_text())
    check(plan["rounds"] == 30 and set(plan["old_locks"]) == {"m4", "m4binary"}, "plan")
    for name, digest in plan["hashes"].items():
        verify(ROOT / name, digest)
    for name, digest in plan["old_locks"].items():
        path = ROOT / "results" / name / "lock.json"
        verify(path, digest)
        # The old M4 lock also names external panels. Keep their files closed.
        for file, value in json.loads(path.read_text())["hashes"].items():
            if not file.startswith(("results/m4/late_", "results/m4/autumn_", "results/m4/availability")):
                verify(ROOT / file, value)
    hashes = json.loads((OAF / "lock.json").read_text())["hashes"]
    for file in ("issues.csv", "controls.csv", "base.csv"):
        verify(OAF / file, hashes[f"results/oaf/{file}"])
    proposals = rows(OUT / "proposals.csv")
    ledger = rows(OUT / "rounds.csv")
    check(len(ledger) == len(proposals) == 30, "rounds")
    for key in ("agent", "sha256"):
        check(len({r[key] for r in proposals}) == 30, key)
    for j, (record, proposal) in enumerate(zip(ledger, proposals), 1):
        check(proposal.items() <= record.items(), j)
        check(int(record["round"]) == j and record["agent"] == f"chron{j:02}", j)
        verify(ROOT / f"chron/r{j:02}.py", record["sha256"])
    return ledger


def logp(p, y):
    p = max(1e-6, min(1 - 1e-6, p))
    return math.log(p) if y else math.log1p(-p)


def dot(a, b):
    return math.fsum(x * w for x, w in zip(a, b))


def replay(training):
    """Only mature (proposal vector, outcome) pairs cross this boundary."""
    n = len(training)
    prior = 2 / (n + 2)
    free = [1.] + [0.] * 30
    path = [free]
    actions = []
    grid = (.125, .25, .5, .75, 1.) if len({y for _, y in training}) == 2 else ()
    for j in range(1, 31):
        best = alpha = 0.
        chosen, weights = free, path[-1]
        old = [dot(x, weights) for x, _ in training]
        for step in grid:
            trial = [w * (1 - step) for w in free]
            trial[j] = step
            pooled = [w * (1 - prior) for w in trial]
            pooled[0] += prior
            gains, changes = [], []
            for (x, y), p in zip(training, old):
                q = dot(x, pooled)
                changes.append((q - y)**2 - (p - y)**2)
                gains.append(logp(q, y) - logp(p, y))
            gains.remove(max(gains))
            trimmed = math.fsum(gains) / (n - 1)
            if trimmed >= .0005 and trimmed > best and math.fsum(changes) <= 0:
                best, alpha, chosen, weights = trimmed, step, trial, pooled
        free = chosen
        actions.append(alpha)
        path.append(weights)
        close(math.fsum(weights), 1, "normalization")
        check(min(weights) >= 0 and weights[0] >= prior, "prior")
    return path, actions


def metrics(ids, predictions, u, y):
    n = len(ids)
    deltas = [logp(predictions[i], y[i]) - logp(u[i], y[i]) for i in ids]
    return dict(gain=math.exp(math.fsum(deltas) / n),
                brier=math.fsum((predictions[i] - y[i])**2 for i in ids) / n)


def audit():
    ledger = integrity()
    issues = index(OAF / "issues.csv")
    ids = [i for i in issues if int(issues[i]["n3"]) >= 1]
    later = [i for i in ids if int(issues[i]["cat_end"]) >= JAN]
    check((len(ids), len(later)) == (47, 22), "active cohort")
    mat = index(OUT / "issue_only.csv")
    cases = index(OUT / "cases.csv")
    records = index(OUT / "weights.csv")
    check(set(ids) == mat.keys() == cases.keys() == records.keys(), "forecast IDs")
    base = index(OAF / "base.csv")
    labels = index(OAF / "labels.csv")
    check(issues.keys() == labels.keys() == base.keys(), "historical IDs")
    y = {i: int(labels[i]["y4"]) for i in ids}
    check(set(y.values()) == {0, 1}, "binary outcomes")
    z = {i: [float(mat[i][k]) for k in FEATURES] for i in ids}
    maturity = {i: int(issues[i]["t1"]) + 28 * DAY for i in ids}

    def fit(cutoff):
        eligible = [i for i in ids if maturity[i] <= cutoff]
        path, actions = replay([(z[i], y[i]) for i in eligible])
        return eligible, path, actions

    paths, steps = {}, {}
    for i in ids:
        r, c, w = issues[i], cases[i], records[i]
        for key in ("split", "cat_end", "t0", "t1", "n3", "n4"):
            check(c[key] == r[key], (i, key))
        check(r["split"] == ("test" if i in later else "dev"), i)
        cutoff, t0 = int(r["cat_end"]), int(r["t0"])
        check(max(cutoff, int(r["index_time"])) < t0 and int(r["t1"]) == t0 + 7 * DAY, i)
        check(all(0 <= p <= 1 for p in z[i]), i)
        close(base[i]["climbed4"], z[i][0], i)
        close(c["SCEDC30"], z[i][0], i)
        eligible, path, steps[i] = fit(cutoff)
        check(i not in eligible and int(c["y4"]) == y[i], i)
        info = dict(cat_end=cutoff, prior_n=len(eligible), prior_hits=sum(y[k] for k in eligible),
                    latest_mature=max((maturity[k] for k in eligible), default=0),
                    accepted=sum(a > 0 for a in steps[i]))
        for key, value in info.items():
            check(int(w[key]) == value, (i, key))
        for key, value in zip(FEATURES, path[-1]):
            close(w[key], value, (i, key))
        paths[i] = [dot(z[i], weights) for weights in path]
        close(c["rolling"], paths[i][-1], i)

    jan_ids, jan, jan_steps = fit(JAN)
    end = max(maturity.values())
    _, final, end_steps = fit(end)
    frozen = json.loads((OUT / "weights.json").read_text())
    check(set(jan_ids).isdisjoint(later), "January overlap")
    check(frozen["plan_sha256"] == PLAN and frozen["feature_order"] == FEATURES, "binding")
    check(frozen["earliest_cutoff_ms"] == end and frozen["active_issues"] == len(ids)
          and frozen["jan_training_count"] == len(jan_ids), "freeze")
    for key, vector in (("weights", final[-1]), ("jan_weights", jan[-1])):
        check(len(frozen[key]) == len(vector), key)
        for a, b in zip(frozen[key], vector):
            close(a, b, key)
    fixed = {i: dot(z[i], jan[-1]) for i in later}
    for i in ids:
        if i in later:
            close(cases[i]["jan_fixed"], fixed[i], i)
        else:
            check(not cases[i]["jan_fixed"], i)

    controls = index(OAF / "controls.csv")
    check(controls.keys() == issues.keys(), "USGS IDs")
    u = {i: float(controls[i]["p4"]) for i in ids}
    for i in ids:
        check(0 <= u[i] <= 1, i)
        close(cases[i]["USGS"], u[i], i)
    for j, row in enumerate(ledger):
        expected = metrics(ids, {i: paths[i][j+1] for i in ids}, u, y)
        expected.update(used_at_issues=sum(steps[i][j] > 0 for i in ids),
                        step_at_jan=jan_steps[j], step_at_end=end_steps[j],
                        final_weight=final[-1][j+1])
        for key, value in expected.items():
            close(row[key], value, (j+1, key))

    scores = rows(OUT / "scores.csv")
    table = {(r["panel"], r["model"]): r for r in scores}
    check(len(table) == len(scores), "duplicate scores")
    oracle = {i: max(z[i], key=lambda p: logp(p, y[i])) for i in ids}
    models = dict(USGS=u, SCEDC30={i: z[i][0] for i in ids},
                  rolling={i: paths[i][-1] for i in ids}, oracle_bound=oracle)
    for panel, group in [("all", ids), ("earlier", [i for i in ids if i not in later]), ("later", later)]:
        if panel == "later":
            models["jan_fixed"] = fixed
        ceiling = math.exp(-math.fsum(logp(u[i], y[i]) for i in group) / len(group))
        bound = metrics(group, oracle, u, y)["gain"]
        check(bound <= ceiling < 1.50, panel)
        print(f"{panel} n={len(group)} perfect={ceiling:.9f} mixture={bound:.9f}")
        for name, predictions in models.items():
            values = metrics(group, predictions, u, y)
            row = table[panel, name]
            for key, value in dict(values, n=len(group), hits=sum(y[i] for i in group),
                                   ceiling=ceiling).items():
                close(row[key], value, (panel, name, key))
            if name != "USGS":
                check(values["gain"] <= bound + 1e-12, name)
            print(f"  {name} gain={values['gain']:.9f} brier={values['brier']:.9f}")
    print(f"PASS: 30 distinct proposal IDs and hashes, 47 replays, January n={len(jan_ids)}")


if __name__ == "__main__":
    audit()
