"""Offline check of the exported crossfield tables. Run python -m crossfield.audit.

This replays selection from the published forward predictions. It cannot verify
the underlying catalogs, the data actually used by each fit or the freeze time.
"""
import csv
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "results" / "crossfield"
HOUR = 3_600_000
DAY = 24 * HOUR
FOLDS = (2015, 2016, 2022, 2023)
ROUNDS = tuple(f"r{i:02d}" for i in range(1, 13))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check(row, context, **expected):
    for key, value in expected.items():
        actual = row[key]
        if isinstance(value, float):
            ok = math.isclose(float(actual), value, rel_tol=1e-11, abs_tol=1e-12)
        else:
            ok = str(actual) == str(value)
        require(ok, f"{context} {key}: expected {value}, found {actual}")


def table(name, key="id"):
    with (ROOT / f"{name}.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    indexed = {r[key]: r for r in rows}
    require(indexed and all(indexed) and len(indexed) == len(rows),
            f"{name}: missing or duplicate {key}")
    return indexed


def utc(year, month=1):
    return int(datetime(year, month, 1, tzinfo=timezone.utc).timestamp()) * 1000


def clocks(rows, windows):
    for name, row in rows.items():
        ms = int(row["ms_time"])
        year = datetime.fromtimestamp(ms / 1000, timezone.utc).year
        cutoff = ms + 2 * DAY
        start = (cutoff // HOUR + 1) * HOUR
        end = start + 7 * DAY
        check(row, name, year=year, cat_end=cutoff, t0=start, t1=end,
              age=2.0, start=(start - ms) / DAY)
        require(any(a <= ms and end <= b for a, b in windows),
                f"{name}: outside allowed window")


def probability(row, key):
    p = float(row[key])
    require(0 <= p <= 1, f"Invalid {key} for {row['id']}")
    return p


def seed(row):
    p = 0.25 * probability(row, "learned") + 0.75 * probability(row, "omori")
    check(row, row["id"], p=p)
    return p


def outcome(row, key="y"):
    require(row[key] in ("0", "1"), f"Invalid outcome for {row['id']}")
    return int(row[key])


def score(p, y):
    p = max(1e-6, min(1 - 1e-6, p))
    return math.log(p) if y else math.log1p(-p)


def brier(p, y):
    return math.fsum((a - b) ** 2 for a, b in zip(p, y)) / len(y)


def deltas(new, old, y):
    return [score(a, c) - score(b, c) for a, b, c in zip(new, old, y)]


def trimmed(gains):
    return (math.fsum(gains) - max(gains)) / (len(gains) - 1)


def gain(gains):
    return math.exp(math.fsum(gains) / len(gains))


def replay(train):
    clocks(train, [(utc(2014), utc(2017)), (utc(2022, 2), utc(2024))])
    forward = table("forward")
    require(forward.keys() == {k for k, r in train.items() if int(r["year"]) in FOLDS},
            "Wrong forward cohort")
    fits = {}
    for year in FOLDS:
        mature = [int(r["t1"]) + 28 * DAY for r in train.values()
                  if int(r["t1"]) + 28 * DAY <= utc(year)]
        fits[year] = len(mature), max(mature)
    for name, row in train.items():
        seed(row)
        outcome(row)
    for name, row in forward.items():
        year = int(train[name]["year"])
        n, last = fits[year]
        check(row, name, year=year, p=float(train[name]["p"]), train_n=n, last_mature_ms=last)

    years = [int(r["year"]) for r in forward.values()]
    y = [outcome(train[k]) for k in forward]
    base = current = [probability(r, "p") for r in forward.values()]
    weights = {"p": 1.0}
    rounds = table("rounds", "proposal")
    require(tuple(rounds) == ROUNDS, "Unexpected round order")
    for i, key in enumerate(ROUNDS, 1):
        candidate = [probability(r, key) for r in forward.values()]
        eligible = []
        for step in (1 / 8, 1 / 4, 1 / 2):
            if weights["p"] * (1 - step) < 1 / 8:
                continue
            mix = [(1 - step) * a + step * b for a, b in zip(current, candidate)]
            d = deltas(mix, current, y)
            sums = [math.fsum(g for g, t in zip(d, years) if t == yr) for yr in FOLDS]
            if (sums[0] + sums[1] > 0 and sums[2] + sums[3] > 0
                    and sum(x >= 0 for x in sums) >= 3
                    and brier(mix, y) <= brier(current, y) and trimmed(d) >= 0.0005):
                eligible.append((trimmed(d), -step, mix))
        best, negative_step, current = max(eligible, default=(0.0, 0.0, current))
        step = -negative_step
        weights = {k: v * (1 - step) for k, v in weights.items()}
        weights[key] = step
        check(rounds[key], key, round=i, eligible_steps=len(eligible), step=step,
              trimmed_gain_nats=best, seed_weight=weights["p"],
              forward_gain=gain(deltas(current, base, y)), forward_brier=brier(current, y))

    saved = json.loads((ROOT / "weights.json").read_text())
    check(saved, "weights", fit_n=len(train), forward_n=len(forward))
    require(saved["weights"] == weights, "Final weights disagree")
    for key in ROUNDS:
        check(rounds[key], key, weight=weights[key])
    yearly = table("years", "year")
    require(set(map(int, yearly)) == set(FOLDS), "Unexpected training folds")
    for year in FOLDS:
        idx = [i for i, t in enumerate(years) if t == year]
        pred, ref, obs = [[arr[i] for i in idx] for arr in (current, base, y)]
        check(yearly[str(year)], year, train=fits[year][0], n=len(idx), events=sum(obs),
              gain=gain(deltas(pred, ref, obs)), brier=brier(pred, obs),
              previous_brier=brier(ref, obs))
    print(f"Forward: {len(y)} cases, {sum(y)} events, gain {gain(deltas(current, base, y)):.8f}")
    print("Weights:", {k: v for k, v in weights.items() if v})


def frozen_tables():
    # Check only the local data chain. This is not a trusted external timestamp.
    for record, files in (
        ("lock", ("weights.json", "validation.csv", "issued.csv", "test.csv")),
        ("weights", ("plan.json", "rounds.csv")),
        ("plan", ("train.csv", "history.csv", "forward.csv")),
    ):
        hashes = json.loads((ROOT / f"{record}.json").read_text())["hashes"]
        for filename in files:
            digest = hashlib.sha256((ROOT / filename).read_bytes()).hexdigest()
            require(hashes[f"results/crossfield/{filename}"] == digest,
                    f"Digest mismatch for {filename}")


def panel_cases(panel, source, reference):
    forecasts, cases = table(panel), table(panel + "_cases")
    require(source.keys() == forecasts.keys() == cases.keys(), f"{panel}: ID mismatch")
    for name, pred in forecasts.items():
        row = cases[name]
        check(row, name, **pred)
        seed(pred)
        check(pred, name, no_first_day=probability(pred, "candidate"))
        if panel == "issued":
            h = source[name]
            check(pred, name, has_day1=h["has_day1"])
            start, cutoff = int(pred["t0"]), int(h["issue_cutoff"])
            require(int(pred["ms_time"]) < cutoff <= start and int(pred["t1"]) == start + 7 * DAY,
                    f"{name}: invalid issue clock")
            if h["has_day1"] == "1":
                require(h["verified"] == "1" and int(h["day1_cat_end"]) <=
                        int(h["prior_index_time"]) < cutoff, f"{name}: invalid prior")
        else:
            check(pred, name, **{k: v for k, v in source[name].items() if k in pred})
        y = outcome(row, "y4")
        d = score(probability(pred, "candidate"), y) - score(probability(row, reference), y)
        check(row, name, gain_nats=d)
    return list(cases.values())


def comparisons(scores, panel, groups, reference):
    models = ["p", "learned", "etas", "omori", "candidate", "no_first_day"]
    if panel == "issued":
        models.append("USGS")
    for group, rows in groups.items():
        n = len(rows)
        require(n > 1, f"Missing cases for {panel}/{group}")
        y = [outcome(r, "y4") for r in rows]
        ref = [probability(r, reference) for r in rows]
        # The published ceiling uses a perfect forecast with zero loss.
        ceiling = math.exp(-math.fsum(map(score, ref, y)) / n)
        for model in models:
            key = (panel, group, model)
            p = [probability(r, model) for r in rows]
            d = deltas(p, ref, y)
            check(scores.pop(key), key, reference=reference, n=n, hits=sum(y),
                  expected=math.fsum(p), gain=gain(d), brier=brier(p, y),
                  log_loss=-math.fsum(map(score, p, y)) / n,
                  nats_hit=math.fsum(g for g, hit in zip(d, y) if hit),
                  nats_quiet=math.fsum(g for g, hit in zip(d, y) if not hit),
                  delete_best=math.exp(trimmed(d)), ceiling=ceiling,
                  low=sum(a < .01 for a in p), high=sum(a > .99 for a in p),
                  realized_below5=sum(hit for a, hit in zip(p, y) if a < .05))
            if group == "all" and model == "candidate":
                print(f"{panel} vs {reference}: {n} cases, {sum(y)} events, "
                      f"gain {gain(d):.8f}, ceiling {ceiling:.8f}, "
                      f"Brier {brier(p, y):.8f} vs {brier(ref, y):.8f}")


def main():
    frozen_tables()
    train = table("train")
    replay(train)
    test, labels, history = table("test"), table("labels"), table("history")
    clocks(test, [(utc(2025, 2), utc(2025, 12)), (utc(2026, 2), utc(2026, 10))])
    issued_ids = history.keys() | {r["prior_code"] for r in history.values()}
    require(not train.keys() & test.keys() and not issued_ids & (train.keys() | test.keys()),
            "Overlapping IDs between panels")
    require(test.keys() == labels.keys(), "Validation label IDs disagree")
    validation = panel_cases("validation", test, "p")
    for row in validation:
        check(row, row["id"], y4=labels[row["id"]]["y4"])
    issued = panel_cases("issued", history, "USGS")
    earlier = [r for r in issued if r["split"] == "dev"]
    later = [r for r in issued if r["split"] == "test"]
    require(len(issued) == 47 and len(earlier) + len(later) == 47 and
            max(int(r["ms_time"]) for r in earlier) < min(int(r["ms_time"]) for r in later),
            "Historical split mismatch")

    with (ROOT / "scores.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    scores = {(r["panel"], r["subset"], r["model"]): r for r in rows}
    require(len(scores) == len(rows), "Duplicate scores")
    comparisons(scores, "validation", {
        "all": validation,
        "2025": [r for r in validation if r["year"] == "2025"],
        "2026": [r for r in validation if r["year"] == "2026"],
        "large": [r for r in validation if float(r["mag"]) >= 4.95],
    }, "p")
    comparisons(scores, "issued", {"all": issued, "earlier": earlier, "later": later}, "USGS")
    require(not scores, "Unexpected comparisons")
    print(f"Verified disjoint exported IDs and {len(rows)} point estimates (excludes bootstrap intervals).")


if __name__ == "__main__":
    main()
