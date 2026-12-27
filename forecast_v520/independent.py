"""Offline standard-library cross-check of the V5.20 count-only comparisons."""
import argparse
import csv
import json
import math
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from itertools import product
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
DAY = timedelta(days=1)
PIN = "229757582fb8e84807fff9933c48f6da6a71469fb1d1250b7ba7040a4770043d"
PANELS = ("2024-25", "2025-26", "combined")


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def equal(actual, expected):
    if not math.isfinite(expected) or abs(float(actual) - expected) > 1e-9 or not math.isfinite(float(actual)):
        raise ValueError(f"Mismatch: {actual!r} vs {expected!r}")


def validate(weeks):
    manifest = HERE / "manifest.csv"
    if sha256(manifest.read_bytes()).hexdigest() != PIN or len(weeks) != 20:
        raise ValueError("Wrong releases or incomplete ledger")
    releases = read(manifest)
    for j, row in enumerate(weeks):
        period, i = divmod(j // 2, 5)
        start = datetime(2024 + period, 1, 1, tzinfo=timezone.utc)
        issue = datetime(start.year, 12, 29 - period, tzinfo=timezone.utc) + 7*i*DAY
        side = ("early", "late")[j % 2]
        if row["issue"] != str(issue.date()) or row["side"] != side:
            raise ValueError("Unexpected calendar")
        stamp = datetime.fromisoformat(row["snapshot"])
        origins = datetime.fromisoformat(row["latest_origin"])
        if origins.tzinfo is None:
            origins = origins.replace(tzinfo=timezone.utc)
        cutoff = issue - DAY if side == "early" else issue
        archived = {datetime.fromisoformat(r["utc"]) for r in releases
                    if r["issue"] == row["issue"] and r["side"] == side}
        if not (origins < stamp < cutoff <= stamp + 1.5*DAY and archived == {stamp}):
            raise ValueError("Unavailable history")
        equal(row["assessment_seed"], 946000 + j // 2)
        equal(row["check_seed"], 1046000 + j // 2)
        equal(row["closed_blocks"], (stamp - start) // (30*DAY))
        events, feedback = int(row["events"]), int(row["feedback_n"])
        if events < 0 or events != int(weeks[j ^ 1]["events"]) or not 0 <= feedback <= int(row["history"]):
            raise ValueError("Invalid counts")
        prior = json.loads((RESULTS / ("v5.15", "v5.14")[period] / "run.json").read_text())["annual_state"]
        for key in ("v510", "repeat", "regional", "adaptive", "refit_regional", "refit_adaptive"):
            past = float(row[key + "_feedback"])
            n = feedback + (prior["n"] if key in prior["q"] else 0)
            if not math.isfinite(past) or past <= prior["q"].get(key, 0):
                raise ValueError("Invalid calibration integral")
            equal(row[key + "_scale"], min(1.5, max(.6, (200+n) / (200+past))))


def difference(row, model, control):
    """Identical within-week shapes cancel. Evaluate both Poisson probabilities."""
    n = int(row["events"])
    mu = float(row[model + "_exposure"])
    scale = float(row[("repeat" if model == "repeat" else "v510") + "_scale"])
    other = mu / scale * control

    def score(mean):
        return n * math.log(mean) - mean - math.lgamma(n+1)

    return n, score(mu) - score(other), mu, other


def resamples(pairs):
    """Each winter has two complete blocks followed by one singleton."""
    for a, b, c in product(range(5), repeat=3):
        chosen = [pairs[i] for i in (a, (a+1)%5, b, (b+1)%5, c)]
        yield sum(x[0] for x in chosen), math.fsum(x[1] for x in chosen)


def bounds(pairs, result):
    draws = list(resamples(pairs[:5]))
    if len(pairs) == 10:
        draws = [(n+m, x+y) for (n,x), (m,y) in product(draws, resamples(pairs[5:]))]
    gains = sorted(math.exp(x/n) for n, x in draws if n)
    equal(result["draws"], len(draws))
    equal(result["excluded_draws"], len(draws) - len(gains))
    if gains:
        for field, p in (("low", .025), ("high", .975)):
            t = (len(gains)-1) * p
            a = int(t)
            equal(result[field], gains[a] + (t-a) * (gains[math.ceil(t)] - gains[a]))


def audit(folder=RESULTS / "v5.20"):
    weeks = read(folder / "weeks.csv")
    validate(weeks)
    rows = read(folder / "summary.csv")
    for panel, data in zip(PANELS, (weeks[:10], weeks[10:], weeks), strict=True):
        for side, model, ref in (("late", "v510", "fixed_095"), ("late", "repeat", "fixed_095"),
                                 ("late", "check", "fixed_095"), ("late", "v510", "unscaled"),
                                 ("early", "v510", "fixed_095")):
            result, = (r for r in rows if (r["panel"], r["contrast"], r["model"], r["reference"])
                       == (panel, side, model, ref))
            pairs = [difference(w, model, .95 if ref == "fixed_095" else 1.)
                     for w in data if w["side"] == side]
            n, delta, expected, control = map(math.fsum, zip(*pairs))
            equal(result["events"], n)
            equal(result["expected"], expected)
            equal(result["reference_expected"], control)
            equal(result["delta_nats"], delta)
            if n:
                equal(result["gain"], math.exp(delta/n))
            bounds(pairs, result)
    print("Verified 20 histories and scales, 15 count contrasts and paired bounds.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=RESULTS / "v5.20")
    audit(p.parse_args().folder)
