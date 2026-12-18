"""Audit V5.18 point estimates with the Python standard library.

Run python forecast_v518/independent.py from the repository root.
This checks the frozen daily forecasts and the supplied label counts.
It does not reconstruct labels, refit models or estimate intervals.
"""
import argparse
import csv
from datetime import date, timedelta
from hashlib import sha256
from itertools import product
from math import exp, fsum, isclose, isfinite, lgamma, log
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results"
SOURCES = {
    2025: (date(2025, 2, 2), 329, "5eaef3d5b748bfa6fdb735923acf1f1381518df10e254dcb83ba3a01d7ab60ba"),
    2024: (date(2024, 9, 15), 105, "18520404d10b5f49330e76016d7d802fd2a40aae2c0565584288563f04cfd39b"),
}
SIDES = ("early", "late")
DEADLINES = ("d1", "d28", "annual")
STREAMS = ("v510", "repeat", "check")
CONTROLS = {"fixed_095": 0.95, "unscaled": 1.0}
KEYS = ("panel", "side", "deadline", "stream", "control")


def read(path, fields):
    records = {}
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            key = tuple(row[k] for k in fields)
            if key in records:
                raise ValueError(f"Duplicate {key} in {path}")
            records[key] = row
    return records


def poisson(n, mu):
    if not isfinite(mu) or mu <= 0 or n < 0:
        raise ValueError("Invalid Poisson inputs")
    return n * log(mu) - mu - lgamma(n + 1)


def check_point(key, published, rows, counts):
    """Rebuild both full Poisson log probabilities, including factorials."""
    _, _, deadline, stream, control = key
    model, baseline, model_ll, baseline_ll = [], [], [], []
    events = 0
    for row in rows:
        n = int(counts[row["issue"],][deadline])
        scale = float(row["repeat_scale" if stream == "repeat" else "v510_scale"])
        if not 0.6 <= scale <= 1.5:
            raise ValueError("Invalid forecast multiplier")
        mu = float(row[stream + "_exposure"])
        ref = (mu / scale) * CONTROLS[control]
        events += n
        model.append(mu)
        baseline.append(ref)
        model_ll.append(poisson(n, mu))
        baseline_ll.append(poisson(n, ref))
    if not events or int(published["events"]) != events:
        raise ValueError(f"Wrong or empty target count in {key}")
    delta = fsum(model_ll) - fsum(baseline_ll)
    values = dict(expected=fsum(model), reference_expected=fsum(baseline),
                  delta_nats=delta, gain=exp(delta / events))
    for field, value in values.items():
        if not isclose(float(published[field]), value, rel_tol=1e-10, abs_tol=1e-10):
            raise ValueError(f"Mismatch in {key} {field}, expected {value}")


def audit(folder=RESULTS / "v5.18"):
    counts = read(folder / "counts.csv", ("issue",))
    summary = read(folder / "summary.csv", KEYS)
    calendar = set()
    checked = 0
    for year, (first, length, digest) in SOURCES.items():
        path = RESULTS / "v5.16" / f"{year}.csv"
        if sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Changed V5.16 forecasts for {year}")
        ledger = read(path, ("issue", "side"))
        days = [(first + timedelta(days=i)).isoformat() for i in range(length)]
        calendar.update(days)
        if set(ledger) != set(product(days, SIDES)):
            raise ValueError("Incomplete paired forecasts")
        for (day, side), row in ledger.items():
            if int(row["events"]) != int(counts[day,]["annual"]):
                raise ValueError(f"Annual count differs on {day} for {side}")
        panels = {f"{year}_all": days}
        if year == 2025:
            panels["2025_intact"] = [d for d in days if not "2025-02-16" <= d < "2025-02-23"]
        for name, dates in panels.items():
            for side, deadline, stream, control in product(SIDES, DEADLINES, STREAMS, CONTROLS):
                key = name, side, deadline, stream, control
                check_point(key, summary.pop(key), [ledger[d, side] for d in dates], counts)
                checked += 1
    if set(counts) != {(d,) for d in calendar} or summary or checked != 108:
        raise ValueError("Unexpected calendar or comparison set")
    return checked


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=RESULTS / "v5.18")
    args = parser.parse_args()
    print(f"Verified {audit(args.folder)} count comparisons.")
