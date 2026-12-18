"""Run python forecast_v516/independent.py [--folder results/v5.16].

Standard-library audit of paired daily ledgers against pinned Sunday ledgers.
Recomputes point estimates only. Does not fit models or regenerate intensities.
"""
import argparse
import csv
from datetime import date, timedelta
from hashlib import sha256
import json
from math import exp, fsum, log
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results"
PRIORS = {
    2025: ("v5.14", "c4c50d1beae06d5c129f5bd48f517006a8585c374b4f94a4b64df9771e36ab52"),
    2024: ("v5.15", "2e8cbb5770b0c455dace7a2297abf84843c57000423b70528406bc51722b84dd"),
}
BASES = ("regional", "adaptive", "refit_regional", "refit_adaptive")
ETAS = BASES + tuple(k + "_online" for k in BASES)
ARMS = ("v510", "repeat", "check", "refit_adaptive")


def read(path):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    pairs = {(r["issue"], r["side"]): r for r in rows}
    if len(pairs) != len(rows):
        raise ValueError(f"Duplicate issue or side in {path}")
    return pairs


def close(a, b, field):
    if not abs(a - b) <= 1e-8:
        raise ValueError(f"{field} mismatch: {a} vs {b}")


def check_day(row):
    n = int(row["events"])
    if n < 0:
        raise ValueError("Negative report count")
    for arm in BASES:
        s, m = float(row[arm + "_scale"]), float(row[arm + "_exposure"])
        ll = float(row[arm])
        close(ll + n * log(s) - (s - 1) * m, float(row[arm + "_online"]), arm)
        if not n:
            close(ll, -m, arm)
    reward = float(row["regional"]) + float(row["regional_exposure"]) + float(row["log_multiplier"])
    for k in ("v510", "check", "repeat"):
        scale = float(row[("v510" if k == "check" else k) + "_scale"])
        close(reward + n * log(scale) - float(row[k + "_exposure"]), float(row[k]), k)
    return n


def audit(folder, year):
    version, digest = PRIORS[year]
    path = RESULTS / version / "weeks.csv"
    if sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Unexpected prior ledger for {year}")
    old = read(path)
    daily = read(folder / f"{year}.csv")
    weeks = {}
    for (week, side), prior in old.items():
        if side != "late":
            continue
        pairs = []
        for i in range(7):
            day = (date.fromisoformat(week) + timedelta(days=i)).isoformat()
            a, b = (daily.pop((day, k)) for k in ("early", "late"))
            if check_day(a) != check_day(b) or a["snapshot"] != prior["snapshot"]:
                raise ValueError(f"Unmatched reports or frozen release for {day}")
            if i == 0:
                for k in (*ETAS, "v510", "repeat", "check"):
                    close(float(a[k]), float(b[k]), f"Sunday {day} {k}")
            pairs.append((a, b))
        n = sum(int(a["events"]) for a, _ in pairs)
        if n != int(prior["events"]):
            raise ValueError(f"Wrong weekly count for {week}")
        for k in ETAS:
            close(fsum(float(a[k]) for a, _ in pairs), float(prior[k]), f"{week} {k}")
        weeks[week] = (n, {k: fsum(float(b[k]) - float(a[k]) for a, b in pairs) for k in ARMS})
    if daily:
        raise ValueError("Extra days in daily ledger")
    panels = {"all": weeks}
    if year == 2025:
        panels["intact"] = {d: v for d, v in weeks.items() if d != "2025-02-16"}
    out = {}
    for name, panel in panels.items():
        n = sum(count for count, _ in panel.values())
        delta = {k: fsum(diff[k] for _, diff in panel.values()) for k in ARMS}
        delta["interaction"] = delta["v510"] - delta["refit_adaptive"]
        out[name] = dict(weeks=len(panel), events=n, gains={k: exp(v / n) for k, v in delta.items()})
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=RESULTS / "v5.16")
    args = parser.parse_args()
    print(json.dumps({year: audit(args.folder, year) for year in PRIORS}, allow_nan=False, indent=2))
