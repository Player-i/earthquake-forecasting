"""Carry the previous winter's fitted state over the January release boundary."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

from forecast_v514 import history, run
from forecast_v515 import run as older
from forecast_v518.releases import parse
from . import releases

ROOT = Path(__file__).resolve().parents[1]
REFERENCES = {
    2024: ("v5.15", "0f57376ca32a981c810225968daedc69d4a1bc0d3708d3021854485146039216"),
    2025: ("v5.14", "0ddd479876e6ce8c9c0e32aac4454f034cfc5fa11f4daccc2140029cf4e6a933"),
}


def verify(year, bundle):
    name, digest = REFERENCES[year]
    raw = (ROOT / "results" / name / "run.json").read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError("Changed training reference")
    expected = json.loads(raw)
    state, info = bundle[-2:]
    prior = expected["annual_state"]
    if info != expected["fits"] or state["n"] != prior["n"] or state["q"].keys() != prior["q"].keys():
        raise ValueError("Fit or feedback mismatch")
    for key, q in state["q"].items():
        np.testing.assert_allclose(q, prior["q"][key], rtol=0, atol=1e-7)


def rebuild(folder):
    old = history.vintage(folder)
    regional, local, original = run.base.refit(old, old["T_test"])
    trees = run.base.model.train(old, regional)
    return {year: history.update(folder, old, regional, local, original, trees, mod.START, mod.CUTOFF)
            for year, mod in [(2024, older), (2025, history)]}


def load(folder, records):
    frames, ids = [], set()
    stamp = pd.Timestamp(records[0]["utc"])
    for row in records:
        year, commit = int(row["year"]), row["commit"]
        if row["commit"] != records[0]["commit"] or pd.Timestamp(row["utc"]) != stamp:
            raise ValueError("Inconsistent tree")
        data = (folder / f"{commit}-{year}.catalog").read_bytes()
        if sha256(data).hexdigest() != row["sha256"]:
            raise ValueError("Changed archive")
        current, _ = parse(data, year)
        if ids.intersection(current):
            raise ValueError("Duplicate ID across calendar years")
        ids.update(current)
        frames.append(run.base.archive._catalog(folder, year, commit, row["sha256"]))
    frame = pd.concat(frames, ignore_index=True)
    if (frame.origin >= stamp).any():
        raise ValueError("Future origin")
    return frame, ids, stamp


def execute(folder, bundles, output):
    records = releases.schedule()
    for year in REFERENCES:
        verify(year, bundles[year])
    rows, prior_targets = [], set()
    for i, date in enumerate(dict.fromkeys(r["issue"] for r in records)):
        issue = pd.Timestamp(date, tz="UTC")
        week = [r for r in records if r["issue"] == date]
        year = int(week[0]["panel"])
        bundle = bundles[year]
        epoch = pd.Timestamp(f"{year}-01-01", tz="UTC")
        prepared = []
        for side in ("early", "late"):
            data, ids, stamp = load(folder, [r for r in week if r["side"] == side])
            row, arms = run.forecast(bundle, data, stamp, issue, i, epoch,
                                     49 if year == 2024 else 61, 946000)
            row.update(issue=date, side=side, snapshot=stamp.isoformat())
            prepared.append((row, arms, ids))
        reference, _, _ = load(folder, [r for r in week if r["side"] == "label"])
        labels = run.base.eligible(reference, issue, issue + 7*run.DAY, 3.)
        if prior_targets.intersection(labels.index) or bundle[1].intersection(labels.index):
            raise ValueError("Repeated target or overlap with training")
        prior_targets.update(labels.index)
        for row, arms, ids in prepared:
            if ids.intersection(labels.index):
                raise ValueError("Target in forecast history")
            run.base.score(row, arms, labels, bundle[3])
            row["check"] = row["v510"] + row["v510_exposure"] - row["check_exposure"]
            rows.append(row)
        print("Verified pair", date, flush=True)
    output.mkdir(exist_ok=False, parents=True)
    pd.DataFrame(rows).to_csv(output / "weeks.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output directory")
    execute(args.archive, rebuild(args.archive), args.output)
