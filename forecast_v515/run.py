"""Rebuild the paired weekly experiment with a pre-2024 historical state."""
import argparse
import csv
from hashlib import sha256
from pathlib import Path

import pandas as pd

from forecast_v514 import history, run
from .verify_releases import REFERENCE, DIGEST

START = pd.Timestamp("2024-01-01", tz="UTC")
CUTOFF = pd.Timestamp("2024-02-01", tz="UTC")
SCHEDULE = Path(__file__).with_name("manifest.csv")
PIN = "4b3bfd6d3a6366e3a0d4bcc68ee0fd7f49273a971d967051ab6e60b36d1769c5"


def schedule():
    if sha256(SCHEDULE.read_bytes()).hexdigest() != PIN:
        raise ValueError("Unexpected deadline manifest")
    with SCHEDULE.open() as f:
        records = list(csv.DictReader(f))
    dates = pd.date_range("2024-09-15", "2024-12-22", freq="7D", tz="UTC")
    for r, date in zip(records, dates, strict=True):
        if (r["issue"] != str(date.date()) or r["revision"] != REFERENCE or
                r["revision_sha256"] != DIGEST or pd.Timestamp(r["revision_utc"]) <= date+7*run.DAY):
            raise ValueError("Unexpected target")
        for key, cutoff in [("utc", date), ("early_utc", date-run.DAY)]:
            if not cutoff-1.5*run.DAY <= pd.Timestamp(r[key]) < cutoff:
                raise ValueError("Missed deadline")
    return records


def load(folder, commit, digest):
    return run.base.archive._catalog(folder, 2024, commit, digest)


def pair(bundle, folder, i, r):
    return run.evaluate(bundle, folder, i, r, load, START, 49, 942000)


def execute(bundle, folder, output, workers):
    rows = schedule()
    if not (folder/(REFERENCE+"-2024.catalog")).exists():
        load(folder, REFERENCE, DIGEST)
    run.run_panel(bundle, folder, output, workers, rows, pair, PIN)


def rebuild(folder):
    old = history.vintage(folder)
    regional, local, original = run.base.refit(old, old["T_test"])
    trees = run.base.model.train(old, regional)
    return history.update(folder, old, regional, local, original, trees, START, CUTOFF)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh destination path")
    execute(rebuild(args.archive), args.archive, args.output, args.workers)
