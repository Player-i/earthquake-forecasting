"""Use the published delay rate with the original spatial distribution."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import pandas as pd

from . import archive, confirmation, metrics, replay

MANIFEST = "eba6a6e5f0e119f19c8b149d253bec03e0f8ffb1852fa3575334d37767c42911"


def combine(ledger):
    """For rate N and conditional map p, the score of N*p is additive."""
    keys = ["sequence", "date", "n"]
    base = ledger[ledger.model == "base"].set_index(keys).sort_index()
    rate = ledger[ledger.model == "delay"].set_index(keys).sort_index()
    if base.empty or not base.index.is_unique or not base.index.equals(rate.index):
        raise ValueError("Mismatched parent forecasts")
    child = rate.assign(model="count_only", spatial=base.spatial,
                        full=rate["count"] + base.spatial)
    return pd.concat([base, rate, child]).reset_index()


def schedule():
    raw = (archive.ROOT / "complement.csv").read_text(encoding="ascii")
    if sha256(raw.encode()).hexdigest() != MANIFEST:
        raise ValueError("Unexpected complement calendar")
    rows = list(csv.DictReader(raw.splitlines()))
    dates = [f"{y}-{m:02}-{d:02}" for y in (2023, 2024, 2025)
             for m in range(2, 13) for d in (13, 27)]
    if [r["issue"] for r in rows] != dates:
        raise ValueError("Unexpected issue dates")
    occupied = {pd.Timestamp(s) + j*archive.DAY for s in
                archive.ISSUES + list(confirmation.ISSUES) for j in range(7)}
    for r in rows:
        start, stamp = pd.Timestamp(r["issue"], tz="UTC"), pd.Timestamp(r["utc"])
        if not start - pd.Timedelta(hours=36) <= stamp < start:
            raise ValueError("Unavailable snapshot")
        days = {start.tz_localize(None) + j*archive.DAY for j in range(7)}
        if occupied & days:
            raise ValueError("Overlapping dates")
        occupied.update(days)
    return rows


def run(data, output):
    if output.exists():
        raise FileExistsError(output)
    data.mkdir(parents=True, exist_ok=True)
    root = archive.ROOT
    error, added, configs = confirmation.frozen(root.parent / "results/v5.4/releases/calibration.json")
    widths = sorted(set(v["width"] for v in configs.values()))
    bg = archive._manifest("background.csv")[0]
    background = archive._catalog(data, 2017, bg["commit"], bg["sha256"])
    # The last two target days of each Dec 27 forecast fall in a new annual file.
    # Use the same reference for each origin year as in the original two runs.
    annual = {int(r["issue"][:4]): r for r in archive._manifest("releases.csv")
              if r["issue"] >= archive.FIRST_TEST}
    annual[2026] = confirmation.schedule()[0]
    reference = pd.concat([archive._catalog(data, y, r["revision"], r["revision_sha256"])
                           for y, r in annual.items()], ignore_index=True)
    panels = []
    for r in schedule():
        start = pd.Timestamp(r["issue"], tz="UTC")
        if r["revision"] != annual[start.year]["revision"]:
            raise ValueError("Reference mismatch")
        current = archive._catalog(data, start.year, r["commit"], r["sha256"])
        early = archive._events(current, start - 30*archive.DAY, pd.Timestamp(r["utc"]), start)
        targets = archive._events(reference, start, start + 7*archive.DAY, start, targets=True)
        panel = archive.Release(r["issue"], early, None, targets)
        panels.append(replay.window(panel, background, error, added, widths))
    daily, comparisons = [], []
    for m, h in replay.TASKS:
        ledger, _ = replay.score(panels, m, h, configs[f"M{m}_{h}d"])
        combined = combine(ledger)
        daily.append(combined.assign(cutoff=m, horizon=h))
        for ref in ("base", "delay"):
            table = metrics.summary(combined, ref)
            comparisons.append(table[table.model == "count_only"].assign(cutoff=m, horizon=h))
    summary = pd.concat(comparisons)
    output.mkdir(parents=True)
    pd.concat(daily).to_csv(output / "daily.csv", index=False, float_format="%.15g")
    summary.to_csv(output / "summary.csv", index=False)
    sources = ["count_only.py", "complement.csv", "COUNT_ONLY.md", "releases.csv",
               "confirmation.py", "confirmation.csv", "background.csv", "kernel.py",
               "archive.py", "response.py", "delay.py", "replay.py", "metrics.py"]
    record = dict(calibration_sha256=confirmation.CALIBRATION, weeks=len(panels),
                  sources={f: sha256((root / f).read_bytes()).hexdigest() for f in sources},
                  outputs={f.name: sha256(f.read_bytes()).hexdigest() for f in output.iterdir()})
    (output / "manifest.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    run(args.data, args.output)
