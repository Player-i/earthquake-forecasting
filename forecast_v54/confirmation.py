"""Score new 2026 weeks with the *saved* calibration from 2018, 2020–22."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import archive, delay, replay, response

CALIBRATION = "ee4097a85575cca562c576c07f57fea2d13385d487f771eb7bfc1776d2b73ac7"
MANIFEST = "a836e2ed28805b7556e3d14843691aa9a5828d284033d7e0dff925b5ced0fe81"
ISSUES = pd.date_range("2026-02-01", "2026-10-25", freq="7D").strftime("%Y-%m-%d")


def frozen(path):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != CALIBRATION:
        raise ValueError("Expected the original release model")
    model = json.loads(raw)
    params = model["revisions"]
    estimates = {}
    for row in params["estimates"]:
        group = row["group"]
        key = tuple(group[k] for k in response.FIELDS if k in group)
        weights = np.asarray(row["weights"])
        moments = weights * np.square(row["sigma_km"])
        estimates[key] = response.Estimate(np.asarray(row["counts"]), weights, moments)
    error = response.Response(estimates, params["training_pairs"], params["clipped"])
    added = np.array([[row[key] for row in model["backfill"]]
                      for key in ("early_mass", "later_only_mass")])
    np.testing.assert_allclose(delay._multipliers(added), [r["factor"] for r in model["backfill"]])
    return error, added, model["tasks"]


def schedule():
    raw = (archive.ROOT / "confirmation.csv").read_text(encoding="ascii")
    if sha256(raw.encode()).hexdigest() != MANIFEST:
        raise ValueError("Unexpected weekly manifest")
    rows = list(csv.DictReader(raw.splitlines()))
    if [r["issue"] for r in rows] != [s for s in ISSUES if s != "2026-04-19"]:
        raise ValueError("Incomplete weekly calendar")
    if len({(r["revision"], r["revision_utc"], r["revision_sha256"]) for r in rows}) != 1:
        raise ValueError("Mixed reference releases")
    for r in rows:
        start = pd.Timestamp(r["issue"], tz="UTC")
        if not start - pd.Timedelta(hours=36) <= pd.Timestamp(r["utc"]) < start:
            raise ValueError("Snapshot outside allowed window")
        if pd.Timestamp(r["revision_utc"]) <= start + 7*archive.DAY:
            raise ValueError("Reference predates target window")
    return rows


def run(data, output):
    if output.exists():
        raise FileExistsError(output)
    data.mkdir(parents=True, exist_ok=True)
    calibration = archive.ROOT.parent / "results/v5.4/releases/calibration.json"
    error, added, configs = frozen(calibration)
    widths = sorted(set(v["width"] for v in configs.values()))
    bg = archive._manifest("background.csv")[0]
    background = archive._catalog(data, 2017, bg["commit"], bg["sha256"])
    rows = schedule()
    reference = archive._catalog(data, 2026, rows[0]["revision"], rows[0]["revision_sha256"])
    panels = []
    for row in rows:
        start = pd.Timestamp(row["issue"], tz="UTC")
        current = archive._catalog(data, 2026, row["commit"], row["sha256"])
        early = archive._events(current, start - 30*archive.DAY, pd.Timestamp(row["utc"]), start)
        targets = archive._events(reference, start, start + 7*archive.DAY, start, targets=True)
        released = archive.Release(row["issue"], early, None, targets)
        panels.append(replay.window(released, background, error, added, widths))
    daily, comparisons = [], []
    for m, h in replay.TASKS:
        ledger, table = replay.score(panels, m, h, configs[f"M{m}_{h}d"])
        daily.append(ledger.assign(cutoff=m, horizon=h))
        comparisons.append(table.assign(cutoff=m, horizon=h))
    summary = pd.concat(comparisons)
    output.mkdir(exist_ok=False, parents=True)
    pd.concat(daily).to_csv(output / "daily.csv", index=False, float_format="%.15g")
    summary.to_csv(output / "summary.csv", index=False)
    sources = ["confirmation.py", "confirmation.csv", "CONFIRMATION.md", "background.csv",
               "archive.py", "kernel.py", "response.py", "delay.py", "replay.py", "metrics.py"]
    record = dict(calibration_sha256=CALIBRATION, weeks=len(panels),
                  sources={f: sha256((archive.ROOT / f).read_bytes()).hexdigest() for f in sources},
                  outputs={f.name: sha256(f.read_bytes()).hexdigest() for f in output.iterdir()})
    (output / "manifest.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    print(summary.query("reference == 'base'").to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    run(args.data, args.output)
