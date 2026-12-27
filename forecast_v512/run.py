"""Rebuild all models, replicate 38 weekly forecasts and extend to November."""
import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from challenge_issue import run as replay, report as original
from forecast_v511 import run as paired
from .verify_november import DIGEST

SCHEDULE = Path(__file__).with_name("nov.csv")


def rebuild(work, folder):
    replay.transfer.model.transfer.inputs(work)
    old, plain, local = replay.parent.fit_bases(work, replay.model.NAME)
    prior = replay.extension.extend(old, folder)
    fresh, adaptive, details = replay.refit(prior, prior["T_end"])
    fits = (plain, local, fresh, adaptive)
    trees = replay.model.train(old, plain)
    state = replay.historical(prior, fits, trees)
    return prior, fits, trees, state, details


def predict(bundle, folder, schedule, offset):
    prior, fits, trees, state, _ = bundle
    rev, digest = replay.transfer.REVISION, replay.transfer.DIGEST
    reference = replay.archive._catalog(folder, 2026, rev, digest)
    rows, audit = [], []
    for i, r in enumerate(schedule, offset):
        print("Replaying", i, r["issue"], flush=True)
        issue = pd.Timestamp(r["issue"], tz="UTC")
        stamp = pd.Timestamp(r["utc"])
        if not issue - 36*pd.Timedelta(hours=1) <= stamp < issue:
            raise ValueError("Missed historical deadline")
        if (r["revision"], r["revision_sha256"]) != (rev, digest):
            raise ValueError("Wrong reference")
        current = replay.archive._catalog(folder, 2026, r["commit"], r["sha256"])
        data = replay.append_snapshot(prior, current, stamp, issue)
        fixed, arms = replay.rates(data, fits, trees, state, stamp, i)
        labels = replay.eligible(reference, issue, issue+7*replay.DAY, 3.)
        if current.eid.isin(labels.index).any():
            raise ValueError("Previously observed target ID")
        row = dict(issue=r["issue"], snapshot=r["utc"], **fixed)
        rows.append(replay.score(row, arms, labels, trees))
        audit.extend(replay.changes(current, reference, issue, stamp))
    return pd.DataFrame(rows), pd.DataFrame(audit)


def replication(rows, audit):
    expected = original.read(original.DEFAULT/"weeks.csv")
    pd.testing.assert_frame_equal(audit, original.read(original.DEFAULT/"revisions.csv"),
                                  check_exact=True)
    if not rows.columns.equals(expected.columns):
        raise ValueError("Changed ledger fields")
    checks = []
    for key in rows.columns:
        a, b = rows[key], expected[key]
        if b.dtype.kind != "f":
            pd.testing.assert_series_equal(a, b, check_exact=True)
            err = 0.
        else:
            np.testing.assert_allclose(a, b, atol=1.e-7, rtol=1.e-8, equal_nan=False)
            err = float((a-b).abs().max())
        checks.append(dict(field=key, issues=len(rows), max_abs_difference=err))
    return pd.DataFrame(checks)


def execute(bundle, folder, output):
    if original.digest(SCHEDULE) != DIGEST:
        raise ValueError("Changed schedule")
    paired.verify()
    earlier = replay.confirmation.schedule()
    checks = replication(*predict(bundle, folder, earlier, 0))
    print("Replication passed", checks.max_abs_difference.max(), flush=True)
    with SCHEDULE.open() as f:
        rows, audit = predict(bundle, folder, list(csv.DictReader(f)), len(earlier))
    meta = dict(schedule_sha256=DIGEST, reference_sha256=replay.transfer.DIGEST,
                prior=bundle[3], assessment_seeds=list(range(931038, 931043)),
                fit_input_sha256=bundle[4]["csv_sha256"])
    output.mkdir(parents=True, exist_ok=False)
    for name, table in [("weeks", rows), ("revisions", audit), ("replay", checks)]:
        table.to_csv(output/(name+".csv"), index=False)
    (output/"run.json").write_text(json.dumps(meta, indent=2, sort_keys=True,
                                              allow_nan=False)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh output directory")
    args.archive.mkdir(parents=True, exist_ok=True)
    execute(rebuild(os.environ["QUAKE_WORKDIR"], args.archive), args.archive, args.output)
