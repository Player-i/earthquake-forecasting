"""Reconstruct matched issue-time forecasts from the frozen 2025 archives."""
import argparse
import csv
import json
from hashlib import sha256
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

from .history import START, CUTOFF, append, base, train
from .verify_releases import DIGEST, REFERENCE

DAY = base.DAY
SCHEDULE = Path(__file__).with_name("manifest.csv")
PIN = "c9192490f0a5362e31629c8c40dc0737a868691d55e2e63bc03355dcede4b2ea"


def schedule():
    if sha256(SCHEDULE.read_bytes()).hexdigest() != PIN:
        raise ValueError("Changed release manifest")
    with SCHEDULE.open() as stream:
        rows = list(csv.DictReader(stream))[4:-1]
    dates = pd.date_range("2025-02-02", "2025-12-21", freq="7D", tz="UTC")
    for date, r in zip(dates, rows, strict=True):
        if (r["issue"] != str(date.date()) or r["revision"] != REFERENCE
                or r["revision_sha256"] != DIGEST or pd.Timestamp(r["revision_utc"]) <= date+7*DAY):
            raise ValueError("Mismatched date or reference")
        for prefix, cutoff in (("",date), ("early_",date-DAY)):
            stamp = pd.Timestamp(r[prefix+"utc"])
            if not max(CUTOFF, cutoff-1.5*DAY) <= stamp < cutoff:
                raise ValueError("Unavailable snapshot")
    return rows


def forecast(bundle, current, stamp, issue, i, year_start=START, offset=61, seed0=941000):
    prior, ids, fits, trees, state, _ = bundle
    if (current.origin >= stamp).any() or ids.intersection(current.eid):
        raise ValueError("Invalid history")
    seen = base.eligible(current, year_start, stamp, 3.)
    data = append(prior, seen)
    start = (issue.tz_localize(None)-data["aux"])/DAY
    if (data["t"] >= start).any() or (np.diff(data["t"]) < 0).any():
        raise ValueError("Time order")
    data.update(T_test=start, T_end=start+7, test_idx=np.empty(0, dtype=int))
    arms = base.bases(data, fits)
    regional = arms["regional"]
    epoch = prior["T_end"]
    blocks = int((stamp-year_start)//(30*DAY))
    edges = epoch+30.*np.arange(blocks+1)
    if blocks < 1 or edges[-1] > epoch+(stamp-year_start)/DAY:
        raise ValueError("Invalid feedback period")
    n = int(((data["t"] >= epoch) & (data["t"] < edges[-1])).sum())
    row = dict(history=len(seen), closed_blocks=blocks, feedback_n=n,
               latest_origin=str(pd.Timestamp(data["time"][-1])),
               assessment_seed=seed0+i, check_seed=seed0+100000+i)
    for key, arm in arms.items():
        past = float(arm.expected_region(edges).sum())
        count = n
        if key in state["q"]:
            count += state["n"]
            past += state["q"][key]
        row[key+"_feedback"] = past
        row[key+"_scale"] = base.scale(count, past)
        row[key+"_exposure"] = float(arm.expected_region([start, start+7])[0])
    for key, seed in base.SEEDS.items():
        estimates = base.model.calibration(regional, trees, np.r_[edges, start], seed+offset)
        past = state["q"][key]+float(estimates.sum())
        row[key+"_feedback"] = past
        row[key+"_scale"] = base.scale(state["n"]+n, past)
    expected = row["regional_exposure"]
    draws = 128. if round(128*expected) else 1./expected
    for field, keys in (("assessment_seed", base.SEEDS), ("check_seed", ("check",))):
        q = base.parent.rows(regional, start, start+7, draws, row[field])
        if q.is_target.any() or not q.t.between(start, start+7, inclusive="left").all():
            raise ValueError("Assessment query")
        row["controls"] = len(q)
        g = base.model.predict(regional, q, trees)
        for key in keys:
            s = row[("v510" if key == "check" else key)+"_scale"]
            sample = q.L.to_numpy()*(s*g-1.)
            row[key+"_exposure"] = float(expected+sample.sum())
            row[key+"_mc_var"] = float(len(sample)*sample.var(ddof=1))
    return row, arms


def pair(bundle, folder, i, r):
    return evaluate(bundle, folder, i, r, snapshot, START, 61, 941000)


def evaluate(bundle, folder, i, r, load, year_start, offset, seed0):
    issue = pd.Timestamp(r["issue"], tz="UTC")
    prepared = []
    for side, prefix in (("early","early_"), ("late","")):
        stamp = pd.Timestamp(r[prefix+"utc"])
        current = load(folder, r[prefix+"commit"], r[prefix+"sha256"])
        row, arms = forecast(bundle, current, stamp, issue, i, year_start, offset, seed0)
        prepared.append((dict(issue=r["issue"], side=side, snapshot=r[prefix+"utc"], **row),
                         arms, current, stamp))
    reference = base.archive._catalog(folder, issue.year, r["revision"], r["revision_sha256"])
    labels = base.eligible(reference, issue, issue+7*DAY, 3.)
    if bundle[1].intersection(labels.index):
        raise ValueError("Label in annual inputs")
    result = []
    for row, arms, current, stamp in prepared:
        if current.eid.isin(labels.index).any():
            raise ValueError("Target ID in snapshot")
        base.score(row, arms, labels, bundle[3])
        row["check"] = row["v510"]+row["v510_exposure"]-row["check_exposure"]
        audit = base.changes(current, reference, issue, stamp)[-1]
        for k in ("current", "revised", "missing", "missing_precommit"):
            row["prior_week_"+k] = audit[k]
        result.append(row)
    print("Completed", r["issue"], flush=True)
    return result


def execute(bundle, folder, output, workers):
    rows = schedule()
    if not (folder/(REFERENCE+"-2025.catalog")).exists():
        base.archive._catalog(folder, 2025, REFERENCE, DIGEST)
    run_panel(bundle, folder, output, workers, rows, pair, PIN)


def run_panel(bundle, folder, output, workers, rows, task, pin):
    jobs = [(bundle, folder, i, r) for i, r in enumerate(rows)]
    if workers == 1:
        pairs = [task(*job) for job in jobs]
    else:
        with get_context("spawn").Pool(workers) as pool:
            pairs = pool.starmap(task, jobs, chunksize=1)
    ledger = pd.DataFrame([row for p in pairs for row in p])
    output.mkdir(exist_ok=False, parents=True)
    ledger.to_csv(output/"weeks.csv", index=False)
    meta = dict(annual_state=bundle[-2], fits=bundle[-1], manifest=pin)
    (output/"run.json").write_text(json.dumps(meta, allow_nan=False, sort_keys=True, indent=2)+"\n")


BROKEN = "bad4eac2ebeaf4dfd3058881dbc73b386de2bde4"
PREFIX = "a5471f6b7831be66f67cddfe768249175de12d7b330f22764762e2394ad41704"


def snapshot(folder, commit, digest):
    if commit != BROKEN:
        return base.archive._catalog(folder, 2025, commit, digest)
    from tempfile import TemporaryDirectory
    from urllib.request import urlopen
    path = folder/(commit+"-2025.catalog")
    if not path.exists():
        with urlopen(f"{base.archive.URL}/{commit}/SCEC_DC/2025.catalog", timeout=90) as f:
            raw = f.read()
        if sha256(raw).hexdigest() != digest:
            raise ValueError("Invalid download")
        path.write_bytes(raw)
    raw = path.read_bytes()
    complete = raw[:raw.rfind(b"\n")+1]
    if (sha256(raw).hexdigest() != digest or len(raw) != 86016
            or sha256(complete).hexdigest() != PREFIX):
        raise ValueError("Unexpected partial archive")
    with TemporaryDirectory() as tmp:
        (Path(tmp)/path.name).write_bytes(complete)
        return base.archive._catalog(Path(tmp), 2025, commit, PREFIX)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use an empty destination path")
    execute(train(args.archive), args.archive, args.output, args.workers)
