"""Reconstruct seven-day rate forecasts from pre-issue catalog snapshots."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from challenge_replication import refit as model
from challenge_rolling.run import refit
from forecast_external import transfer
from forecast_v52.catalog import order_ties
from forecast_v52.cells import mass
from forecast_v52.queries import snap
from forecast_v54 import archive, confirmation
from forecast_v59 import extension

parent = model.parent
SEEDS = {"v510": 5100, "repeat": 6100}
DAY = pd.Timedelta(days=1)


def eligible(frame, start, end, cutoff):
    """Common raw floor, integer-cell observation rule and UTC milliseconds."""
    q = frame.loc[(frame.mag >= 2.) & frame.lat.between(32., 37.)
                  & frame.lon.between(-122., -114.)].copy()
    q["origin"] = q.origin.dt.round("ms")
    q["m"] = np.floor(q.mag/.1 + .5)*.1
    return q.loc[(q.m >= cutoff) & (q.origin >= start) & (q.origin < end)].set_index("eid")


def changes(current, revised, issue, stamp):
    """Check report availability in the week ending at the issue."""
    rows = []
    for cutoff in (2., 2.5, 3.):
        a, b = (eligible(x, issue-7*DAY, issue, cutoff) for x in (current, revised))
        shared = a.join(b, lsuffix="_a", rsuffix="_b", how="inner", validate="one_to_one")
        shifted = (shared.lat_a != shared.lat_b) | (shared.lon_a != shared.lon_b)
        timing = shared.origin_a != shared.origin_b
        marks = shared.m_a != shared.m_b
        missing = b.loc[~b.index.isin(a.index)]
        rows.append(dict(issue=str(issue.date()), threshold=cutoff, current=len(a),
                         revised=len(b), shared=len(shared), missing=len(missing),
                         missing_precommit=int((missing.origin < stamp).sum()),
                         current_only=len(a)-len(shared), shifted=int(shifted.sum()),
                         time_change=int(timing.sum()), mag_change=int(marks.sum()),
                         unchanged=int((~(shifted | timing | marks)).sum())))
    return rows


def append_snapshot(prior, current, stamp, issue):
    """A forecast history cannot receive any event from the target week."""
    if not stamp < issue or (current.origin >= stamp).any():
        raise ValueError("Invalid current snapshot")
    year = pd.Timestamp("2026-01-01", tz="UTC")
    seen = eligible(current, year, stamp, 3.)
    time = seen.origin.dt.tz_convert(None)
    aux = pd.Timestamp(prior["aux"])
    added = order_ties(dict(time=time.to_numpy(), t=((time-aux)/DAY).to_numpy(),
                            la=seen.lat.to_numpy(), lo=seen.lon.to_numpy(), m=seen.m.to_numpy()))
    data = {k: np.r_[prior[k], added[k]] for k in added}
    a = float((issue.tz_convert(None)-aux)/DAY)
    if not (data["t"] < a).all() or (np.diff(data["t"]) < 0).any():
        raise ValueError("Bad issue history")
    return dict(prior, **data, T_test=a, T_end=a+7., test_idx=np.empty(0, dtype=int))


def bases(data, fits):
    plain, local, fresh, adaptive = fits
    return {"regional": parent.make_base(data, plain),
            "adaptive": parent.adaptive.AdaptiveBase(data, local),
            "refit_regional": parent.make_base(data, fresh),
            "refit_adaptive": parent.adaptive.AdaptiveBase(data, adaptive)}


def historical(prior, fits, trees):
    """Rebuild all 74 closed periods with the historical fits on pre-2026 data."""
    start, end = prior["T_test"], prior["T_end"]
    edges = np.r_[np.arange(start, end, 30.), end, end+1.]
    arms = bases(prior, fits)
    q = {k: float(v.expected_region(edges[:-1]).sum()) for k, v in arms.items()
         if not k.startswith("refit_")}
    for label, seed in SEEDS.items():
        q[label] = float(model.calibration(arms["regional"], trees, edges, seed).sum())
    return dict(n=int((prior["t"] >= start).sum()), q=q)


def scale(n, exposure):
    return float(np.clip((200+n)/(200+exposure), .6, 1.5))


def rates(data, fits, trees, historical_state, stamp, ordinal):
    """Fix all rates, scales and integration points before seeing labels."""
    start, end = data["T_test"], data["T_end"]
    arms = bases(data, fits)
    base = arms["regional"]
    epoch = float((pd.Timestamp("2026-01-01")-data["aux"])/DAY)
    available = float((stamp.tz_convert(None)-data["aux"])/DAY)
    edges = epoch + np.arange(1+int((available-epoch)//30.))*30.
    if edges[-1] > available or available >= start or len(edges) < 2:
        raise ValueError("Invalid feedback interval")
    n = int(((base.t >= epoch) & (base.t < edges[-1])).sum())
    row = dict(history_2026=int((base.t >= epoch).sum()), closed_blocks=len(edges)-1,
               feedback_n=n, latest_origin=str(pd.Timestamp(data["time"][-1])))
    for key, arm in arms.items():
        past = float(arm.expected_region(edges).sum())
        count = n
        if key in historical_state["q"]:
            count += historical_state["n"]
            past += historical_state["q"][key]
        row[key+"_feedback"] = past
        row[key+"_scale"] = scale(count, past)
        row[key+"_exposure"] = float(arm.expected_region([start, end])[0])
    expected = row["regional_exposure"]
    draws = 128. if round(128*expected) else 1./expected
    q = parent.rows(base, start, end, draws, 931000+ordinal)
    if q.is_target.any() or not q.t.between(start, end, inclusive="left").all():
        raise ValueError("Invalid forward integration query")
    row["controls"] = len(q)
    g = model.predict(base, q, trees)
    for key, seed in SEEDS.items():
        # Calibration skips its final assessment interval. Append the issue
        # boundary so only the preceding complete 30-day blocks are used.
        estimates = model.calibration(base, trees, np.r_[edges, start], seed+74)
        past = historical_state["q"][key] + float(estimates.sum())
        s = scale(historical_state["n"]+n, past)
        row[key+"_feedback"], row[key+"_scale"] = past, s
        sample = q.L.to_numpy()*(s*g-1.)
        row[key+"_exposure"] = float(expected+sample.sum())
        row[key+"_mc_var"] = float(len(sample)*sample.var(ddof=1))
    return row, arms


def score(row, arms, labels, trees):
    """Query only the future times and cells, leaving all histories frozen."""
    base = arms["regional"]
    a = base.dat["T_test"]
    n = len(labels)
    t = ((labels.origin.dt.tz_convert(None)-base.dat["aux"])/DAY).to_numpy()
    la, lo = snap(labels.lat.to_numpy(), .001), snap(labels.lon.to_numpy(), .001)
    if not ((a <= t) & (t < a+7.)).all() or (base.t >= a).any():
        raise ValueError("Target outside the forecast week")
    row["events"] = n
    row["max_cell_error"] = 0.
    for key, arm in arms.items():
        reward = 0.
        if n:
            low, _ = mass(arm, t, la, lo, .001, 2, 6)
            high, _ = mass(arm, t, la, lo, .001, 4, 8)
            err = float(np.max(np.abs(np.log(low/high))))
            if err > .001:
                raise ValueError("Unresolved cell integral")
            row["max_cell_error"] = max(row["max_cell_error"], err)
            reward = float(np.log(high).sum())
        if key == "regional":
            row["regional_reward"] = reward
        s, q = row[key+"_scale"], row[key+"_exposure"]
        row[key] = reward-q
        row[key+"_online"] = reward+n*np.log(s)-s*q
    row["log_multiplier"] = 0.
    if n:
        query = parent.npp.features(base, t, la, lo, groups=("cat", "base", "loc"))
        query["t"], query["la"], query["lo"] = t, la, lo
        row["log_multiplier"] = float(np.log(model.predict(base, query, trees)).sum())
    for key in SEEDS:
        value = row["regional_reward"] + row["log_multiplier"]
        row[key] = value + n*np.log(row[key+"_scale"]) - row[key+"_exposure"]
    return row


def run(work, folder):
    transfer.model.transfer.inputs(work)
    source = confirmation.schedule()
    old, plain, local = parent.fit_bases(work, model.NAME)
    prior = extension.extend(old, folder)
    fresh, adaptive, details = refit(prior, prior["T_end"])
    fits = (plain, local, fresh, adaptive)
    trees = model.train(old, plain)
    state = historical(prior, fits, trees)
    reference = archive._catalog(folder, 2026, transfer.REVISION, transfer.DIGEST)
    ledgers, audits = [], []
    for i, r in enumerate(source):
        print("Issue", r["issue"], flush=True)
        if (r["revision"], r["revision_sha256"]) != (transfer.REVISION, transfer.DIGEST):
            raise ValueError("Wrong reference")
        issue, stamp = pd.Timestamp(r["issue"], tz="UTC"), pd.Timestamp(r["utc"])
        current = archive._catalog(folder, 2026, r["commit"], r["sha256"])
        data = append_snapshot(prior, current, stamp, issue)
        row, arms = rates(data, fits, trees, state, stamp, i)
        labels = eligible(reference, issue, issue+7*DAY, 3.)
        if current.eid.isin(labels.index).any():
            raise ValueError("Scored report ID in issue history")
        signed = dict(issue=r["issue"], snapshot=r["utc"], **row)
        ledgers.append(score(signed, arms, labels, trees))
        audits.extend(changes(current, reference, issue, stamp))
    meta = dict(fresh_fit=details, prior=state, alpha=[m.alpha_ for m in trees],
                schedule_sha256=confirmation.MANIFEST, reference_sha256=transfer.DIGEST)
    return pd.DataFrame(ledgers), pd.DataFrame(audits), meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh output directory")
    rows, audit, meta = run(os.environ["QUAKE_WORKDIR"], args.archive)
    args.output.mkdir(parents=True)
    rows.to_csv(args.output/"weeks.csv", index=False)
    audit.to_csv(args.output/"revisions.csv", index=False)
    (args.output/"fit.json").write_text(json.dumps(meta, sort_keys=True, indent=2,
                                                 allow_nan=False)+"\n")
