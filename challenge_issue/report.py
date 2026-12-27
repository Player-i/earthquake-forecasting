"""Offline verification and paired issue-month summaries for the seven-day task."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT/"results/challenge_issue"
BASES = ("regional", "adaptive", "refit_regional", "refit_adaptive")
RIVALS = tuple(k+suffix for k in BASES for suffix in ("", "_online"))
SOURCES = ["challenge_issue/PROTOCOL.md", "challenge_issue/run.py", "challenge_issue/report.py",
           "challenge_rolling/run.py", "challenge_replication/refit.py", "forecast_v54/confirmation.csv",
           "forecast_v54/releases.csv"]
FILES = ["weeks.csv", "revisions.csv", "fit.json", "summary.csv", "report_changes.csv"]


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return pd.read_csv(path, float_precision="round_trip")


def verify(rows, meta):
    schedule = ROOT/"forecast_v54/confirmation.csv"
    expected = read(schedule)
    if digest(schedule) != meta["schedule_sha256"] or len(rows) != 38 or not (
            rows.issue.equals(expected.issue) and rows.snapshot.equals(expected.utc)):
        raise ValueError("Schedule mismatch")
    if not expected.revision_sha256.eq(meta["reference_sha256"]).all():
        raise ValueError("Reference mismatch")
    issue = pd.to_datetime(rows.issue, utc=True)
    stamp = pd.to_datetime(rows.snapshot, utc=True)
    latest = pd.to_datetime(rows.latest_origin, utc=True, format="mixed")
    closed = (stamp - pd.Timestamp("2026-01-01", tz="UTC")) // pd.Timedelta(days=30)
    if (not ((latest < stamp) & (stamp < issue) & (issue-stamp <= pd.Timedelta(hours=36))).all()
            or not issue.diff()[1:].ge(pd.Timedelta(days=7)).all()
            or not np.array_equal(closed, rows.closed_blocks)):
        raise ValueError("Invalid historical cutoff")
    values = rows.drop(columns=["issue","snapshot","latest_origin"])
    if (not np.isfinite(values.to_numpy()).all() or (rows.events < 0).any() or
            (rows.events % 1).any() or (rows.feedback_n > rows.history_2026).any() or
            (rows.max_cell_error > .001).any()):
        raise ValueError("Invalid reports, exposure or integration")
    prior = meta["prior"]
    for key in (*BASES, "v510", "repeat"):
        n = rows.feedback_n + (0 if key.startswith("refit_") else prior["n"])
        s = ((200+n)/(200+rows[key+"_feedback"])).clip(.6, 1.5)
        np.testing.assert_allclose(rows[key+"_scale"], s, rtol=0., atol=1.e-12)
        exposure = rows[key+"_exposure"]
        if (exposure <= 0).any():
            raise ValueError("Nonpositive expected report count")
        if key in BASES:
            corrected = rows[key]+rows.events*np.log(s)-(s-1.)*exposure
            np.testing.assert_allclose(rows[key+"_online"], corrected, atol=1.e-10, rtol=0.)
        else:
            corrected = rows.regional_reward+rows.log_multiplier+rows.events*np.log(s)-exposure
            np.testing.assert_allclose(rows[key], corrected, atol=1.e-10, rtol=0.)
    np.testing.assert_allclose(rows.regional_reward-rows.regional_exposure,
                               rows.regional, atol=1.e-10, rtol=0.)
    inactive = rows[rows.events.eq(0)]
    for key in (*BASES, "v510", "repeat"):
        np.testing.assert_allclose(inactive[key], -inactive[key+"_exposure"], atol=1.e-10)


def summary(rows):
    fields = ["events", "v510", "repeat", *RIVALS]
    groups = rows.groupby(rows.issue.str[:7], sort=True)[fields].sum().to_numpy()
    total = groups.sum(axis=0)
    if len(groups) != 9:
        raise ValueError("Expected February through October")
    n, v, repeat = total[:3]

    def ratio(x, column=1):
        if (x[...,0] <= 0).any():
            raise ValueError("No events")
        g = np.exp((x[...,column,None]-x[...,3:])/x[...,0,None])
        return np.concatenate([g, g.min(axis=-1, keepdims=True)], axis=-1)

    idx = np.random.default_rng(1).integers(len(groups), size=(2000, len(groups)))
    low, high = np.percentile(ratio(groups[idx].sum(axis=1)), [2.5,97.5], axis=0)
    deleted = ratio(total-groups)
    best = RIVALS[np.argmax(total[3:])]
    scores = np.r_[total[3:], total[3:].max()]
    # The count contribution is Poisson up to the shared factorial constant.
    # Conditional on count, the remaining likelihood concerns time and cell.
    def count_score(e):
        return float((rows.events*np.log(e)-e).sum())

    m = rows.v510_exposure
    exposure = []
    for key in (*RIVALS, best):
        name = key.removesuffix("_online")
        q = rows[name+"_exposure"]
        exposure.append(q if name == key else q*rows[name+"_scale"])
    count = count_score(m)-np.array([count_score(e) for e in exposure])
    return pd.DataFrame(dict(reference=[*RIVALS, "best_of_eight"], best_rival=best,
                             issues=len(rows), quiet=int((rows.events == 0).sum()), events=int(n),
                             v510_nats=v, rival_nats=scores, gain=ratio(total),
                             repeat_gain=ratio(total,2), low=low, high=high,
                             v510_expected=m.sum(), rival_expected=[e.sum() for e in exposure],
                             count_delta_nats=count, conditional_delta_nats=v-scores-count,
                             deletion_min=deleted.min(0), deletion_max=deleted.max(0),
                             assessment_se_per_report=np.sqrt(rows.v510_mc_var.sum())/n))


def changes(rows, revisions):
    for cutoff in (2., 2.5, 3.):
        panel = revisions[revisions.threshold == cutoff]
        if not panel.issue.reset_index(drop=True).equals(rows.issue):
            raise ValueError("Mismatched issue dates in revision audit")
    if (len(revisions) != 114 or
            not (revisions.current == revisions.shared+revisions.current_only).all() or
            not (revisions.revised == revisions.shared+revisions.missing).all() or
            not (revisions.missing_precommit <= revisions.missing).all() or
            not (revisions.unchanged <= revisions.shared).all()):
        raise ValueError("Invalid revision audit")
    return revisions.drop(columns="issue").groupby("threshold", as_index=False).sum()


def report(folder=DEFAULT, write=False):
    rows = read(folder/"weeks.csv")
    meta = json.loads((folder/"fit.json").read_text())
    verify(rows, meta)
    pairs = summary(rows)
    by_threshold = changes(rows, read(folder/"revisions.csv"))
    for path, table in [("summary.csv", pairs), ("report_changes.csv", by_threshold)]:
        if write:
            table.to_csv(folder/path, index=False, mode="x")
        else:
            pd.testing.assert_frame_equal(table, read(folder/path), rtol=1.e-11, atol=1.e-11)
    manifest = dict(sources={s:digest(ROOT/s) for s in SOURCES},
                    outputs={p:digest(folder/p) for p in FILES})
    if write:
        with (folder/"manifest.json").open("x") as f:
            json.dump(manifest, f, sort_keys=True, indent=2)
            f.write("\n")
    elif json.loads((folder/"manifest.json").read_text()) != manifest:
        raise ValueError("Changed sources or outputs")
    return pairs, by_threshold


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", default=DEFAULT, type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    for table in report(args.folder, args.write):
        print(table.to_string(index=False))
