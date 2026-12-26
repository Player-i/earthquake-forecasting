"""Recompute paired likelihood comparisons from aggregate, offline weekly data."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from challenge_issue import report as old
from forecast_v511 import run as count

ROOT = old.ROOT
DEFAULT = ROOT/"results/v5.14"
SOURCES = ["forecast_v514/"+p for p in ("PROTOCOL.md", "ARCHIVE.md", "manifest.csv",
           "verify_releases.py", "history.py", "run.py", "report.py")]
SOURCES += ["challenge_issue/run.py", "challenge_issue/report.py", "forecast_v511/run.py",
            "challenge_replication/refit.py", "challenge_rolling/run.py", "forecast_v54/releases.csv",
            "forecast_v52/cells.py", "forecast_v52/queries.py", "forecast_v54/archive.py"]
BROKEN_WEEK = "2025-02-23"
STUDIES = ("all", "intact")


def validate(w, meta):
    path = ROOT/"forecast_v514/manifest.csv"
    if old.digest(path) != meta["manifest"] or len(w) != 94:
        raise ValueError("Wrong manifest or incomplete pairs")
    schedule = old.read(path).iloc[4:-1].reset_index(drop=True)
    return verify_panel(w, meta, schedule, 2025, "2025-01-31T00:00:01Z", 941000)


def verify_panel(w, meta, schedule, year_start, available, seed):
    size = len(schedule)
    if len(w) != 2*size:
        raise ValueError("Incomplete panel")
    prior = meta["annual_state"]
    for key, year in [("original", 2014), ("updated", year_start)]:
        fit = meta["fits"][key]
        end = pd.Timestamp(year=year, month=1, day=1)
        if pd.Timestamp(fit["fit_end_exclusive"]) != end or pd.Timestamp(fit["max_origin"]) >= end:
            raise ValueError("Invalid fit horizon")
    issue = pd.to_datetime(w.issue, utc=True)
    stamp = pd.to_datetime(w.snapshot, utc=True)
    latest = pd.to_datetime(w.latest_origin, utc=True, format="mixed")
    cutoff = issue-pd.to_timedelta(w.side.eq("early").astype(int), unit="D")
    if not ((latest < stamp) & (stamp < cutoff) & (cutoff-stamp <= pd.Timedelta(hours=36))
            & (stamp >= pd.Timestamp(available))).all():
        raise ValueError("Release deadline")
    blocks = (stamp-pd.Timestamp(f"{year_start}-01-01", tz="UTC"))//pd.Timedelta(days=30)
    if not np.array_equal(blocks, w.closed_blocks) or (w.feedback_n > w.history).any():
        raise ValueError("Invalid closed feedback")
    for side, key in [("early", "early_utc"), ("late", "utc")]:
        v = w[w.side.eq(side)].reset_index(drop=True)
        if (not v.issue.equals(schedule.issue) or not v.snapshot.equals(schedule[key])
                or not np.array_equal(v.assessment_seed, seed+np.arange(size))
                or not np.array_equal(v.check_seed, seed+100000+np.arange(size))):
            raise ValueError("Pair order or seeds")
    if (w.groupby("issue")[["events","prior_week_revised"]].nunique() != 1).any().any():
        raise ValueError("Unmatched target")
    num = w.drop(columns=["issue","side","snapshot","latest_origin"])
    if (not np.isfinite(num.to_numpy()).all() or (w.events < 0).any() or (w.events % 1).any()
            or not w.max_cell_error.between(0, .001).all()
            or (w.prior_week_missing_precommit > w.prior_week_missing).any()
            or (w.prior_week_missing > w.prior_week_revised).any()
            or not np.array_equal(w.controls, np.maximum(1, np.rint(128*w.regional_exposure)))):
        raise ValueError("Invalid reports or integration")
    for k in (*old.BASES, *count.KEYS):
        n = w.feedback_n + (0 if k.startswith("refit_") else prior["n"])
        s = ((200+n)/(200+w[k+"_feedback"])).clip(.6, 1.5)
        np.testing.assert_allclose(s, w[k+"_scale"], atol=1e-12, rtol=0)
        m = w[k+"_exposure"]
        if (m <= 0).any():
            raise ValueError("Invalid exposure")
        if k in old.BASES:
            adjusted = w[k]+w.events*np.log(s)-(s-1)*m
            np.testing.assert_allclose(adjusted, w[k+"_online"], atol=1e-9, rtol=0)
        quiet = w.events.eq(0)
        np.testing.assert_allclose(w.loc[quiet,k], -m[quiet], atol=1e-9, rtol=0)
    if (w.check_exposure <= 0).any() or (w.check_mc_var < 0).any():
        raise ValueError("Check assessment")
    np.testing.assert_allclose(w.check, w.v510+w.v510_exposure-w.check_exposure, atol=1e-9, rtol=0)
    np.testing.assert_allclose(w.regional, w.regional_reward-w.regional_exposure, atol=1e-9, rtol=0)
    return count.ablate(w)


def indices(n):
    starts = np.random.default_rng(1).integers(n, size=(2000,(n+1)//2))
    return ((starts[:,:,None]+np.arange(2)) % n).reshape(2000,-1)[:,:n]


def compare(panel, study):
    w = panel if study == "all" else panel[panel.issue.ne(BROKEN_WEEK)]
    early, late = [w[w.side.eq(side)].reset_index(drop=True) for side in ("early","late")]
    if not early.events.equals(late.events) or not early.issue.equals(late.issue):
        raise ValueError("Mismatched cases")
    n = len(early)
    month = early.issue.str[:7].to_numpy()
    draws = np.zeros((2000,n), dtype=int)
    np.add.at(draws, (np.arange(2000)[:,None], indices(n)), 1)
    masks = np.vstack([np.ones(n), draws, month[None,:] != np.unique(month)[:,None]])
    events = masks @ early.events.to_numpy()
    keep = events > 0
    if not keep[0] or not keep[2001:].all():
        raise ValueError("Empty panel or deletion")
    results = []

    def contrast(name, left, lhs, right, rhs, interaction=False):
        def totals(frame, arm):
            choices = list(old.RIVALS) if arm == "best" else [arm]
            ll = masks @ frame[choices].to_numpy()
            selected = ll.argmax(axis=1)
            winner = choices[selected[0]]
            col = winner.removesuffix("_online")
            m = frame[col+"_exposure"].to_numpy()
            if col != winner:
                m = m*frame[col+"_scale"].to_numpy()
            return ll.max(axis=1), winner, m

        a, model, expected = totals(left, lhs)
        b, reference, baseline = totals(right, rhs)
        diff = a-b
        def contribution(x, y):
            return float((early.events*np.log(x/y)-(x-y)).sum())
        counts = contribution(expected, baseline)
        if interaction:
            x, _, mx = totals(left, "refit_adaptive")
            y, _, my = totals(right, "refit_adaptive")
            diff -= x-y
            counts -= contribution(mx, my)
        gain = np.exp(diff[keep]/events[keep])
        nd = int(keep[1:2001].sum())
        lo, hi = np.percentile(gain[1:1+nd], [2.5,97.5])
        omit = gain[1+nd:]
        results.append(dict(panel=study, contrast=name, model=model, reference=reference,
                            issues=n, events=int(events[0]), expected=expected.sum(),
                            reference_expected=baseline.sum(), delta_nats=diff[0],
                            count_nats=counts, conditional_nats=diff[0]-counts,
                            gain=gain[0], low=lo, high=hi, excluded_draws=2000-nd,
                            leave_min=omit.min(), leave_max=omit.max()))

    for k in ("v510", "repeat", "check", "fixed_095", "unscaled", "refit_adaptive"):
        contrast("late_vs_early", late, k, early, k)
    contrast("relative_to_refit_adaptive", late, "v510", early, "v510", interaction=True)
    for side, frame in [("early",early),("late",late)]:
        for ref in ("fixed_095","unscaled","best"):
            contrast(side, frame, "v510", frame, ref)
    return pd.DataFrame(results)


def report(folder=DEFAULT, write=False):
    w = validate(old.read(folder/"weeks.csv"), json.loads((folder/"run.json").read_text()))
    return publish(folder, w, write, STUDIES, SOURCES)


def publish(folder, w, write, studies, sources):
    summary = pd.concat([compare(w, p) for p in studies], ignore_index=True)
    ablations = w[["issue","side","events","fixed_095","unscaled","fixed_095_exposure",
                   "unscaled_exposure","v510_vs_fixed_095","v510_vs_unscaled"]]
    tables = {"summary.csv":summary, "ablations.csv":ablations}
    for path, frame in tables.items():
        if write:
            frame.to_csv(folder/path, mode="x", index=False)
        else:
            pd.testing.assert_frame_equal(frame, old.read(folder/path), rtol=1e-10, atol=1e-10)
    hashes = dict(sources={p:old.digest(ROOT/p) for p in sources},
                  outputs={p:old.digest(folder/p) for p in ("weeks.csv","run.json",*tables)})
    if write:
        with (folder/"checksums.json").open("x") as out:
            json.dump(hashes, out, sort_keys=True, indent=2)
            out.write("\n")
    elif json.loads((folder/"checksums.json").read_text()) != hashes:
        raise ValueError("Source or outputs changed")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=DEFAULT)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    print(report(args.folder, args.write).to_string(index=False))
