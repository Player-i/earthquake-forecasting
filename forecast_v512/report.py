"""Offline replay checks, exact paired week bootstrap and pooled sensitivity."""
import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd

from challenge_issue import report as old
from forecast_v511 import run as paired
from .verify_november import DIGEST

ROOT = old.ROOT
DEFAULT = ROOT/"results/v5.12"
INPUTS = ["weeks.csv", "revisions.csv", "replay.csv", "run.json"]
SOURCES = ["forecast_v512/"+p for p in ("PROTOCOL.md", "nov.csv", "run.py",
           "report.py", "verify_november.py")] + ["results/v5.11/manifest.json"]


def check(rows, meta, checks):
    schedule = ROOT/"forecast_v512/nov.csv"
    manifest = old.read(schedule)
    earlier = json.loads((old.DEFAULT/"fit.json").read_text())
    if (old.digest(schedule) != DIGEST or meta["schedule_sha256"] != DIGEST
            or not rows.issue.equals(manifest.issue) or not rows.snapshot.equals(manifest.utc)
            or not manifest.revision_sha256.eq(meta["reference_sha256"]).all()
            or meta["reference_sha256"] != earlier["reference_sha256"]
            or meta["assessment_seeds"] != list(range(931038, 931043))
            or meta["fit_input_sha256"] != earlier["fresh_fit"]["csv_sha256"]):
        raise ValueError("Wrong inputs or issue order")
    for k, q in earlier["prior"]["q"].items():
        np.testing.assert_allclose(meta["prior"]["q"][k], q, rtol=1e-8, atol=1e-7)
    if meta["prior"]["n"] != earlier["prior"]["n"]:
        raise ValueError("Wrong prior history")
    original = old.read(old.DEFAULT/"weeks.csv")
    if (list(checks.field) != list(original) or list(rows) != list(original)
            or not checks.issues.eq(len(original)).all()):
        raise ValueError("Incomplete replay")
    for k, difference in zip(checks.field, checks.max_abs_difference):
        bound = 0 if original[k].dtype.kind != "f" else 1e-7 + 1e-8*original[k].abs().max()
        if not 0 <= difference <= bound:
            raise ValueError("Replay outside tolerance")
    issue = pd.to_datetime(rows.issue, utc=True)
    stamp = pd.to_datetime(rows.snapshot, utc=True)
    latest = pd.to_datetime(rows.latest_origin, utc=True, format="mixed")
    end = pd.to_datetime(manifest.revision_utc, utc=True)
    blocks = (stamp-pd.Timestamp("2026-01-01", tz="UTC")) // pd.Timedelta(days=30)
    if (not ((latest < stamp) & (stamp < issue) & (issue-stamp <= pd.Timedelta(hours=36))
             & (issue+pd.Timedelta(days=7) < end)).all()
            or not np.array_equal(rows.closed_blocks, blocks)
            or not issue.diff().iloc[1:].eq(pd.Timedelta(days=7)).all()):
        raise ValueError("Invalid release or feedback deadline")
    values = rows.drop(columns=["issue", "snapshot", "latest_origin"])
    if (not np.isfinite(values.to_numpy()).all() or (rows.events < 0).any()
            or (rows.events % 1).any() or (rows.feedback_n > rows.history_2026).any()
            or not rows.max_cell_error.between(0., .001).all()
            or not np.array_equal(rows.controls, np.maximum(1, np.rint(128*rows.regional_exposure)))):
        raise ValueError("Invalid integration or events")
    for key in (*old.BASES, *paired.KEYS):
        n = rows.feedback_n + (0 if key.startswith("refit_") else meta["prior"]["n"])
        scale = ((200+n)/(200+rows[key+"_feedback"])).clip(.6, 1.5)
        np.testing.assert_allclose(rows[key+"_scale"], scale, rtol=0., atol=1e-12)
        m = rows[key+"_exposure"]
        if not (m > 0).all():
            raise ValueError("Invalid expected count")
        if key in old.BASES:
            corrected = rows[key]+rows.events*np.log(scale)-(scale-1.)*m
            np.testing.assert_allclose(rows[key+"_online"], corrected, rtol=0., atol=1e-10)
        quiet = rows.events.eq(0)
        np.testing.assert_allclose(rows.loc[quiet, key], -m[quiet], rtol=0., atol=1e-10)
    np.testing.assert_allclose(rows.regional, rows.regional_reward-rows.regional_exposure,
                               rtol=0., atol=1e-10)


def weekly(w):
    """Each row index is shared across all models, exposures and targets."""
    if len(w) != 5 or w.events.sum() == 0:
        raise ValueError("Need five issues and at least one report")
    fields = ["events", *paired.KEYS, *paired.BASELINES, *old.RIVALS]
    x = w[fields].to_numpy()
    total = x.sum(axis=0)
    samples = x[np.array(list(product(range(5), repeat=5)))].sum(axis=1)
    draws = samples[samples[:, 0] > 0]
    deleted = (total-x)[total[0] > x[:, 0]]
    rivals = [fields.index(k) for k in old.RIVALS]
    best = old.RIVALS[total[rivals].argmax()]
    records = []
    for k in paired.KEYS:
        for ref in (*paired.BASELINES, "best_of_eight", *old.RIVALS):
            def delta(a):
                rival = (a[..., rivals].max(axis=-1) if ref == "best_of_eight"
                         else a[..., fields.index(ref)])
                return a[..., fields.index(k)] - rival

            def gain(a):
                return np.exp(delta(a)/a[..., 0])

            selected = best if ref == "best_of_eight" else ref
            arm = selected.removesuffix("_online")
            m = w[arm+"_exposure"]
            if arm != selected:
                m = m*w[arm+"_scale"]
            if ref in paired.BASELINES:
                var = (w[k+"_scale"]-paired.BASELINES[ref])**2*w.raw_mc_var
            else:
                var = w[k+"_mc_var"]
            expected = w[k+"_exposure"]
            counts = (w.events*np.log(expected/m) - (expected-m)).sum()
            low, high = np.percentile(gain(draws), [2.5, 97.5])
            omit = gain(deleted)
            records.append(dict(model=k, reference=ref, selected=selected,
                                events=int(total[0]), expected=expected.sum(), reference_expected=m.sum(),
                                delta_nats=delta(total), count_delta_nats=counts,
                                conditional_delta_nats=delta(total)-counts,
                                gain=gain(total), low=low, high=high,
                                excluded_draws=len(samples)-len(draws),
                                leave_min=omit.min(), leave_max=omit.max(),
                                excluded_deletions=len(x)-len(omit),
                                paired_mc_se_nats_per_event=np.sqrt(var.sum())/total[0]))
    return pd.DataFrame(records)


def report(folder=DEFAULT, write=False):
    paired.verify()
    rows = old.read(folder/"weeks.csv")
    meta = json.loads((folder/"run.json").read_text())
    check(rows, meta, old.read(folder/"replay.csv"))
    history = old.read(old.DEFAULT/"weeks.csv")
    audit = old.read(folder/"revisions.csv")
    if (len(audit) != 3*len(rows) or (audit.drop(columns="issue") < 0).any().any()
            or not (audit.current == audit.shared+audit.current_only).all()
            or not (audit.revised == audit.shared+audit.missing).all()
            or not (audit.missing_precommit <= audit.missing).all()
            or not (audit.unchanged <= audit.shared).all()):
        raise ValueError("Invalid revision audit")
    for cutoff in (2., 2.5, 3.):
        if not audit.loc[audit.threshold.eq(cutoff), "issue"].reset_index(drop=True).equals(rows.issue):
            raise ValueError("Missing audit dates")
    combined = pd.concat([history, rows], ignore_index=True)
    w = paired.ablate(rows)
    pooled = paired.ablate(combined)
    tables = {"summary.csv": weekly(w), "pooled.csv": paired.summarize(pooled, pooled.issue.str[:7]),
              "ablation.csv": w[["issue", "events", "unscaled_exposure", "fixed_095_exposure",
                                *paired.BASELINES, *[k+"_vs_"+ref for k in paired.KEYS
                                                     for ref in paired.BASELINES]]]}
    for path, table in tables.items():
        if write:
            table.to_csv(folder/path, index=False, mode="x")
        else:
            pd.testing.assert_frame_equal(table, old.read(folder/path), rtol=1e-10, atol=1e-10)
    manifest = dict(sources={p: old.digest(ROOT/p) for p in SOURCES},
                    outputs={p: old.digest(folder/p) for p in [*INPUTS, *tables]})
    if write:
        with (folder/"manifest.json").open("x") as f:
            json.dump(manifest, f, sort_keys=True, indent=2)
            f.write("\n")
    elif json.loads((folder/"manifest.json").read_text()) != manifest:
        raise ValueError("Changed source or output")
    return tables["summary.csv"], tables["pooled.csv"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", default=DEFAULT, type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    for frame in report(args.folder, args.write):
        print(frame.to_string(index=False))
