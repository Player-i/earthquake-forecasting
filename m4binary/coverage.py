"""Audit unused USGS weekly releases without opening any outcome columns.

Run python -m m4binary.coverage DATA from the repository root. DATA is the
local V5.23 archive directory. A product update strictly before the start is
necessary for timely publication. It does not establish public index time.
"""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import pandas as pd

from oaf import panel

RESULTS = panel.ROOT / "results"
OUT = RESULTS / "m4binary"
PINS = {
    "oaf/manifest.csv": panel.PINS["manifest.csv"],
    "m4/autumn_issues.csv": "b3b4d03f6fd645c832d114229a8fb58c9cfa7dbbec91768391fa5bd2b67ca7a9",
    "m4/late_issues.csv": "5a6cba3cf85c0713fa7264f84922ec2f93fc4450e361f41eaa6ab0e7c919c450",
}
VERSION = ["event", "vid", "source", "update_time", "creation_time", "ms_time", "cat_end",
           "obs", "has_fd", "region_filled", "region_class", "reg_radius", "min_depth", "max_depth"]
# Identify the horizon by its duration. No probability or verification fields.
WINDOW = ["vid", "kind", "mag", "above_main", "t0", "t1"]
WAIT = 4 * panel.WEEK


def utc(ms):
    return pd.Timestamp(int(ms), unit="ms", tz="UTC").isoformat().replace("+00:00", "Z")


def n3_at_issue(obs):
    counts = [b["count"] for b in json.loads(obs) if b["magnitude"] == 3]
    if len(counts) != 1 or type(counts[0]) is not int or counts[0] < 0:
        raise ValueError("Invalid M3+ issue count")
    return counts[0]


def weekly(versions, windows, extract):
    """Retain every US version, including ones with no matching threshold pair."""
    w = windows[windows.kind.eq("issued") & windows.above_main.eq(False)
                & windows.mag.isin([3, 4]) & (windows.t1 - windows.t0).eq(panel.WEEK)]
    if w.duplicated(["vid", "mag"]).any():
        raise ValueError("Duplicate weekly release threshold")
    keys = ["vid", "t0", "t1"]
    pairs = w.loc[w.mag.eq(3), keys].merge(w.loc[w.mag.eq(4), keys], on=keys)
    us = versions[versions.source.eq("us")]
    if not us.vid.eq(us.event + "/" + us.update_time.astype(str)).all():
        raise ValueError("Invalid event or update identity")
    v = us.merge(pairs, on="vid", how="left", validate="one_to_one")
    v["age_ok"] = ((v.creation_time - v.ms_time).between(panel.DAY, panel.WEEK)
                   & (v.cat_end - v.ms_time).between(panel.DAY, panel.WEEK))
    v["paired"] = v.t0.notna()
    v["structure"] = (
        v.paired & v.has_fd & ~v.region_filled & v.region_class.eq("['SphRegionCircle']")
        & v.reg_radius.gt(0) & (v.min_depth <= v.max_depth)
        & (v.ms_time < v.cat_end) & (v.cat_end <= v.creation_time)
        & (v.creation_time <= v.update_time)
    )
    v["candidate"] = v.structure & v.age_ok
    v["mature"] = v.candidate & (v.t1 + WAIT <= extract)
    v["delay_ms"] = v.update_time - v.t0
    v["timely"] = v.mature & v.delay_ms.lt(0)
    v["n3"] = v.loc[v.structure, "obs"].map(n3_at_issue)
    v["active"] = v.mature & v.n3.ge(1)
    return v


def pinned(path, columns):
    content = (RESULTS / path).read_bytes()
    if sha256(content).hexdigest() != PINS[path]:
        raise ValueError(f"Changed cohort file {path}")
    return pd.read_csv(BytesIO(content), usecols=columns)


def cohorts(v):
    """Match previously used IDs to exact releases, including embargoed rows."""
    keys = ["event", "vid", "update_time", "t0", "t1"]
    prior = pinned("oaf/manifest.csv", [*keys[:-1], "status", "index_time"])
    if not prior.status.eq("ok").all():
        raise ValueError("Unexpected prior release status")
    prior["t1"] = prior.t0 + panel.WEEK
    groups = [prior.assign(group="prior")]
    for group in ("autumn", "late"):
        issues = pinned(f"m4/{group}_issues.csv", ["id", "update", "t0", "t1", "index_time"])
        issues = issues.rename(columns={"id": "event", "update": "update_time"})
        issues["vid"] = issues.event + "/" + issues.update_time.astype(str)
        groups.append(issues.assign(group=group))
    used = pd.concat(groups, ignore_index=True)
    matched = used.merge(v, on=keys, validate="one_to_one")
    if (len(matched) != len(used) or not matched.event.is_unique or not matched.structure.all()
            or not matched.loc[matched.group.ne("late"), "age_ok"].all()
            or not (matched.update_time <= matched.index_time).all()
            or not (matched.index_time < matched.t0).all()):
        raise ValueError("Unmatched, overlapping or untimely prior release")
    return matched


def closest(rows):
    late = rows[rows.delay_ms.ge(0)].sort_values(["delay_ms", "vid"])
    if late.empty:
        return None
    r = late.iloc[0]
    return dict(vid=r.vid, start_utc=utc(r.t0), update_utc=utc(r.update_time),
                delay_ms=int(r.delay_ms), n3=int(r.n3))


def per_event(other):
    for event, g in other.groupby("event", sort=True):
        reason = ("missing issue age" if g.ms_time.isna().all() else
                  "no 1-7 day version" if not g.age_ok.any() else
                  "no weekly pair at 1-7 days" if not (g.age_ok & g.paired).any() else
                  "invalid issue metadata" if not g.candidate.any() else
                  "immature only" if not g.mature.any() else
                  "late updates" if not g.timely.any() else "requires public index check")
        nearest = closest(g[g.mature]) or {}
        yield dict(id=event, reason=reason, versions=len(g), missing_age=g.ms_time.isna().sum(),
                   age_1_7=g.age_ok.sum(), paired_1_7=(g.paired & g.age_ok).sum(),
                   structural=g.candidate.sum(), mature=g.mature.sum(), mature_active=g.active.sum(),
                   mature_late=(g.mature & ~g.timely).sum(), mature_prestart=g.timely.sum(),
                   mature_active_prestart=(g.active & g.timely).sum(),
                   **{"nearest_mature_" + k: val for k, val in nearest.items()})


def counts(rows):
    return dict(versions=len(rows), ids=rows.event.nunique())


def audit(data):
    name = "catalog_download.json"
    started = json.loads(panel.checked(name, (data / name).read_bytes()))["started_utc"]
    extract = pd.Timestamp(started).value // 1_000_000
    v = weekly(panel.table(data, "versions_qc.csv.gz", VERSION),
               panel.table(data, "scored.csv.gz", WINDOW), extract)
    used = cohorts(v)
    prior = used[used.group.eq("prior")]
    embargo = pd.to_datetime(prior.t0, unit="ms", utc=True).dt.strftime("%Y-%m").eq("2025-12")
    autumn = used[used.group.eq("autumn")]
    active = autumn[autumn.n3.ge(1)]
    other = v[~v.event.isin(used.event)]
    mature = other[other.mature]
    table = pd.DataFrame(per_event(other)).convert_dtypes()
    report = dict(
        extract_started_utc=utc(extract), maturity_rule="weekly end + 28 days <= extraction start",
        latest_mature_end_utc=utc(extract - WAIT), latest_mature_start_utc=utc(extract - WAIT - panel.WEEK),
        issue_rule="US, creation and catalog ages 1-7 days inclusive, same M3+ and M4+ issued week, "
                   "recorded circle and valid depth and catalog chronology",
        activity_rule="At least one M3+ reported at issue",
        timing_rule="update < start is necessary. Public index must also precede start.",
        scope="Version counts are upper bounds before first-issue selection and public index checks. "
              "Maturity measures elapsed time in this archive only.",
        us=counts(v), prior_ids_including_embargo=len(prior), embargo_ids=int(embargo.sum()),
        autumn_ids=len(autumn), late_ids=int(used.group.eq("late").sum()),
        remaining=counts(other), disposition_ids=table.reason.value_counts().to_dict(),
        age_1_7=counts(other[other.age_ok]), structurally_eligible=counts(other[other.candidate]),
        structural_prestart=counts(other[other.candidate & other.delay_ms.lt(0)]),
        immature=counts(other[other.candidate & ~other.mature]), mature=counts(mature),
        mature_active=counts(mature[mature.active]), mature_late=counts(mature[~mature.timely]),
        mature_prestart=counts(mature[mature.timely]),
        mature_active_prestart=counts(mature[mature.active & mature.timely]),
        mature_updates_relative_to_start={
            "before": int(mature.delay_ms.lt(0).sum()),
            "at": int(mature.delay_ms.eq(0).sum()),
            "after": int(mature.delay_ms.gt(0).sum()),
        },
        nearest_mature_late=closest(mature), nearest_mature_active_late=closest(mature[mature.active]),
        autumn_mature_ids=int(autumn.mature.sum()), autumn_mature_active_ids=int(active.mature.sum()),
        autumn_active=[
            dict(id=r.event, vid=r.vid, n3=int(r.n3), index_utc=utc(r.index_time),
                 start_utc=utc(r.t0), end_utc=utc(r.t1), mature_from_utc=utc(r.t1 + WAIT),
                 week_ended=bool(r.t1 <= extract), mature=bool(r.mature))
            for r in active.sort_values("t0").itertuples()
        ],
        archive_columns={"versions_qc.csv.gz": VERSION, "scored.csv.gz": WINDOW},
        sha256={**PINS, **{k: panel.PINS[k] for k in (name, "versions_qc.csv.gz", "scored.csv.gz")}},
    )
    return report, table


def build(data, out):
    report, table = audit(data)
    out.mkdir(parents=True, exist_ok=True)
    csv = table.to_csv(index=False, lineterminator="\n").encode()
    report["sha256"]["coverage.csv"] = sha256(csv).hexdigest()
    payload = json.dumps(report, allow_nan=False, indent=2) + "\n"
    for name, content in [("coverage.csv", csv), ("coverage.json", payload.encode())]:
        path = out / name
        if not path.exists():
            with path.open("xb") as f:
                f.write(content)
        if path.read_bytes() != content:
            raise ValueError(f"Existing audit differs at {path}")
    print(payload, end="")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    build(args.data, args.out)
