"""Count extra weekly OAF issues from publication metadata and issued history only.

Replicate V5.23 selection from December 2024 onward, including embargoed IDs
in the prior cohort. Check first eligible new issues against the V5.24 index.
Maturity measures elapsed time only. This audit does not verify any outcomes.
"""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import pandas as pd

from oaf import panel

OUT = panel.ROOT / "results" / "m4"
# 036ca0b552a45c4dedbe0774b14c1ec6b448d29f:results/v5.24/manifest.csv
AUTUMN_SHA256 = "0f7bebcbf317a5d9cacc12f5b22caa482ce5887e91f7c81aad6df1f87e435269"
WINDOW_COLUMNS = ["vid", "kind", "label", "mag", "above_main", "t0", "t1"]
IDENTITY = ["event", "vid", "code", "update_time", "t0"]
MANIFEST_COLUMNS = IDENTITY + ["index_time", "status"]
VERSION_COLUMNS = ["event", "vid", "source", "code", "update_time", "creation_time",
                   "cat_end", "ms_time", "has_fd", "region_class", "region_filled",
                   "reg_radius", "min_depth", "max_depth", "obs"]


def candidates(versions, windows):
    """Require exactly one same-window issued pair before choosing a release."""
    w = windows[windows.kind.eq("issued") & windows.label.eq("1 Week") &
                windows.mag.isin([3, 4]) & windows.above_main.eq(False)]
    if w.duplicated(["vid", "mag"]).any():
        raise ValueError("Ambiguous weekly threshold")
    keys = ["vid", "t0", "t1"]
    pairs = w.loc[w.mag.eq(3), keys].merge(w.loc[w.mag.eq(4), keys], on=keys)
    v = versions.merge(pairs, on="vid", validate="one_to_one")
    ok = (v.source.eq("us") & v.has_fd & ~v.region_filled &
          v.region_class.eq("['SphRegionCircle']") & v.reg_radius.gt(0) &
          (v.min_depth <= v.max_depth) & (v.t1 - v.t0 == panel.WEEK) &
          (v.ms_time < v.cat_end) & (v.cat_end <= v.creation_time) &
          (v.creation_time <= v.update_time) & (v.update_time < v.t0) &
          (v.creation_time - v.ms_time).between(panel.DAY, panel.WEEK))
    return v[ok].sort_values(["update_time", "vid"])


def public(manifest):
    return manifest[manifest.status.eq("ok") &
                    (manifest.update_time <= manifest.index_time) &
                    (manifest.index_time < manifest.t0)]


def n3_at_issue(obs):
    counts = [b["count"] for b in json.loads(obs) if b["magnitude"] == 3]
    if len(counts) != 1 or type(counts[0]) is not int or counts[0] < 0:
        raise ValueError("Invalid M3+ issue history")
    return counts[0]


def utc(ms):
    return pd.Timestamp(ms, unit="ms", tz="UTC").isoformat().replace("+00:00", "Z")


def summarize(eligible, prior, autumn, extract_ms):
    for m in (prior, autumn):
        if not m.event.is_unique or not m.vid.is_unique or m[IDENTITY].isna().any().any():
            raise ValueError("Ambiguous manifest identity")
    dates = pd.to_datetime(eligible.t0, unit="ms", utc=True)
    early_ids = eligible.loc[dates < "2024-12-01", "event"].nunique()
    eligible = eligible[dates >= "2024-12-01"]
    first = eligible.drop_duplicates("event")
    old = first.merge(public(prior), on=IDENTITY, validate="one_to_one")
    if len(old) != len(prior):
        raise ValueError("Prior releases did not reproduce exactly")
    old_dates = pd.to_datetime(old.t0, unit="ms", utc=True)
    embargo = (old_dates >= "2025-12-01") & (old_dates < "2026-01-01")
    new = first[~first.event.isin(prior.event)]
    # Apply the index test only after selecting one release. Never substitute
    # a later issue when the first one fails publication or identity checks.
    verified = new.merge(public(autumn), on=IDENTITY, validate="one_to_one")
    verified = verified.sort_values(["t0", "vid"])
    verified["n3"] = verified.obs.map(n3_at_issue)
    active = verified.n3 >= 1
    cutoff = extract_ms - 4 * panel.WEEK
    mature = verified.t1 <= cutoff
    return {
        "active_rule": "At least one M3+ aftershock in the issued history",
        "maturity_rule": "At least 28 days from weekly end to extraction start",
        "extract_started_utc": utc(extract_ms),
        "latest_mature_end_utc": utc(cutoff),
        "latest_mature_start_utc": utc(cutoff - panel.WEEK),
        "selection_start_utc": "2024-12-01T00:00:00Z",
        "ids_before_selection_start": early_ids,
        "eligible_release_versions": len(eligible),
        "first_issue_ids": len(first),
        "prior_manifest_ids_including_embargo": len(prior),
        "prior_exact_matches": len(old),
        "prior_embargo_ids": int(embargo.sum()),
        "prior_active_ids_excluding_embargo": int(old.loc[~embargo, "obs"].map(n3_at_issue).gt(0).sum()),
        "prior_first_start_utc": utc(old.t0.min()) if len(old) else None,
        "prior_last_start_utc": utc(old.t0.max()) if len(old) else None,
        "autumn_manifest_status": autumn.status.value_counts().to_dict(),
        "autumn_manifest_overlap_prior_ids": sorted(set(autumn.event) & set(prior.event)),
        "autumn_public_without_new_match": sorted(set(public(autumn).event) - set(verified.event)),
        "new_release_versions": int((~eligible.event.isin(prior.event)).sum()),
        "new_first_issue_ids": len(new),
        "new_without_public_match": sorted(set(new.event) - set(verified.event)),
        "new_public_ids": len(verified),
        "new_public_overlap_prior_ids": sorted(set(verified.event) & set(prior.event)),
        "new_public_active_ids": int(active.sum()),
        "new_public_mature_ids": int(mature.sum()),
        "new_public_mature_active_ids": int((active & mature).sum()),
        "new_public_issues": [
            dict(event=r.event, vid=r.vid, index_utc=utc(r.index_time), start_utc=utc(r.t0),
                 end_utc=utc(r.t1), mature_from_utc=utc(r.t1 + 4 * panel.WEEK), n3=r.n3)
            for r in verified.itertuples()
        ],
    }


def audit(data):
    raw = (OUT / "autumn_manifest.csv").read_bytes()
    if sha256(raw).hexdigest() != AUTUMN_SHA256:
        raise ValueError("Invalid V5.24 manifest")
    autumn = pd.read_csv(BytesIO(raw), usecols=MANIFEST_COLUMNS)
    baseline = (panel.ROOT / "results" / "oaf" / "manifest.csv").read_bytes()
    prior = pd.read_csv(BytesIO(panel.checked("manifest.csv", baseline)), usecols=MANIFEST_COLUMNS)
    meta = "catalog_download.json"
    started = json.loads(panel.checked(meta, (data / meta).read_bytes()))["started_utc"]
    versions = panel.table(data, "versions_qc.csv.gz", VERSION_COLUMNS)
    windows = panel.table(data, "scored.csv.gz", WINDOW_COLUMNS)
    result = summarize(candidates(versions, windows), prior, autumn,
                       pd.Timestamp(started).value // 1_000_000)
    names = ["manifest.csv", meta, "versions_qc.csv.gz", "scored.csv.gz"]
    result["sha256"] = {name: panel.PINS[name] for name in names}
    result["sha256"]["v5.24/manifest.csv"] = AUTUMN_SHA256
    result["scored_columns"] = WINDOW_COLUMNS
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    report = audit(args.data)
    path = OUT / "availability_audit.json"
    path.parent.mkdir(exist_ok=True, parents=True)
    content = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if not path.exists():
        with path.open("x") as f:
            f.write(content)
    if path.read_text() != content:
        raise ValueError(f"Existing audit differs: {path}")
    print(f"{report['new_public_mature_active_ids']} mature active new IDs "
          f"among {report['new_public_ids']} new public IDs.")
