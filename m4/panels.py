"""Build separate late-issue and pending autumn panels from release metadata.

The CLI never opens the verification archive. Only verify_late(), called by
the post-freeze assessment, can request verification for the late panel.
"""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd

from oaf import panel

OUT = panel.ROOT / "results" / "m4"
REVISION = "036ca0b552a45c4dedbe0774b14c1ec6b448d29f"
PINS = {
    "late": ("v5.31", "93fe03b06ec6ce155293ac36449efd4104d3754115481ece2e51060f2c744f88"),
    "autumn": ("v5.24", "0f7bebcbf317a5d9cacc12f5b22caa482ce5887e91f7c81aad6df1f87e435269"),
}
KEYS = ["vid", "event", "source", "code", "update_time"]
FIELDS = [
    "creation_time", "ms_time", "cat_end", "magMain", "obs", "cat_count", "cat_maxmag",
    "ms_lat", "ms_lon", "ms_depth", "reg_lat", "reg_lon", "reg_radius", "min_depth",
    "max_depth", "min_mag", "mag_comp_regime", "generic_regime", "region_filled",
    "region_class", "has_fd", "qc_far",
]
HOUR = panel.DAY // 24


def manifest(split):
    """Keep the exact upstream bytes, including records outside the panel."""
    if split == "prior":
        raw = panel.checked("manifest.csv", (OUT.parent / "oaf" / "manifest.csv").read_bytes())
    else:
        version, digest = PINS[split]
        path = OUT / f"{split}_manifest.csv"
        raw = (path.read_bytes() if path.exists() else subprocess.check_output(
            ["git", "show", f"{REVISION}:results/{version}/manifest.csv"], cwd=panel.ROOT))
        if sha256(raw).hexdigest() != digest:
            raise ValueError(f"Incorrect {split} release manifest")
    columns = [*KEYS, "index_time", "t0", "status"]
    m = pd.read_csv(BytesIO(raw), usecols=lambda col: col in columns)
    if split == "autumn":
        # V5.24 omits source. Require an exact US release in versions_qc.
        m["source"] = "us"
    if not (m.event.is_unique and m.vid.is_unique and m.source.eq("us").all()
            and m.vid.eq(m.event + "/" + m.update_time.astype(str)).all()):
        raise ValueError(f"Invalid {split} release identities")
    return raw, m[columns].assign(split=split)


def versions(data):
    return panel.table(data, "versions_qc.csv.gz", KEYS + FIELDS + ["ms_id", "ms_ids", "all_ids"])


def releases(data, m, archive):
    """Match exact releases only. Never substitute a different version."""
    candidates = m[m.status.eq("ok")]
    v = candidates.merge(archive[KEYS + FIELDS], on=KEYS, validate="one_to_one")
    expected = {"us7000twyw/1794339043790"} if "autumn" in set(m.split) else set()
    if set(candidates.vid) - set(v.vid) != expected or expected.intersection(archive.vid):
        raise ValueError("Unexpected mismatch in release identity")
    params = panel.table(data, "version_params.csv.gz", ["vid", "Mcat_fc"])
    v = v.merge(params, on="vid", how="left", validate="one_to_one").sort_values(["t0", "vid"])
    if v.isna().any().any() or not np.isfinite(v.select_dtypes(include="number")).all().all():
        raise ValueError("Missing or nonfinite issue metadata")

    age = v.cat_end - v.ms_time
    valid = (
        (v.ms_time < v.cat_end) & (v.cat_end == v.creation_time)
        & (v.creation_time <= v.update_time) & (v.update_time <= v.index_time)
        & (v.index_time < v.t0) & (v.t0 == (v.creation_time // HOUR + 1) * HOUR)
        & v.has_fd & ~v.region_filled & ~v.qc_far & v.region_class.eq("['SphRegionCircle']")
        & v.reg_lat.between(-90, 90) & v.reg_lon.between(-180, 180)
        & (v.min_depth <= v.max_depth) & (v.reg_radius > 0)
        & (~v.split.eq("late") | age.between(9 * panel.DAY, 140 * panel.DAY))
        & (~v.split.eq("autumn") | age.eq(2 * panel.DAY))
    )
    if not valid.all():
        raise ValueError(f"Invalid issue chronology or geometry: {v.loc[~valid, 'vid'].tolist()}")
    return v


def audit(m, v, archive):
    """Use aliases across versions only for auditing, never as model inputs."""
    if not v.event.is_unique:
        raise ValueError("Repeated event in selected panels")
    owners = {}
    for r in archive[archive.event.isin(v.event)].itertuples():
        names = {r.event, r.code, r.ms_id, *json.loads(r.all_ids), *json.loads(r.ms_ids)}
        for name in names:
            if owners.setdefault(name, r.event) != r.event:
                raise ValueError(f"Shared event alias {name}")

    report = m.loc[m.split.ne("prior"), ["split", "event", "vid", "status"]].copy()
    report["included"] = report.vid.isin(v.vid) & report.status.eq("ok")
    report["reason"] = np.select(
        [report.included, report.status.eq("outside"), report.status.eq("late")],
        ["included", "outside window", "late publication"], default="version absent from archive")
    # Compare [t0, t0 + 7 days), OAF circles and inclusive depth intervals.
    # Prior includes the embargo month. Record both directions within a panel.
    for r in v[v.split.ne("prior")].itertuples():
        time = (v.t0 - r.t0).abs() < panel.WEEK
        distance = panel.angle(r.reg_lat, r.reg_lon, v.reg_lat, v.reg_lon) * 111.12
        space = ((distance <= r.reg_radius + v.reg_radius)
                 & (v.min_depth <= r.max_depth) & (r.min_depth <= v.max_depth))
        for group, mask in [("prior", v.split.eq("prior")), ("new", v.split.ne("prior"))]:
            for kind, overlap in [("time", time), ("space", space), ("both", time & space)]:
                ids = v.loc[mask & overlap & v.event.ne(r.event), "event"]
                report.loc[report.vid.eq(r.vid), f"{group}_{kind}_ids"] = " ".join(ids)
    return report.rename(columns={"event": "id"}).fillna("")


def issues(v):
    frame = pd.DataFrame(panel.issue_rows(v))
    if not np.isfinite(frame.select_dtypes(include="number")).all().all():
        raise ValueError("Nonfinite issue field")
    return frame


def check_copy(frame, path):
    pd.testing.assert_frame_equal(frame.reset_index(drop=True), pd.read_csv(
        path, float_precision="round_trip", keep_default_na=False), check_exact=True)


def build(data):
    manifests = {s: manifest(s) for s in ("prior", *PINS)}
    m = pd.concat([rows for _, rows in manifests.values()], ignore_index=True)
    archive = versions(data)
    v = releases(data, m, archive)
    report = audit(m, v, archive)
    frames = {f"{s}_issues": issues(v[v.split.eq(s)]) for s in PINS}
    OUT.mkdir(parents=True, exist_ok=True)
    for split in PINS:
        path = OUT / f"{split}_manifest.csv"
        if not path.exists():
            path.write_bytes(manifests[split][0])
    for name, frame in {**frames, "availability": report}.items():
        path = OUT / f"{name}.csv"
        if not path.exists():
            frame.to_csv(path, index=False, mode="x")
        check_copy(frame, path)
    print(report.groupby(["split", "reason"]).size().to_string())


def verify_late(data):
    """Post-freeze only. Use V5.23's 28-day maturity and independent ComCat checks."""
    _, m = manifest("late")
    v = releases(data, m, versions(data))
    check_copy(issues(v), OUT / "late_issues.csv")
    return panel.verification(data, v)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="extracted V5.23 data directory")
    build(parser.parse_args().data)
