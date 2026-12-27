"""Later USGS releases on familiar mainshocks, before overlap screening.

Public index evidence comes from the pinned historical manifests. Some
manifest studies used a different horizon. Their start and index identify
the release only. Each weekly probability and window is validated separately
against the V5.23 issued grid. The metadata projection includes short_lead
releases with positive time to start, even if a particular upstream study
required a five-minute lead. This inventory is neither comprehensive nor
prospective. Only delayed_labels opens verification fields or ComCat.
"""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd

from escalation import issued as archive
from m4.panels import FIELDS, HOUR, KEYS
from oaf import panel

DATA = archive.DATA
MANIFEST = Path(__file__).with_name("releases.csv")
REVISION = "036ca0b552a45c4dedbe0774b14c1ec6b448d29f"
RELEASES_SHA256 = "5ecc8e76458a52e093e203305384c0e2590363ff8ed0f62cdb8b08fd1b9443bf"
STUDIES = (23, 24, 31, 35, 36, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48,
           49, 51, 53, 54, 55, 56, 57, 58, 63, 64, 66, 67, 68)
CLOCKS = ["update_time", "index_time", "t0"]


def project_manifests():
    """Rebuild releases.csv bytes from the old Git revision, metadata only."""
    parts = []
    columns = [*KEYS, "index_time", "t0", "status", "forecast_sha256", "data_sha256"]
    for study in STUDIES:
        ref = f"{REVISION}:results/v5.{study}/manifest.csv"
        raw = subprocess.check_output(["git", "show", ref], cwd=panel.ROOT)
        frame = pd.read_csv(BytesIO(raw), usecols=lambda c: c in columns)
        if study == 24:  # Source omitted here. Require US in the exact version join.
            frame["source"] = "us"
        frame = frame.loc[frame.status.isin(["ok", "short_lead"]), columns].copy()
        frame[CLOCKS] = frame[CLOCKS].astype("int64")
        for name in ("forecast_sha256", "data_sha256"):
            if not frame[name].str.fullmatch("[0-9a-f]{64}", na=False).all():
                raise ValueError(f"Invalid product hash in {ref}")
        parts.append(frame.assign(study=f"v5.{study}"))
    # V5.35 repeats V5.23 products. Require the entire identity to agree.
    m = pd.concat(parts, ignore_index=True).drop_duplicates(columns)
    if not m.vid.is_unique:
        raise ValueError("Inconsistent publication evidence")
    return m.drop(columns=["forecast_sha256", "data_sha256"]).to_csv(
        index=False, lineterminator="\n").encode()


def _versions(data):
    raw = MANIFEST.read_bytes()
    if sha256(raw).hexdigest() != RELEASES_SHA256:
        raise ValueError("Changed release metadata")
    m = pd.read_csv(BytesIO(raw))
    if not (m.source.eq("us").all() and m.vid.is_unique
            and m.vid.eq(m.event + "/" + m.update_time.astype(str)).all()
            and (m.update_time <= m.index_time).all() and (m.index_time < m.t0).all()):
        raise ValueError("Invalid publication clock or release identity")
    versions = panel.table(data, "versions_qc.csv.gz", KEYS + FIELDS)
    params = panel.table(data, "version_params.csv.gz", ["vid", "Mcat_fc"])
    # Thirteen later releases have no V5.23 record, including two reserved panels.
    absent = m.loc[~m.vid.isin(versions.vid)]
    if (absent.study.value_counts().to_dict() != {"v5.43": 9, "v5.66": 3, "v5.24": 1}
            or absent.loc[absent.study.eq("v5.24"), "vid"].item() != "us7000twyw/1794339043790"):
        raise ValueError("Unexpected V5.23 inventory")
    v = (m.merge(versions, on=KEYS, validate="one_to_one")
         .merge(params, on="vid", validate="one_to_one").sort_values(["t0", "vid"]))
    if len(v) != len(m) - len(absent) or v.isna().any().any():
        raise ValueError("Incomplete release metadata")
    valid = (
        (v.ms_time < v.cat_end) & (v.cat_end == v.creation_time)
        & (v.creation_time <= v.update_time)
        & (v.t0 == (v.creation_time // HOUR + 1) * HOUR)
        & v.has_fd & ~v.region_filled & ~v.qc_far & v.region_class.eq("['SphRegionCircle']")
        & v.reg_lat.between(-90, 90) & v.reg_lon.between(-180, 180)
        & v.ms_lat.between(-90, 90) & v.ms_lon.between(-180, 180)
        & (v.reg_radius > 0) & (v.min_depth <= v.max_depth)
    )
    if not valid.all():
        raise ValueError(f"Invalid release chronology or geometry {v.loc[~valid, 'vid'].tolist()}")
    return v.reset_index(drop=True)


def observation_history(data=DATA):
    """All archived indexed count snapshots. Includes inactive releases.

    Callers must restrict to the same seed and geometry, with earlier
    catalog cutoff and public index time, before calculating increments.
    The snapshot does not need a mature verification week.
    """
    v = _versions(Path(data))
    x = pd.DataFrame(panel.issue_rows(v.assign(split="issued"))).rename(columns={"id": "event"})
    x.insert(0, "id", v.vid)
    x[["vid", "code", "study", "status"]] = v[["vid", "code", "study", "status"]]
    if not np.isfinite(x.select_dtypes(include="number")).all().all():
        raise ValueError("Nonfinite issue fields")
    return x


def _archive_frame(frame):
    # The shared V5.23 readers use the event ID as the query key and
    # the full vid as the release key. The outer API keeps id unique.
    return frame.drop(columns="id").rename(columns={"event": "id"})


def issued(data=DATA):
    """All active indexed 10–60 day weeks, including previously studied ones."""
    data = Path(data)
    x = observation_history(data)
    name = "catalog_download.json"
    meta = json.loads(panel.checked(name, (data / name).read_bytes()))
    cutoff = pd.Timestamp(meta["started_utc"]).value // 1_000_000 - 4 * panel.WEEK
    # Neither histories nor target weeks may intersect the December embargo.
    before = pd.Timestamp("2025-12-01", tz="UTC").value // 1_000_000
    after = pd.Timestamp("2026-01-01", tz="UTC").value // 1_000_000
    eligible = (x.age.between(10, 60) & x.n3.ge(1) & x.min_mag.le(2.95) & (x.t1 <= cutoff)
                & ((x.t1 <= before) | (x.ms_time >= after)))
    x = x.loc[eligible].reset_index(drop=True)
    rows = panel.table(data, "scored.csv.gz", archive.FORECAST)
    weekly = archive._weekly(rows, _archive_frame(x))
    p = weekly.prob.to_numpy().reshape(len(x), len(archive.LEVELS))
    if (np.diff(p, axis=1) > 0).any():
        raise ValueError("Non-nested weekly USGS probabilities")
    x[[f"p{m}" for m in archive.LEVELS]] = p
    return x


def delayed_labels(f, data=DATA):
    """After forecast lock, recount only the selected IDs and verify all bins."""
    data = Path(data)
    if f.empty or not f.id.is_unique:
        raise ValueError("Expected distinct selected releases")
    # Recover immutable geometry and clocks in the exact requested order.
    pool = issued(data).set_index("id", drop=False)
    if not f.id.isin(pool.index).all():
        raise ValueError("Unknown or ineligible release")
    selected = pool.loc[f.id].reset_index(drop=True)
    for field in ("event", "vid", "update", "index_time", "t0", "t1", "reg_lat",
                  "reg_lon", "radius", "min_depth", "max_depth"):
        if field in f and not np.array_equal(f[field].to_numpy(), selected[field].to_numpy()):
            raise ValueError(f"Changed forecast field {field}")
    x = _archive_frame(selected)
    counts = np.array(list(archive._counts(data, x)))
    rows = panel.table(data, "scored.csv.gz", archive.FORECAST + ["N", "hit", "complete"])
    weekly = archive._weekly(rows, x)
    if (not weekly.complete.eq(True).all()
            or not np.array_equal(weekly.N.to_numpy(), counts.ravel())
            or not np.array_equal(weekly.hit.to_numpy(), counts.ravel() > 0)):
        raise ValueError("Incomplete week or independent ComCat recount disagrees")
    labels = selected[["id"]].copy()
    labels[[f"y{m}" for m in archive.LEVELS]] = (counts > 0).astype(int)
    return labels
