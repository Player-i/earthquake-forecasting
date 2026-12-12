"""Check the official SCEDC ST-NKF records without any local earthquake forecasts."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import st_archive


RAW = "Datasets/SCEDC/SCEDC_catalog.csv"
RUNS = "ll_seismic_model.log"
HASHES = {
    RAW: "744b49cd91e401f66c081b4d930336af589e5e5f1e140a01d45ec96d98c3d0c9",
    RUNS: "5ca1655fd1d3592766b982630557c77dfdb6336ccd1387003f85d561b3b9a3b2",
}


def checked(root, rel):
    raw = (Path(root) / rel).read_bytes()
    if sha256(raw).hexdigest() != HASHES[rel]:
        raise ValueError(f"Unexpected input hash for {rel}")
    return BytesIO(raw)


def shift_counts(archive, reference):
    """Compare two distinct snapshots on unambiguous timestamps and equal magnitudes.

    Use only the later unperturbed coordinates to classify locations as repeats.
    A repeated site must be unique during the whole pretest history. The control
    sites must remain unique through the end of the later archive.
    """
    sites = ["longitude", "latitude"]
    before = reference[reference.time < "2014"]
    after = reference[(reference.time >= "2014") & (reference.time < "2020")]
    unique_pre = before[~before.duplicated(sites, keep=False)]
    repeats = unique_pre.merge(after[sites].drop_duplicates(), on=sites, validate="1:1")
    controls = reference[(reference.time < "2014") & ~reference.duplicated(sites, keep=False)]
    # Source event IDs changed between vintages and are not join keys.
    a = archive[~archive.time.duplicated(keep=False)]
    b = reference[~reference.time.duplicated(keep=False)]
    pairs = a[["time", "magnitude", *sites]].merge(
        b[["time", "magnitude", "index", *sites]], on=["time", "magnitude"],
        suffixes=("_archive", ""), validate="1:1",
    )
    changed = (abs(pairs.longitude_archive - pairs.longitude) > 1e-10) | (
        abs(pairs.latitude_archive - pairs.latitude) > 1e-10)
    counts = {}
    for key, sites_frame in (("repeated_in_test", repeats), ("unique_throughout", controls)):
        match = pairs["index"].isin(sites_frame["index"])
        counts[key] = {"matched": int(match.sum()), "changed": int((match & changed).sum())}
    return counts


def check_projection(d, center):
    """Verify that the geographic and projected coordinates describe the same sites."""
    phi0 = np.deg2rad(center[0])
    phi = np.deg2rad(d.latitude.to_numpy())
    dl = np.deg2rad(d.longitude.to_numpy() - center[1])
    # Great-circle distance and bearing in an azimuthal equidistant projection.
    east = np.sin(dl) * np.cos(phi)
    north = np.cos(phi0) * np.sin(phi) - np.sin(phi0) * np.cos(phi) * np.cos(dl)
    cos_dist = np.sin(phi0) * np.sin(phi) + np.cos(phi0) * np.cos(phi) * np.cos(dl)
    dist = np.arctan2(np.hypot(east, north), cos_dist)
    k = 6371. / np.sinc(dist / np.pi)
    error = np.hypot(k * north - d.x.to_numpy(), k * east - d.y.to_numpy())
    if not np.isfinite(error).all() or error.max() > 1e-6:
        raise ValueError("Inconsistent positions or projection, tolerance 1 mm")


def audit(root):
    raw = pd.read_csv(checked(root, RAW), float_precision="round_trip")
    log = pd.read_csv(checked(root, RUNS), header=None, skipinitialspace=True)
    result = {"revision": st_archive.REVISION, "other_inputs": HASHES, "panels": {}}
    full = st_archive.read(root, "SCEDC_20")
    center = (float(full.latitude.mean()), float(full.longitude.mean()))
    result["projection_center_degrees"] = [round(c, 10) for c in center]
    for threshold in (20, 25, 30):
        name = f"SCEDC_{threshold}"
        frame = full if threshold == 20 else st_archive.read(root, name)
        check_projection(frame, center)
        sub = full[full.magnitude >= threshold / 10].reset_index(drop=True)
        cols = ["index", "latitude", "longitude", "time_days", "x", "y", "magnitude", "step"]
        pd.testing.assert_frame_equal(frame[cols], sub[cols], check_exact=True)
        test = frame.step == "test"
        inside = frame.latitude.between(32, 37) & frame.longitude.between(-122, -114)
        if (test & ~inside).any():
            raise ValueError("Test events outside region")
        runs = log.loc[(log[0] == name) & log[[1, 2, 3]].eq("neural").all(axis=1), 4]
        if len(runs) != 3 or not np.isfinite(runs).all():
            raise ValueError("Missing summary runs")
        scores = frame.loc[test, "logli_ts"]
        lo, hi = scores.index[0], scores.index[-1]
        result["panels"][name] = {
            "sha256": st_archive.SHA256[name],
            "test_count": len(scores),
            "start_day": float(frame.time_days.iloc[lo - 1]),
            "end_day": float(frame.time_days.iloc[hi]),
            "mean_nats": round(float(scores.mean()), 10),
            "run_log_means": [round(float(x), 10) for x in runs],
            "negative_intlam": int((frame.loc[test, "intlam"] < 0).sum()),
            "outside_region_in_history": int((~inside.iloc[:lo]).sum()),
            "location_audit": shift_counts(frame, raw),
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Pinned NeuralKernelFunction checkout")
    print(json.dumps(audit(parser.parse_args().root), indent=2, sort_keys=True))
