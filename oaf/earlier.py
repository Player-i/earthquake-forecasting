"""Recover earlier USGS observations for the weekly cohort in issues.csv.

Run after the issue panel is built. Prior release index times are unavailable.
Publication by the selected cutoff cannot be verified independently. Counts
are as issued and may be revised, even when the two search regions match.
"""
import argparse
import json
import math
from pathlib import Path

import pandas as pd


OUT = Path(__file__).resolve().parents[1] / "results" / "oaf"
DAY = 86_400_000
TIMES = ["cat_end", "creation_time", "update_time"]
MAIN = ["ms_id", "ms_time", "ms_lat", "ms_lon", "ms_depth", "ms_mag"]
REGION = ["reg_lat", "reg_lon", "reg_radius", "min_depth", "max_depth", "min_mag"]


def overlap(lat1, lon1, r1, lat2, lon2, r2):
    """Planar disk intersection / larger area, using great-circle separation in km."""
    phi, psi, delta = map(math.radians, [lat1, lat2, lon2 - lon1])
    h = math.sin((psi - phi) / 2)**2 + math.cos(phi) * math.cos(psi) * math.sin(delta / 2)**2
    d = 2 * 6371.0088 * math.asin(math.sqrt(min(1, h)))
    if d >= r1 + r2:
        return 0.0
    if d <= abs(r1 - r2):
        return (min(r1, r2) / max(r1, r2))**2

    def segment(r, other):
        x = (d*d + r*r - other*other) / (2*d*r)
        a = math.acos(min(1, max(-1, x)))
        return r*r * (a - math.sin(a) * math.cos(a))

    return (segment(r1, r2) + segment(r2, r1)) / (math.pi * max(r1, r2)**2)


def earlier(data):
    # Match the exact issued version. Never use a later ComCat preferred origin.
    keys = ["id", "update", "creation_time", "cat_end", "ms_time"]
    issues = pd.read_csv(OUT / "issues.csv", usecols=keys + ["t0", "index_time"])
    month = pd.to_datetime(issues.t0, unit="ms", utc=True).dt.strftime("%Y-%m")
    issues = issues.loc[month != "2025-12"].rename(columns={"id": "event", "update": "update_time"})
    columns = ["vid", "event", "source", "code", "has_fd", "region_class", "obs", "cat_count"]
    versions = pd.read_csv(data / "versions_qc.csv.gz", usecols=columns + TIMES + MAIN + REGION,
                           float_precision="round_trip")
    selected = issues.merge(versions, validate="one_to_one", how="left")
    if selected.vid.isna().any() or not selected.event.is_unique:
        raise ValueError("Each weekly decision must match one unique issued version")
    selected["selected_cutoff"] = selected[TIMES + ["t0", "index_time"]].min(axis=1)
    selected = selected.set_index("event")
    prior = versions.merge(selected.reset_index()[["event", "source", "code", "ms_id", "selected_cutoff"]],
                           validate="many_to_one")
    age = prior[TIMES].sub(prior.ms_time, axis=0) / DAY
    eligible = ((age >= 0.5) & (age <= 1.1) & prior[TIMES].lt(prior.selected_cutoff, axis=0)).all(axis=1)
    prior = prior.loc[eligible & prior.has_fd & prior.obs.notna()].copy()
    prior = prior.sort_values(["update_time", "vid"]).drop_duplicates("event", keep="last").set_index("event")
    current = selected.loc[prior.index]
    for panel in (prior, current):
        if not panel.region_class.eq("['SphRegionCircle']").all() or not panel.reg_radius.gt(0).all():
            raise ValueError("Expected issued search circles with positive radii")

    counts = prior.obs.map(lambda obs: {entry["magnitude"]: entry["count"] for entry in json.loads(obs)})
    prior["n3"] = counts.map(lambda c: c[3])
    prior["n4"] = counts.map(lambda c: c[4])
    prior["age"] = (prior.cat_end - prior.ms_time) / DAY
    prior["match"] = prior[MAIN + REGION].eq(current[MAIN + REGION]).all(axis=1).astype(int)
    circle = REGION[:3]
    prior["overlap"] = [overlap(*a, *b) for a, b in zip(prior[circle].values, current[circle].values)]
    keep = ["vid", "n3", "n4", "cat_count", "age", "match", "overlap"] + TIMES + MAIN + REGION
    features = prior[keep].rename(columns={"cat_count": "count"}).add_prefix("prior_")
    result = selected[["vid", "t0", "selected_cutoff"]].rename(
        columns={"vid": "selected_vid", "t0": "selected_t0"}).join(features)
    result["prior_available"] = result.prior_vid.notna().astype(int)
    result["prior_index_verified"] = 0
    for field in TIMES + ["ms_time", "n3", "n4", "count", "match"]:
        result["prior_" + field] = result["prior_" + field].astype("Int64")
    return result.rename_axis("id").reset_index()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    earlier(parser.parse_args().data).to_csv(OUT / "earlier.csv", index=False)
