"""Read-only audit of retained cases after label release.

Run python -m globalbench.recount /workspace/quake-work/world.
Recompute from the keyed catalog only. This checks retained rows, not whether
the selection omitted cases or the supplementary catalog is complete.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


RESULTS = Path(__file__).resolve().parents[1] / "results" / "globalbench"
HOUR = 3_600_000
DAY = 24 * HOUR


def check(condition, message):
    if not condition:
        raise ValueError(message)


def january(year):
    return pd.Timestamp(f"{year}-01-01", tz="UTC").value // 1_000_000


def km(lat, lon, other_lat, other_lon):
    """Great-circle distance by the haversine formula, including date-line crossings."""
    a = np.sin(np.radians(other_lat - lat) / 2) ** 2
    a += (np.cos(np.radians(lat)) * np.cos(np.radians(other_lat))
          * np.sin(np.radians(other_lon - lon) / 2) ** 2)
    return 111.12 * np.degrees(2 * np.arcsin(np.sqrt(np.clip(a, 0, 1))))


def primary(folder):
    data = pd.read_parquet(
        folder / "catalog" / "catalog.parquet",
        columns=["id", "type", "time", "latitude", "longitude", "depth", "mag"],
        filters=[("year", ">=", 2003), ("year", "<=", 2021)],
    )
    data["time"] = pd.to_datetime(data.time, utc=True).to_numpy("datetime64[ms]").astype("int64")
    first, end = january(2004) - 30 * DAY, january(2022)
    keep = (data.type.eq("earthquake") & data.mag.ge(2.5)
            & data.depth.between(-5, 700) & data.latitude.between(-90, 90)
            & data.longitude.between(-180, 180)
            & data.time.ge(first) & data.time.lt(end))
    data = data.loc[keep].sort_values(["time", "id"]).reset_index(drop=True)
    check(data.id.notna().all() and data.id.is_unique, "Missing or repeated source ID")
    check(np.diff(np.r_[first, data.time, end]).max() < DAY, "Full-day primary gap")
    return data


def read(name):
    return pd.read_csv(RESULTS / name, dtype={"id": str}, keep_default_na=False,
                       float_precision="round_trip")


def check_cells(cases):
    """Compare all simultaneous cells, including across partition boundaries."""
    check(cases.id.is_unique and cases.ms_time.is_monotonic_increasing
          and cases.t1.is_monotonic_increasing, "Duplicate or unordered cases")
    lat, lon, radius = (cases[c].to_numpy() for c in ("lat", "lon", "radius"))
    stop = cases.t1.to_numpy()
    first = 0
    for i, t in enumerate(cases.ms_time):
        while first < i and stop[first] <= t:
            first += 1
        d = km(lat[i], lon[i], lat[first:i], lon[first:i])
        check((d > radius[i] + radius[first:i]).all(), f"{cases.id.iloc[i]} overlapping cell")


def recount(data, cases, split):
    held = split == "test"
    begin = january(2017 if held else 2004)
    end = january(2022) if held else january(2017) - 28 * DAY
    check(len(cases) > 0 and cases.y.isin([0, 1]).all(), f"{split} missing cases or invalid y")
    history = read(f"{split}_history.csv")
    group = pd.Index(cases.id).get_indexer(history.id)
    check((group >= 0).all() and (np.diff(group) >= 0).all(), f"{split} unknown or unordered history")
    edges = np.searchsorted(group, np.arange(len(cases) + 1))
    ms, hm, hr = (history[c].to_numpy() for c in ("ms", "mag", "r"))
    check(history.ms.between(1, 2 * DAY).all() and history.r.between(0, 1).all()
          and (hm >= 0.95).all(), f"{split} out-of-window history")

    t = data.time.to_numpy()
    lat, lon, mag, depth = (data[c].to_numpy(dtype=float)
                            for c in ("latitude", "longitude", "mag", "depth"))
    triggers = np.flatnonzero(mag >= 3.95)
    radii = np.maximum(10, np.power(10.0, 0.59 * mag[triggers] - 2.44))
    trigger_times = t[triggers]
    indices = pd.Index(data.id).get_indexer(cases.id)
    check((indices >= 0).all(), f"{split} mainshock absent from primary")
    positives = observations = 0
    for j, row in enumerate(cases.itertuples(index=False)):
        i = indices[j]
        origin = int(t[i])
        issue = origin + 48 * HOUR
        start = issue + HOUR - (issue % HOUR)
        stop = start + 168 * HOUR
        check(mag[i] >= 3.95 and begin <= origin and stop <= end, f"{row.id} ineligible trigger")
        check((row.lat, row.lon, row.mag, row.depth) == (lat[i], lon[i], mag[i], depth[i]),
              f"{row.id} mainshock metadata")
        check((row.ms_time, row.cat_end, row.t0, row.t1) == (origin, issue, start, stop)
              and row.year == pd.Timestamp(origin, unit="ms", tz="UTC").year
              and row.age == 2 and row.start == (start - origin) / DAY, f"{row.id} clock")
        k = np.searchsorted(triggers, i)
        radius = radii[k]
        check(np.isclose(row.radius, radius, atol=1e-10, rtol=0), f"{row.id} radius")
        if held:
            check(km(lat[i], lon[i], 34.5, -118.0) > 600 + radius, f"{row.id} exclusion cap")
        # The source is ordered by (time, ID), so earlier ties also veto a trigger.
        lo = np.searchsorted(trigger_times, origin - 30 * DAY)
        prior = triggers[lo:k]
        check((km(lat[i], lon[i], lat[prior], lon[prior]) > radius + radii[lo:k]).all(),
              f"{row.id} overlapping prior trigger")

        obs = slice(t.searchsorted(origin, side="right"), t.searchsorted(issue, side="right"))
        distances = km(lat[i], lon[i], lat[obs], lon[obs])
        inside = distances <= radius
        observed = mag[obs][inside]
        observations += len(observed)
        counts = tuple(np.count_nonzero(observed >= m) for m in (2.95, 3.95, 4.95, 5.95, 6.95))
        check(counts[0] > 0 and counts == (row.n3, row.n4, row.n5, row.n6, row.n7),
              f"{row.id} expected n3 through n7 {counts}")
        saved = slice(edges[j], edges[j + 1])
        primary_rows = hm[saved] >= 2.5
        check((np.diff(ms[saved]) >= 0).all()
              and np.array_equal(ms[saved][primary_rows], t[obs][inside] - origin)
              and np.array_equal(hm[saved][primary_rows], observed)
              and np.allclose(hr[saved][primary_rows], distances[inside] / radius,
                              atol=1e-9, rtol=0), f"{row.id} primary history")

        target = triggers[trigger_times.searchsorted(start):trigger_times.searchsorted(stop)]
        y = int((km(lat[i], lon[i], lat[target], lon[target]) <= radius).any())
        check(row.y == y, f"{row.id} expected y={y}")
        positives += y
    return {"cases": len(cases), "primary_history_rows": observations, "positives": positives}


def main(folder):
    train, test, labels = read("train.csv"), read("test.csv"), read("labels.csv")
    check("y" not in test and labels.id.equals(test.id), "Held-out label order or leakage")
    test["y"] = labels.y
    check_cells(pd.concat([train, test], ignore_index=True))
    data = primary(folder)
    report = {"train": recount(data, train, "train"), "test": recount(data, test, "test")}
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    main(parser.parse_args().folder)
