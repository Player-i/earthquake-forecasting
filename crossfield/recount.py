"""Independently verify counts and outcomes for the fixed crossfield test rows.

Run python -m crossfield.recount /path/to/monthly/parquet/directory.
This checks the supplied cohort, not the selection or model fitting procedures.
"""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results" / "crossfield"
HOUR = 3_600_000
DAY = 24 * HOUR


def catalog(directory):
    entries = [line.split() for line in (HERE / "newer.sha256").read_text().splitlines()]
    months = {f"{year}-{month:02}.parquet" for year, end in [(2025, 12), (2026, 10)]
              for month in range(1, end)}
    if len(entries) != len(months) or {name for _, name in entries} != months:
        raise ValueError("Unexpected month list in newer.sha256")
    frames = []
    for digest, name in entries:
        path = directory / name
        if sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"{path} failed SHA-256 verification")
        frames.append(pd.read_parquet(path))
    raw = pd.concat(frames).set_index("id").sort_values("time")
    if not raw.index.is_unique:
        raise ValueError("Duplicate catalog IDs")
    raw["ms"] = (raw.time - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta("1ms")
    return raw


def distance_km(events, lat, lon):
    phi = np.radians(events.latitude.to_numpy())
    center = np.radians(lat)
    half_delta = np.radians(events.longitude.to_numpy() - lon) / 2
    h = np.sin((phi - center) / 2)**2 + np.cos(center) * np.cos(phi) * np.sin(half_delta)**2
    return 111.12 * np.degrees(2 * np.arcsin(np.sqrt(np.clip(h, 0, 1))))


def recount(directory):
    raw = catalog(directory)
    rows = pd.read_csv(RESULTS / "test.csv", float_precision="round_trip",
                       usecols=lambda col: col not in {"learned", "etas", "omori", "p"})
    labels = pd.read_csv(RESULTS / "labels.csv")
    panel = rows.merge(labels, on="id", how="outer", validate="one_to_one", indicator=True)
    if len(panel) != 521 or not panel["_merge"].eq("both").all():
        raise ValueError("Expected exactly 521 matched test and label IDs")

    for row in panel.itertuples(index=False):
        main = raw.loc[row.id]
        ms = int(main.ms)
        year = main.time.year
        cutoff = ms + 2 * DAY
        start = (cutoff // HOUR + 1) * HOUR
        end = start + 7 * DAY
        radius = max(10, 10 ** (-2.44 + 0.59 * main.mag))
        limit = {2025: "2025-12-01", 2026: "2026-10-01"}[year]
        if (main.type != "earthquake" or main.mag < 3.95 or not -5 <= main.depth <= 700
                or main.time.month < 2 or pd.Timestamp(end, unit="ms", tz="UTC") > pd.Timestamp(limit, tz="UTC")):
            raise ValueError(f"{row.id} invalid trigger or date range")

        # (mainshock, cutoff] for inputs, [start, end) for outcomes.
        events = raw.iloc[raw.ms.searchsorted(ms, side="right"):raw.ms.searchsorted(end)]
        inside = (distance_km(events, main.latitude, main.longitude) <= radius)
        local = events[inside & events.depth.between(-5, 700) & events.type.eq("earthquake")]
        history = local.loc[local.ms <= cutoff, "mag"]
        first = local.loc[local.ms <= ms + DAY, "mag"]
        target = local.loc[local.ms >= start, "mag"]
        expected = dict(year=year, ms_time=ms, cat_end=cutoff, t0=start, t1=end, age=2,
                        start=(start - ms) / DAY, mag=main.mag, depth=main.depth,
                        lat=main.latitude, lon=main.longitude, reg_lat=main.latitude,
                        reg_lon=main.longitude, radius=radius, min_depth=-5, max_depth=700,
                        mcat=3, has_day1=1, d1_3=first.ge(2.95).sum(), d1_4=first.ge(3.95).sum(),
                        y4=int(target.ge(3.95).any()))
        expected.update({f"n{m}": history.ge(m - 0.05).sum() for m in range(3, 8)})
        if not expected["n3"]:
            raise ValueError(f"{row.id} no qualifying activity")
        for field, value in expected.items():
            observed = getattr(row, field)
            if field in {"radius", "start"} and np.isclose(observed, value, rtol=0, atol=1e-10):
                continue
            if observed != value:
                raise ValueError(f"{row.id} {field} recorded {observed}, recomputed {value}")
    print(f"PASS: 20 SHA-256 hashes, {len(raw)} source events, {len(panel)} unique matched weeks; "
          f"all trigger metadata, clocks, circles, {7 * len(panel)} counts and {len(panel)} labels agree.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    recount(parser.parse_args().directory)
