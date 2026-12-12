"""Load the pinned SCEDC snapshots, keeping future reports out of histories."""
import csv
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
URL = "https://raw.githubusercontent.com/SCEDC/SCEDC-catalogs"
YEARS = (2018, 2020, 2021, 2022, 2023, 2024, 2025)
ISSUES = [f"{y}-{m:02}-{d:02}" for y in YEARS for m in range(2, 13) for d in (6, 20)
          if (y, m, d) != (2018, 11, 6)]
FIRST_TEST = "2023-02-06"
DAY = pd.Timedelta(days=1)
HASHES = {
    "background.csv": "5beb8083d890487f3c9fd5929f7b707660b60b71888ca246b1f81ec2cfedb5b1",
    "releases.csv": "7a94ded1fc73aad8c9836f7ea144fd8926c51b7a6c2f19ae9ef157a889a3ca85",
}


@dataclass(frozen=True)
class Release:
    issue: str
    early: pd.DataFrame
    later: pd.DataFrame | None
    targets: pd.DataFrame


def _manifest(name):
    text = (ROOT / name).read_text(encoding="ascii")
    if sha256(text.encode("ascii")).hexdigest() != HASHES[name]:
        raise ValueError(f"Changed release manifest: {name}")
    return list(csv.DictReader(text.splitlines()))


def _check(background, rows):
    if [r["issue"] for r in rows] != ISSUES or len({r["commit"] for r in rows}) != len(rows):
        raise ValueError("Unexpected or repeated issue dates or snapshots")
    if len(background) != 1 or background[0]["year"] != "2017":
        raise ValueError("Expected one 2017 background release")
    annual = {2017: tuple(background[0][k] for k in ("commit", "utc", "sha256"))}
    for r in rows:
        start = pd.Timestamp(r["issue"], tz="UTC")
        stamp = pd.Timestamp(r["utc"])
        if stamp.tz is None or not start - pd.Timedelta(hours=36) <= stamp < start:
            raise ValueError(f"Unavailable or stale snapshot at {start}")
        rev = tuple(r[k] for k in ("revision", "revision_utc", "revision_sha256"))
        if annual.setdefault(start.year, rev) != rev:
            raise ValueError("Inconsistent reference release within year")
    for year, (_, stamp, _) in annual.items():
        deadline = pd.Timestamp(f"{year+1}-02-01", tz="UTC")
        time = pd.Timestamp(stamp)
        if time.tz is None or not deadline - DAY <= time < deadline:
            raise ValueError(f"Invalid annual release for {year}")
        if year < 2023 and time >= pd.Timestamp(FIRST_TEST, tz="UTC"):
            raise ValueError("Evaluation data in calibration releases")


def _catalog(folder, year, commit, digest):
    path = folder / f"{commit}-{year}.catalog"
    if path.exists():
        raw = path.read_bytes()
    else:
        with urlopen(f"{URL}/{commit}/SCEC_DC/{year}.catalog", timeout=90) as response:
            raw = response.read()
    if sha256(raw).hexdigest() != digest:
        raise ValueError(f"Unexpected SCEDC checksum for {path}")
    if not path.exists():
        path.write_bytes(raw)
    names = "date time kind region mag scale lat lon depth quality eid nph ngrm".split()
    frame = pd.read_csv(BytesIO(raw), sep=r"\s+", comment="#", names=names,
                        dtype={"eid": str, "quality": str, "mag": float, "lat": float,
                               "lon": float, "nph": int}, keep_default_na=False)
    if not frame.eid.str.isdigit().all() or not frame.eid.is_unique:
        raise ValueError("Invalid or duplicate event ID in snapshot")
    frame = frame.loc[(frame.kind == "eq") & (frame.region == "l")].copy()
    frame["origin"] = pd.to_datetime(frame.date + " " + frame.time,
                                     format="%Y/%m/%d %H:%M:%S.%f", utc=True)
    if not frame.origin.dt.year.eq(year).all() or not np.isfinite(frame[["lat", "lon", "mag"]]).all().all():
        raise ValueError(f"Invalid origin year or report values in {path}")
    return frame[["origin", "eid", "mag", "lat", "lon", "quality", "nph"]]


def _events(frame, start, end, issue, targets=False):
    rows = frame.loc[(frame.origin >= start) & (frame.origin < end)].reset_index(drop=True)
    elapsed = rows.pop("origin") - issue
    rows.insert(1, "age", -elapsed / DAY)
    if targets:
        rows["day"] = (elapsed // DAY).astype(int)
    return rows


def load(folder):
    """Return a fixed 2017 background, calibration releases and evaluation releases."""
    bg, rows = _manifest("background.csv"), _manifest("releases.csv")
    _check(bg, rows)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    original = _catalog(folder, 2017, bg[0]["commit"], bg[0]["sha256"])
    first = pd.Timestamp(ISSUES[0], tz="UTC")
    background = _events(original, pd.Timestamp("2017-01-01", tz="UTC"), first, first)
    train, test = [], []
    year = None
    for r in rows:
        issue = pd.Timestamp(r["issue"], tz="UTC")
        if issue.year != year:
            year = issue.year
            reference = _catalog(folder, year, r["revision"], r["revision_sha256"])
        snapshot = _catalog(folder, year, r["commit"], r["sha256"])
        window = (issue - 30*DAY, pd.Timestamp(r["utc"]), issue)
        early = _events(snapshot, *window)
        training = r["issue"] < FIRST_TEST
        later = _events(reference, *window) if training else None
        targets = _events(reference, issue, issue + 7*DAY, issue, targets=True)
        release = Release(r["issue"], early, later, targets)
        (train if training else test).append(release)
    return background, train, test
