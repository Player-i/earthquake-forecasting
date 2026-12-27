"""Replay the conditional spatial comparison from eight pinned SCEDC files."""
import argparse
import csv
import hashlib
from datetime import date, timedelta
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from scipy.special import ndtr

HERE = Path(__file__).resolve().parent
BASE = "https://raw.githubusercontent.com/SCEDC/SCEDC-catalogs"
LOW = np.array([35.4, -118.1])
HIGH = np.array([36.2, -117.1])
KM = 6371 * np.pi / 180 * np.array([1., np.cos(np.radians(35.8))])
STEP = 0.001
CELLS = int(np.prod(np.rint((HIGH - LOW) / STEP)))
QUALITY = {"A": 1., "B": 0.75, "C": 0.5, "D": 0.25}
WIDTHS = (1, 2, 5)
PAIRS = {
    "quality": ("weighted", "early"),
    "drop_old_only": ("common_old", "early"),
    "coordinates": ("common_new", "common_old"),
    "add_new_only": ("revised", "common_new"),
    "all_revisions": ("revised", "early"),
}


def catalog(folder, row):
    path = folder / (row["commit"] + ".catalog")
    if path.exists():
        raw = path.read_bytes()
    else:
        url = f"{BASE}/{row['commit']}/SCEC_DC/2019.catalog"
        with urlopen(url, timeout=90) as response:
            raw = response.read()
    # Verify Git's blob ID (header, byte count, NUL and exact contents).
    blob = hashlib.sha1(b"blob %d\0" % len(raw) + raw).hexdigest()
    if blob != row["blob"]:
        raise ValueError(f"Unexpected contents for {path}")
    if not path.exists():
        path.write_bytes(raw)
    return raw.decode("ascii").splitlines()


def select(lines, day, minimum=-np.inf):
    events = {}
    prefix = day.strftime("%Y/%m/%d ")
    for line in lines:
        if not line.startswith(prefix):
            continue
        fields = line.split()
        if fields[2:4] != ["eq", "l"]:
            continue
        if len(fields) != 13:
            raise ValueError(line)
        lat, lon = map(float, fields[6:8])
        if not (LOW[0] <= lat < HIGH[0] and LOW[1] <= lon < HIGH[1]):
            continue
        key, mag = fields[10], float(fields[4])
        if key in events:
            raise ValueError(f"Duplicate event {key}")
        if mag >= minimum:
            events[key] = (lat, lon, mag, fields[9])
    return events


def positions(events, keys):
    return np.array([events[key][:2] for key in keys], dtype=float).reshape(-1, 2)


def shifts(early, revised, keys):
    a, b = [np.radians(positions(events, keys)) for events in (early, revised)]
    terms = np.sin((a - b) / 2)**2
    h = terms[:, 0] + np.cos(a[:, 0]) * np.cos(b[:, 0]) * terms[:, 1]
    return 2 * 6371 * np.arcsin(np.sqrt(h))


def cell_mass(sources, targets, width, weights=None):
    """Unit mass per map. Each source kernel is truncated to the reporting box."""
    if not len(sources):
        raise ValueError("Empty history")
    masses = np.ones((len(targets), len(sources)))
    for axis in range(2):
        x = sources[:, axis]
        scale = KM[axis] / width
        delta = (targets[:, axis, None] - x) * scale
        half = STEP * scale / 2
        norm = ndtr((HIGH[axis] - x) * scale - half) - ndtr((LOW[axis] - x) * scale - half)
        masses *= (ndtr(delta + half) - ndtr(delta - half)) / norm
    return 0.05 / CELLS + 0.95 * np.average(masses, axis=1, weights=weights)


def compare(early, revised, targets, common, width):
    old = positions(early, early)
    weights = [QUALITY[v[3]] for v in early.values()]
    maps = {
        "early": cell_mass(old, targets, width),
        "weighted": cell_mass(old, targets, width, weights),
        "common_old": cell_mass(positions(early, common), targets, width),
        "common_new": cell_mass(positions(revised, common), targets, width),
        "revised": cell_mass(positions(revised, revised), targets, width),
    }
    return {k: np.log(maps[a] / maps[b]) for k, (a, b) in PAIRS.items()}


def counts(day, early, revised, common):
    km = shifts(early, revised, common)
    m3 = {k for k, r in revised.items() if r[2] >= 3}
    old3 = {k for k, r in early.items() if r[2] >= 3}
    return dict(origin=day, early=len(early), revised=len(revised), common=len(common),
                median_km=round(float(np.median(km)), 5), moved_ge_1km=int((km >= 1).sum()),
                early_m2=sum(r[2] >= 2 for r in early.values()),
                revised_m2=sum(r[2] >= 2 for r in revised.values()),
                early_m3=len(old3), revised_m3=len(m3), common_m3=len(old3 & m3),
                crossed_up=len((m3 - old3) & early.keys()),
                added_m3=len(m3 - early.keys()), lost_m3=len(old3 - m3))


def scores(label, width, groups):
    values = {k: np.concatenate([g[k] for g in groups]) for k in PAIRS}
    return dict(target=label, width_km=width, n=len(values["quality"]),
                **{k: round(float(v.mean()), 8) for k, v in values.items()})


def save(path, rows):
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run(data, output):
    data.mkdir(parents=True, exist_ok=True)
    with (HERE / "versions.csv").open() as f:
        versions = {r["day"]: r for r in csv.DictReader(f)}
    mature = catalog(data, versions.pop("revised"))
    daily, summary = [], []
    outcomes = {w: {} for w in WIDTHS}
    for release, row in versions.items():
        origin = date.fromisoformat(release) - timedelta(days=1)
        target = origin + timedelta(days=2)
        early = select(catalog(data, row), origin)
        revised = select(mature, origin)
        common = sorted(early.keys() & revised.keys())
        daily.append(counts(origin, early, revised, common))
        future = select(mature, target, minimum=3.)
        for w in WIDTHS:
            result = compare(early, revised, positions(future, future), common, w)
            outcomes[w][target] = result
            summary.append(scores(target, w, [result]))
    for w, by_day in outcomes.items():
        busiest = max(by_day, key=lambda d: len(by_day[d]["quality"]))
        summary.append(scores("all", w, by_day.values()))
        summary.append(scores(f"without_{busiest}", w, [v for d, v in by_day.items() if d != busiest]))
    output.mkdir(parents=True, exist_ok=True)
    save(output / "counts.csv", daily)
    save(output / "spatial.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.data, args.output)
