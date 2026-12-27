"""Check exact unmarked weekly verification queries by independent catalog parsing."""
import argparse
from collections import Counter
import csv
from datetime import datetime, timedelta
from hashlib import sha256
import math
from pathlib import Path
import re
from subprocess import check_output

MANIFEST = Path(__file__).resolve().parents[1] / "forecast_v518/verification.csv"
PIN = "fd744318eb9b0cc6b903871b87cdd3a643f64ef9d09132b995d21eb935bf51c0"
WEEK = timedelta(days=7)


def targets(raw, week):
    """Return ID to millisecond time and integer reporting cell, with half-open weeks."""
    footer = re.search(rb"### Number of rows returned:\s*(\d+)\s*$", raw)
    seen, result = set(), {}
    for line in raw.splitlines():
        if not line.strip() or line.startswith(b"#"):
            continue
        f = line.split()
        if len(f) != 13 or not f[10].isdigit() or f[10] in seen:
            raise ValueError("Bad or repeated catalog ID")
        seen.add(f[10])
        if f[2:4] != [b"eq", b"l"]:
            continue
        m, lat, lon = map(float, (f[4], f[6], f[7]))
        if not (m >= 2 and math.floor(m / .1 + .5) >= 30 and
                32 <= lat <= 37 and -122 <= lon <= -114):
            continue
        t = datetime.fromisoformat(f[0].decode().replace("/", "-") + "T" + f[1].decode())
        if t.year != week.year:
            raise ValueError("Bad origin year")
        t = t.replace(microsecond=0) + timedelta(milliseconds=round(t.microsecond / 1000))
        if week <= t < week + WEEK:
            result[f[10]] = (t, *(math.floor(x / .001 + .5 + 1e-9) for x in (lat, lon)))
    if not footer or int(footer[1]) != len(seen):
        raise ValueError("Incomplete file")
    return result


def compare(a, b):
    shared = a.keys() & b.keys()
    return Counter(d28=len(a), annual=len(b), only_d28=len(a.keys() - shared),
                   only_annual=len(b.keys() - shared),
                   changed_ms=sum(a[k][0] != b[k][0] for k in shared),
                   changed_cell=sum(a[k][1:] != b[k][1:] for k in shared),
                   mismatched_weeks=int(a != b))


def audit(repo):
    if sha256(MANIFEST.read_bytes()).hexdigest() != PIN:
        raise ValueError("Verification manifest changed")
    with MANIFEST.open() as stream:
        rows = {(r["week"], r["deadline"]): r for r in csv.DictReader(stream)}
    for start, count in (("2024-09-15", 15), ("2025-02-02", 47)):
        stats = Counter(weeks=count)
        seen = {"d28": set(), "annual": set()}
        for i in range(count):
            week = datetime.fromisoformat(start) + i * WEEK
            panel = {}
            for key in seen:
                row = rows[str(week.date()), key]
                raw = check_output(["git", "--no-replace-objects", "-C", repo,
                                    "cat-file", "blob", row["blob"]])
                if sha256(raw).hexdigest() != row["sha256"]:
                    raise ValueError("Catalog digest mismatch")
                panel[key] = targets(raw, week)
                if seen[key].intersection(panel[key]):
                    raise ValueError("Repeated target across weeks")
                seen[key].update(panel[key])
            stats.update(compare(panel["d28"], panel["annual"]))
        yield start[:4], dict(stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    for year, counts in audit(args.archive):
        print(year, counts)
