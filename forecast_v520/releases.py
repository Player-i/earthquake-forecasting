"""Pin SCEDC release trees for the two five-week New Year panels."""
import argparse
import csv
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path

from forecast_v518.releases import DAY, chain, choose, contents, git, parse, save

MANIFEST = Path(__file__).with_name("manifest.csv")
PIN = "229757582fb8e84807fff9933c48f6da6a71469fb1d1250b7ba7040a4770043d"


def windows():
    for start in ("2024-12-29", "2025-12-28"):
        first = datetime.fromisoformat(start).replace(tzinfo=timezone.utc)
        for i in range(5):
            issue = first + 7*i*DAY
            for side, offset in (("early", -1), ("late", 0), ("label", 35)):
                cutoff = issue + offset*DAY
                for year in range(first.year, cutoff.year+1):
                    yield dict(panel=str(first.year), issue=str(issue.date()), side=side,
                               cutoff=cutoff.isoformat(), year=str(year))


def plan(repo):
    history = chain(repo)
    for row in windows():
        stamp, commit, tree = choose(history, datetime.fromisoformat(row["cutoff"]))
        spec = f"{tree}:SCEC_DC/{row['year']}.catalog"
        blob = git(repo, "rev-parse", spec).decode().strip()
        yield dict(panel=row["panel"], issue=row["issue"], side=row["side"],
                   cutoff=row["cutoff"], utc=stamp.isoformat(), commit=commit,
                   tree=tree, year=row["year"], blob=blob)


def schedule():
    if sha256(MANIFEST.read_bytes()).hexdigest() != PIN:
        raise ValueError("Unexpected bridge manifest")
    with MANIFEST.open() as f:
        rows = list(csv.DictReader(f))
    for row, expected in zip(rows, windows(), strict=True):
        if any(row[k] != v for k, v in expected.items()):
            raise ValueError("Unexpected panel, issue, deadline or year")
        age = datetime.fromisoformat(row["cutoff"]) - datetime.fromisoformat(row["utc"])
        if not 0*DAY < age <= 1.5*DAY:
            raise ValueError("Late or stale archive")
    return rows


def reconstruct(repo, folder):
    folder.mkdir(parents=True, exist_ok=True)
    rows = list(plan(repo))
    previous = None
    for row in rows:
        raw = contents(repo, row["blob"])
        row["sha256"] = sha256(raw).hexdigest()
        ids, _ = parse(raw, int(row["year"]))
        key = row["issue"], row["side"]
        if key != previous:
            seen = set()
            previous = key
        if seen.intersection(ids):
            raise ValueError("Repeated ID across annual files")
        seen.update(ids)
        path = folder / f"{row['commit']}-{row['year']}.catalog"
        if path.exists():
            if path.read_bytes() != raw:
                raise ValueError("Different cached catalog")
        else:
            with path.open("xb") as f:
                f.write(raw)
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("repo", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--export", type=Path, help="Also save to a new CSV for comparison")
    args = p.parse_args()
    if (rows := reconstruct(args.repo, args.folder)) != schedule():
        raise ValueError("Release tree or digest mismatch")
    if args.export:
        save(args.export, rows)
    print("Verified", len(rows), "SCEDC year files")
