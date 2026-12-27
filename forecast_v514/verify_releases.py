"""Audit 2025 Sunday releases against Git history and a local annual archive."""
import argparse
import csv
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

URL = "https://api.github.com/repos/SCEDC/SCEDC-catalogs/commits"
REFERENCE = "ea85d6ca65a5b965cc42ba8b99446d033eeca05d"
DIGEST = "96c251d0b6275a3d72ffc1326baeafbff0b99d9d8d4c01e88c79690bd2202d03"


def history(**filters):
    result = []
    for page in range(1, 10):
        params = dict(**filters, since="2025-01-01T00:00:00Z", until="2026-02-01T00:00:00Z",
                      per_page=100, page=page)
        with urlopen(URL+"?"+urlencode(params), timeout=90) as response:
            records = json.load(response)
        result.extend(records)
        if len(records) < 100:
            return result
    raise ValueError("Truncated commit history")


def stamp(commit):
    return commit["commit"]["committer"]["date"]


def time(commit):
    return datetime.fromisoformat(stamp(commit))


def check(manifest, cache, chain, changed):
    if (chain[0]["sha"] != REFERENCE or stamp(chain[0]) != "2026-01-31T00:00:02Z"
            or not all([p["sha"] for p in a["parents"]] == [b["sha"]] and time(a) > time(b)
                       for a, b in zip(chain, chain[1:]))):
        raise ValueError("Wrong reference or broken ancestry")
    edits = {r["sha"] for r in changed}
    if [(r["sha"], stamp(r)) for r in changed] != [
            (r["sha"], stamp(r)) for r in chain if r["sha"] in edits]:
        raise ValueError("Inconsistent file history")

    def verify_file(commit, digest):
        if sha256((cache/(commit+"-2025.catalog")).read_bytes()).hexdigest() != digest:
            raise ValueError("Catalog digest mismatch")

    verify_file(REFERENCE, DIGEST)
    with manifest.open() as stream:
        rows = list(csv.DictReader(stream))
    start = datetime(2025, 1, 5, tzinfo=timezone.utc)
    for i, row in zip(range(52), rows, strict=True):
        issue = start+timedelta(weeks=i)
        if ((row["revision"], row["revision_utc"], row["revision_sha256"])
                != (REFERENCE, stamp(chain[0]), DIGEST) or row["issue"] != str(issue.date())):
            raise ValueError("Wrong issue or target")
        for lag, prefix in [(0, ""), (1, "early_")]:
            cutoff = issue-timedelta(days=lag)
            record = next(c for c in chain if time(c) < cutoff)
            if (record["sha"] not in edits or record["sha"] != row[prefix+"commit"]
                    or row[prefix+"utc"] != stamp(record)
                    or cutoff-time(record) > timedelta(hours=36)):
                raise ValueError("Missed issue deadline")
            verify_file(record["sha"], row[prefix+"sha256"])
    print("Verified 52 pairs against Git history and local catalog digests.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("cache", type=Path)
    args = parser.parse_args()
    check(args.manifest, args.cache, history(), history(path="SCEC_DC/2025.catalog"))
