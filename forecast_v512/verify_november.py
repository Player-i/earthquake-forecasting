"""Optionally recheck the five November issue deadlines against public Git history.

Run with a path to the published November CSV and a local SCEDC cache.
This does not score any forecasts, import training code or download catalogs.
"""
import argparse
import csv
from datetime import datetime, timedelta, timezone
from hashlib import sha1, sha256
import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen


SOURCE = "https://api.github.com/repos/SCEDC/SCEDC-catalogs"
NAME = "SCEC_DC/2026.catalog"
DIGEST = "b9d98f294dcb0c939906bc836740e14900b546c729fef658ca8098b93d0cf1a4"


def github(endpoint, **params):
    with urlopen(SOURCE + "/" + endpoint + "?" + urlencode(params), timeout=90) as f:
        return json.load(f)


def time(record):
    return datetime.fromisoformat(record["commit"]["committer"]["date"])


def verify(manifest, cache):
    if sha256(manifest.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Unexpected November manifest")
    dates = [datetime(2026, 11, n, tzinfo=timezone.utc) for n in (1, 8, 15, 22, 29)]
    rows = list(csv.DictReader(manifest.read_text(encoding="ascii").splitlines()))
    history = github("commits", path=NAME,
                     since="2026-10-29T00:00:00Z", until="2026-12-13T00:00:00Z", per_page=100)
    if not 2 <= len(history) < 100:
        raise ValueError("Incomplete query")
    for new, old in zip(history, history[1:]):
        if [p["sha"] for p in new["parents"]] != [old["sha"]] or time(old) >= time(new):
            raise ValueError("Nonconsecutive or out-of-order commit history")
    if time(history[-1]) > dates[0]-timedelta(hours=36) or time(history[0]) < dates[-1]+timedelta(days=7):
        raise ValueError("Insufficient time coverage")

    def check_file(commit, digest):
        f = (cache / (commit + "-2026.catalog")).read_bytes()
        expected = github("contents/" + NAME, ref=commit)
        git_id = sha1(b"blob " + str(len(f)).encode() + b"\0" + f).hexdigest()
        if git_id != expected["sha"] or sha256(f).hexdigest() != digest:
            raise ValueError("Catalog hash mismatch")

    for row, date in zip(rows, dates, strict=True):
        record = next(r for r in history if time(r) < date)
        if (row["issue"] != date.date().isoformat() or row["commit"] != record["sha"]
                or datetime.fromisoformat(row["utc"]) != time(record)
                or date-time(record) > timedelta(hours=36)):
            raise ValueError("Incorrect or stale issue snapshot")
        if row["revision"] != history[0]["sha"] or datetime.fromisoformat(row["revision_utc"]) != time(history[0]):
            raise ValueError("Incorrect reference revision")
        check_file(row["commit"], row["sha256"])
    check_file(rows[0]["revision"], rows[0]["revision_sha256"])
    print("Verified five November deadlines, the common target revision and all six catalog hashes.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("cache", type=Path)
    args = parser.parse_args()
    verify(args.manifest, args.cache)
