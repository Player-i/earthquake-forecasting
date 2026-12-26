"""Audit 2024 Sunday releases against Git history and a local annual archive."""
import argparse
import csv
from datetime import datetime, timedelta, timezone
from hashlib import sha1, sha256
import re
import subprocess
import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

URL = "https://api.github.com/repos/SCEDC/SCEDC-catalogs/commits"
REFERENCE = "b4e210dc5639cc413ad78937bc592925bfa8edbf"
DIGEST = "31d48de01cfa91f21fd3f8d8489a7b65074dc1488b36df8d297b1e533ccfd1d6"


def history(**filters):
    result = []
    for page in range(1, 10):
        params = dict(**filters, since="2024-09-10T00:00:00Z", until="2025-02-01T00:00:00Z",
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


def git(repository, *args):
    return subprocess.check_output(["git", "-C", repository, *args], text=True).strip()


def local_history(repository):
    """Read the pinned chain from a clone containing history back to September 8."""
    args = ["log", "--since=2024-09-10T00:00:00Z", "--format=%H %ct %P", REFERENCE]
    chain = []
    for line in git(repository, *args).splitlines():
        sha, seconds, *parents = line.split()
        date = datetime.fromtimestamp(int(seconds), timezone.utc).isoformat().replace("+00:00", "Z")
        chain.append(dict(sha=sha, commit=dict(committer=dict(date=date)),
                          parents=[dict(sha=p) for p in parents]))
    edited = {line.split()[0] for line in git(repository, *args, "--", "SCEC_DC/2024.catalog").splitlines()}
    return chain, [r for r in chain if r["sha"] in edited]


def check(manifest, cache, chain, changed, repository=None):
    if (chain[0]["sha"] != REFERENCE or stamp(chain[0]) != "2025-01-31T00:00:01Z"
            or not all([p["sha"] for p in a["parents"]] == [b["sha"]] and time(a) > time(b)
                       for a, b in zip(chain, chain[1:]))):
        raise ValueError("Wrong reference or broken ancestry")
    edits = {r["sha"] for r in changed}
    if [(r["sha"], stamp(r)) for r in changed] != [
            (r["sha"], stamp(r)) for r in chain if r["sha"] in edits]:
        raise ValueError("Inconsistent file history")

    def verify_file(commit, digest):
        data = (cache/(commit+"-2024.catalog")).read_bytes()
        if sha256(data).hexdigest() != digest:
            raise ValueError("Catalog digest mismatch")
        footer = re.search(br"### Number of rows returned:\s*(\d+)\s*$", data)
        count = sum(bool(s.strip()) and not s.startswith(b"#") for s in data.splitlines())
        if not footer or int(footer[1]) != count:
            raise ValueError("Incomplete catalog")
        if repository is not None:
            blob = sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()
            if blob != git(repository, "rev-parse", commit+":SCEC_DC/2024.catalog"):
                raise ValueError("Git blob mismatch")

    verify_file(REFERENCE, DIGEST)
    with manifest.open() as stream:
        rows = list(csv.DictReader(stream))
    start = datetime(2024, 9, 15, tzinfo=timezone.utc)
    for i, row in zip(range(15), rows, strict=True):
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
    print("Verified 15 pairs against Git history and local catalog digests.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--git", type=Path, help="SCEDC-catalogs clone with history since 2024-09-08")
    args = parser.parse_args()
    if args.git is not None:
        check(args.manifest, args.cache, *local_history(args.git), repository=args.git)
    else:
        check(args.manifest, args.cache, history(), history(path="SCEC_DC/2024.catalog"))
