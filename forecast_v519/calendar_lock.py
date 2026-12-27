"""Metadata only. Reuse the original dates and seeds without opening V5.17."""
import csv
from datetime import datetime, timedelta, timezone
from subprocess import check_output
import sys

from forecast_v517.calendar_lock import FINAL, select, windows
from forecast_v517.preflight import TIP

MAX_AGE = timedelta(hours=96)
FRESH = timedelta(hours=36)


def history(repo):
    log = check_output(["git","--no-replace-objects","-C",repo,"log","--first-parent",
                        "--format=%H %ct %P","HEAD"],text=True)
    chain = []
    expected = None
    for line in log.splitlines():
        sha,stamp,*parents = line.split()
        if chain and sha != expected:
            raise ValueError("Broken first-parent history")
        chain.append((datetime.fromtimestamp(int(stamp),timezone.utc),sha))
        expected = parents[0] if parents else None
        if chain[-1][0] < next(windows()).issue - MAX_AGE:
            break
    if TIP not in {sha for _,sha in chain}:
        raise ValueError("Missing pinned ancestor")
    return chain


def calendar(chain):
    if not chain or chain[0][0] < FINAL:
        raise ValueError("Incomplete label history")
    if any(a[0]<=b[0] for a,b in zip(chain,chain[1:])):
        raise ValueError("Unordered release times")
    rows = []
    stale = set()
    for w in windows():
        row = dict(issue=w.issue.date(),week=w.frozen.date(),deadline=w.deadline.date(),
                   seed=w.seed,check_seed=w.check_seed)
        for key,cutoff in (("daily",w.issue),("sunday",w.frozen),("label",w.deadline)):
            t,sha = select(chain,cutoff,MAX_AGE)
            row[key+"_commit"] = sha
            row[key+"_utc"] = t.isoformat()
            row[key+"_age_seconds"] = int((cutoff-t).total_seconds())
            if cutoff-t > FRESH:
                stale.add(row["week"])
        rows.append(row)
    for row in rows:
        row["exclude_sensitivity"] = int(row["week"] in stale)
    return rows


if __name__ == "__main__":
    rows = calendar(history(sys.argv[1]))
    writer = csv.DictWriter(sys.stdout,fieldnames=list(rows[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
