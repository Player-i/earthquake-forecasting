"""Check elapsed V5.17 label deadlines using commit metadata only."""
from datetime import datetime, timedelta, timezone
import json
from subprocess import check_output
import sys

from .calendar_lock import select, windows

TIP = "5dc6087fe67470bcac3464d3f605d580c6abaf77"
LIMIT = timedelta(hours=36)


def history(repo):
    """Read the pinned SCEDC chain, including a release before the first deadline."""
    log = check_output(["git", "--no-replace-objects", "-C", repo, "log",
                        "--first-parent", "--format=%H %ct %P", "-n", "330", TIP],
                       text=True)
    expected = TIP
    chain = []
    for line in log.splitlines():
        sha, stamp, *parents = line.split()
        if sha != expected:
            raise ValueError("Broken first-parent chain")
        chain.append((datetime.fromtimestamp(int(stamp), timezone.utc), sha))
        expected = parents[0] if parents else None
    return chain


def check(chain):
    deadlines = {w.deadline: w.frozen for w in windows()}
    if not chain or chain[-1][0] >= min(deadlines):
        raise ValueError("Missing history before first deadline")
    if any(a[0] <= b[0] for a, b in zip(chain, chain[1:])):
        raise ValueError("Ambiguous release order")
    elapsed = 0
    stale = []
    for cutoff, week in deadlines.items():
        if cutoff > chain[0][0]:
            continue
        elapsed += 1
        try:
            select(chain, cutoff, LIMIT)
        except ValueError as error:
            if str(error) != "Stale archive":
                raise
            i = next(i for i, (t, _) in enumerate(chain) if t < cutoff)
            before, parent = chain[i]
            after, child = chain[i-1]
            stale.append(dict(week=week.date().isoformat(), deadline=cutoff.isoformat(),
                              age_seconds=int((cutoff-before).total_seconds()),
                              prior=parent, prior_utc=before.isoformat(),
                              next_commit=child, next_utc=after.isoformat()))
    return dict(tip=chain[0][1], through=chain[0][0].isoformat(), elapsed=elapsed,
                pending=len(deadlines)-elapsed, stale=stale)


if __name__ == "__main__":
    print(json.dumps(check(history(sys.argv[1])), indent=2))
