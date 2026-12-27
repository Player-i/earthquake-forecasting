"""Check the release boundary without opening any outcomes in development."""
import argparse
import hashlib
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
FLAG = "CLOSED_ASSESSMENT.md"
# These already published V5 manifests describe issue geometry and clocks only.
ISSUES = {"results/v5.23/manifest.csv", "results/v5.24/manifest.csv", "results/v5.31/manifest.csv"}


def inventory():
    closed = {}
    for row in (ROOT / "release/closed.sha256").read_text().splitlines():
        digest, name = row.split("  ", 1)
        if name in closed or len(digest) != 64 or Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError(f"Invalid archive entry {name}")
        closed[name] = digest
    local = set((ROOT / "release/local-only.txt").read_text().splitlines())
    if not closed or not local or local.intersection(closed):
        raise ValueError("Empty or overlapping release inventories")
    return closed, local


def check(root, paths, closed, local, replay):
    errors = [f"Local-only material: {p}" for p in sorted(local & paths)]
    if replay:
        for p, expected in closed.items():
            if p not in paths or hashlib.sha256((root / p).read_bytes()).hexdigest() != expected:
                errors.append(f"Missing or changed archive entry: {p}")
        if FLAG not in paths:
            errors.append("Missing archive notice")
    else:
        blocked = {FLAG, *closed}
        signatures = set(closed.values())
        for p in sorted(paths - local):
            if p in blocked or ("/evaluation/" in p and not p.startswith("results/seven/evaluation/")):
                errors.append(f"Assessment path: {p}")
            elif p not in ISSUES and Path(p).suffix.lower() in (".csv", ".json", ".jsonl", ".parquet", ".zip", ".pdf"):
                if hashlib.sha256((root / p).read_bytes()).hexdigest() in signatures:
                    errors.append(f"Copied assessment file: {p}")
    if errors:
        raise ValueError("\n".join(errors))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true", help="Verify a dedicated closed-results checkout")
    replay = parser.parse_args().replay
    tracked = set(subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT).decode().split("\0")) - {""}
    closed, local = inventory()
    check(ROOT, tracked, closed, local, replay)
    print(f"Verified {'replay' if replay else 'development'} checkout against {len(closed)} closed and {len(local)} local-only paths")
