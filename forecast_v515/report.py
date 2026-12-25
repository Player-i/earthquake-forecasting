"""Offline verification of the independent 2024 period."""
import argparse
import json
from pathlib import Path

from forecast_v514 import report as paired

DEFAULT = paired.ROOT/"results/v5.15"
SOURCES = paired.SOURCES + ["forecast_v515/"+p for p in
          ("PROTOCOL.md", "manifest.csv", "verify_releases.py", "run.py", "report.py")]


def report(folder=DEFAULT, write=False):
    schedule = paired.ROOT/"forecast_v515/manifest.csv"
    meta = json.loads((folder/"run.json").read_text())
    if paired.old.digest(schedule) != meta["manifest"]:
        raise ValueError("Wrong calendar")
    rows = paired.old.read(folder/"weeks.csv")
    w = paired.verify_panel(rows, meta, paired.old.read(schedule), 2024,
                            "2024-09-11T15:37:34Z", 942000)
    return paired.publish(folder, w, write, ("all",), SOURCES)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=DEFAULT)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    print(report(args.folder, args.write).to_string(index=False))
