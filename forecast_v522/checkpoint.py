"""Metadata gate only. Never read an outcome or uncommitted workspace ledger."""
from datetime import datetime, timezone
from pathlib import Path
import subprocess

from forecast_v513.panel import panel

FINAL = tuple(panel())[-1].label_deadline


def status(now, repo):
    if now.tzinfo is None or now.utcoffset() is None:
        raise ValueError("Require an aware timestamp")
    if now < FINAL:
        return f"Sealed through the final deadline {FINAL.isoformat()}"
    for name in ("README.md", "weeks.csv"):
        ref = "HEAD:results/v5.13/" + name
        result = subprocess.run(["git", "-C", str(repo), "cat-file", "-t", ref],
                                capture_output=True, text=True)
        if result.returncode or result.stdout.strip() != "blob":
            return f"Blocked pending committed {ref}"
    return "Original files present. Verify complete V5.13 replay, hashes and all 13 pairs before analysis."


if __name__ == "__main__":
    print(status(datetime.now(timezone.utc), Path(__file__).resolve().parents[1]))
