"""Replay the frozen OAF transfers from issue-time inputs only."""
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from oaf import transfer
from oaf.transfer import RegionalBase, base, batch

DEST = Path(__file__).resolve().parents[1] / "results/m4"
DAY = 86_400_000
# Late issues may also produce v547_fallback columns outside the OAF schema.
FIELDS = ["id", "etas3", "etas4", "etas_clips", "v33", "v34", "v3_clips",
          "climbed3", "climbed4", "climbed_clips", "v5293", "v5294"]


def _extended_region(data, **kwargs):
    kwargs["xmax"] = 200
    return RegionalBase(data, **kwargs)


def _base(issue, *history):
    # Base.I clips lags at xmax. The mainshock is the earliest source.
    if issue.start + 7 <= 100:
        return base(issue, *history)
    with patch.object(transfer, "RegionalBase", _extended_region):
        return base(issue, *history)


def _batch(args):
    # Keep the change local to a worker, including on spawn-based platforms.
    with patch.object(transfer, "base", _base):
        return batch(args)


def run(issues):
    for r in issues.itertuples():
        if not (r.ms_time < r.cat_end <= r.creation_time <= r.update <= r.index_time < r.t0
                and r.t1 == r.t0 + 7 * DAY and r.t1 - r.ms_time <= 200 * DAY
                and r.age == (r.cat_end - r.ms_time) / DAY
                and r.start == (r.t0 - r.ms_time) / DAY
                and r.lead == (r.t0 - r.update) / 1000):
            raise ValueError(f"Invalid forecast clock or unsupported horizon for {r.id}")
    if issues.id.isna().any() or not issues.id.is_unique:
        raise ValueError("Expected a unique ID per issue")
    # Preserve seed 842, per-ID streams, quadrature and worker assignment.
    with patch.object(transfer, "batch", _batch):
        return transfer.run(issues)[FIELDS]


if __name__ == "__main__":
    for name, count in (("late", 26), ("autumn", 11)):
        issues = pd.read_csv(DEST / f"{name}_issues.csv", float_precision="round_trip")
        if len(issues) != count:
            raise ValueError(f"Expected {count} {name} issues")
        run(issues).to_csv(DEST / f"{name}_base.csv", index=False)
