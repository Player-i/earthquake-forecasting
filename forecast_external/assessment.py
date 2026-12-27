"""Sensitivity of the frozen 2026 comparison to assessment integration noise.

With the same setup as forecast_external.transfer, run from the repository root

    python -m forecast_external.assessment --archive "$out/annual"

Only the assessment draws change. All six rival scores and the primary 5100
calibration path are read from the pinned ledger. The freshly computed event
rewards must reproduce the original rewards before any ratio is reported.
"""
import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

from forecast_external import transfer


SEED = 875321
DRAWS = 10.
BLOCKS_SHA = "372c479882cb21a2d9db9446d783944f335eb6eb67282d13263dfef7151f22cb"
parent = transfer.parent


def published():
    path = transfer.audit.ROOT / "results/forecast_external/transfer/blocks.csv"
    if parent.digest(path) != BLOCKS_SHA:
        raise ValueError("Unexpected 2026 assessment ledger")
    return pd.read_csv(path, float_precision="round_trip")


def assess(b, frame, multiplier, event_logs):
    """Reconstruct the reward, replace only the compensator correction."""
    b = b.reset_index(drop=True)
    event, idx, weight = transfer.model.score.indices(frame, b)
    scale = b.v510_scale.to_numpy()
    updated = multiplier * scale[idx]
    if not np.all(np.isfinite(updated) & (updated > 0)):
        raise ValueError("Bad predicted intensity ratio")
    reward = np.bincount(idx[event], weights=event_logs + np.log(updated[event]),
                         minlength=len(b))
    np.testing.assert_allclose(reward, b.v510 + b.v510_assessed, rtol=0., atol=1e-6)
    charge = weight * (updated[~event] - 1.)
    exposure = b.regional_exposure.to_numpy() + np.bincount(
        idx[~event], weights=charge, minlength=len(b))
    if not np.all(np.isfinite(exposure) & (exposure > 0)):
        raise ValueError("Bad assessed expected count")
    rows = []
    for window, first in (("Jan-Nov", 0), ("Nov", len(b)-1)):
        period = b.iloc[first:]
        totals = period[list(transfer.audit.ARMS)].sum()
        n = int(period.events.sum())
        if n < 1:
            raise ValueError("Window contains no events")
        # The regional proposal covers all eleven months in a single sample.
        # Zero contributions outside November before computing that window's SE.
        mask = idx[~event] >= first
        ll = (reward - exposure)[first:].sum()
        rows.append(dict(dataset=b.dataset.iloc[0], window=window, events=n,
                         controls=int(mask.sum()), best_etas=totals.idxmax(),
                         published_gain=np.exp((period.v510.sum()-totals.max())/n),
                         gain=np.exp((ll-totals.max())/n),
                         mc_se_nats=parent.npp.fixed_count_se(charge*mask, n)))
    return rows


def run(work, archive, b):
    name = b.dataset.iloc[0]
    original, fit, _ = parent.fit_bases(work, name)
    train = parent.rows(parent.make_base(original, fit), original["T_train"],
                        original["T_test"], 3., 103)
    data = transfer.extend(original, archive)
    edges = transfer.boundaries(data)
    np.testing.assert_array_equal(edges[:-1], b.start)
    np.testing.assert_array_equal(edges[1:], b.end)
    base = parent.make_base(data, fit)
    test = parent.rows(base, edges[0], edges[-1], DRAWS, SEED)
    predictions, _ = parent.fit_all(name, base, train, test)
    return assess(b, test, predictions["v54"], parent.event_logs(base)[0])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--tasks", nargs="+", choices=transfer.TASKS, default=transfer.TASKS)
    args = parser.parse_args()
    if len(set(args.tasks)) != len(args.tasks):
        parser.error("Duplicate task")
    workdir = os.environ["QUAKE_WORKDIR"]
    transfer.model.transfer.inputs(workdir)
    blocks = published()
    table = pd.DataFrame([row for k in args.tasks
                          for row in run(workdir, args.archive, blocks[blocks.dataset == k])])
    print(table.to_csv(index=False), end="")
