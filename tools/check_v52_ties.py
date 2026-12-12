"""Isolated sensitivity check for half-cell ties on San Jacinto M1.0."""
import argparse
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np

from forecast_v5.evaluation import summarize
from forecast_v5.run import verify_inputs
from forecast_v52 import cells, evaluate, queries
from forecast_v52.catalog import adaptive, fit_bases
from forecast_v52.models import fit_all
from forecast_v52.queries import snap


def lower(x, step):
    """Reflection changes only the side receiving a half-cell tie."""
    return -snap(-np.asarray(x), step)


def run(work):
    name = "SanJac_10"
    verify_inputs(work)
    data, plain, local = fit_bases(work, name)
    step = queries.resolution(name)
    idx = data["test_idx"]
    changed = np.logical_or.reduce([snap(data[k][idx], step) != lower(data[k][idx], step)
                                    for k in ("la", "lo")])
    base = queries.make_base(data, plain)
    bases = dict(regional=base, adaptive=adaptive.AdaptiveBase(data, local))
    start, end = data["T_test"], data["T_end"]
    edges = np.r_[np.arange(start, end, 30.), end]
    expected = {k: b.expected_region(edges) for k, b in bases.items()}
    # Run in a separate process. Substitute the rounding convention only for
    # the query, integration and validation functions during this diagnostic.
    # Preserve the frozen study source and the recovered continuous histories.
    with (patch.object(queries, "snap", lower), patch.object(cells, "snap", lower),
          patch.object(evaluate, "snap", lower)):
        train = queries.rows(base, data["T_train"], start, 3., 103)
        test = queries.rows(base, start, end, 5., 104)
        mult, _ = fit_all(name, base, train, test)
        logs = {k: cells.event_logs(b)[0] for k, b in bases.items()}
        stats = summarize(*evaluate.score(data, test, edges, logs, expected, mult))
    stats["changed_test_cells"] = int(changed.sum())
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh output path")
    table = run(os.environ["QUAKE_WORKDIR"])
    table.to_csv(args.output, index=False, mode="x")
    print(table.query("model == 'v52'").to_string(index=False))
