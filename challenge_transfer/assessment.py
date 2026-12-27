"""Post-hoc numerical check. Increase the assessment sample and leave both count paths fixed."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import run, verify


def recompute(folder):
    verify.verify(folder)
    blocks = pd.read_csv(folder/"blocks.csv")
    data, history = run.catalog()
    base = run.parent.make_base(data, run.uniform_fit(data, history))
    train = run.parent.rows(base, data["T_train"], data["T_test"], 3., 103)
    query = run.parent.rows(base, data["T_test"], data["T_end"], 20., 1204)
    factors, _ = run.parent.fit_all(run.RECIPE, base, train, query)
    target, idx, w = run.model.score.indices(query, blocks)
    np.testing.assert_array_equal(query.ev.to_numpy()[target], data["test_idx"])
    g = factors["v54"]
    log_gain = np.bincount(idx[target], weights=np.log(g[target]), minlength=len(blocks))
    np.testing.assert_allclose(log_gain, blocks.log_factor, rtol=0, atol=1e-7)
    control = pd.DataFrame(dict(start=blocks.start, count=np.bincount(idx[~target], minlength=len(blocks)),
                                weight=w[0], mass=np.bincount(idx[~target], weights=w*g[~target],
                                                            minlength=len(blocks))))
    np.testing.assert_allclose(w, w[0], rtol=0, atol=0)
    return control


def ratios(blocks, control):
    np.testing.assert_array_equal(control.start, blocks.start)
    integrated = control["count"] * control.weight
    np.testing.assert_allclose(integrated.sum(), blocks.regional_exposure.sum(), rtol=1e-8)
    best = blocks[list(run.RIVALS)].sum().max()
    result = {}
    for tag in run.model.SEEDS:
        # Keep the observed contribution identical. Substitute only the new count charge.
        charge = blocks.regional_exposure + blocks[tag+"_scale"] * control.mass - integrated
        ll = (blocks[tag] + blocks[tag+"_charge"] - charge).sum()
        result[tag] = np.exp((ll-best)/blocks.events.sum())
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=verify.RESULTS)
    parser.add_argument("--output", type=Path, help="Run a new fit and write the assessment controls")
    args = parser.parse_args()
    if args.output:
        table = recompute(args.folder)
        table.to_csv(args.output, index=False, mode="x")
    else:
        verify.verify(args.folder)
        table = pd.read_csv(args.folder/"assessment.csv")
    print("Controls", table["count"].sum())
    print(ratios(pd.read_csv(args.folder/"blocks.csv"), table))
