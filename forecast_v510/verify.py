"""Verify exposure updates and paired transfer scores from the published ledgers."""
import numpy as np
import pandas as pd

from forecast_v59 import verify
from . import run


def check_paths(blocks, state):
    if not np.array_equal(blocks.start, state.start):
        raise ValueError("Misaligned forecast dates")
    np.testing.assert_array_equal(state.previous_n, np.r_[0, blocks.events.iloc[:-1]])
    for model in run.SEEDS:
        mass = state[model+"_previous_mass"].to_numpy()
        if mass[0] != 0:
            raise ValueError("First forecast must have no prior exposure")
        factors = run.scales(blocks.events.to_numpy()[:-1], mass[1:])
        np.testing.assert_allclose(state[model], factors, atol=1e-13, rtol=1e-13)
        # With one constant factor per block, the full score is N log s
        # minus (s−1) times its assessment exposure. The down arm identifies
        # this same assessment exposure from its block differences.
        n = blocks.events.to_numpy()
        assessed = (blocks.down - blocks.v54 - n*np.log(.95)) / .05
        if (assessed < -1e-8).any():
            raise ValueError("Negative assessment exposure")
        delta = n*np.log(factors) - (factors-1.)*assessed
        np.testing.assert_allclose(blocks[model]-blocks.v54, delta, atol=1.e-8, rtol=1.e-10)


def check(root):
    previous = verify.check(root / "v5.9/benchmark")
    folder = root / "v5.10/benchmark"
    result = verify.check(folder, run.PAIRS, ("state.csv",))
    states = pd.read_csv(folder / "state.csv", float_precision="round_trip")
    if set(states.dataset) != set(run.transfer.TASKS):
        raise ValueError("Missing update sequences")
    for name in run.transfer.TASKS:
        a, b = (t["blocks"].loc[t["blocks"].dataset == name].reset_index(drop=True)
                for t in (previous, result))
        shared = ["start", "end", "events", "v54", "v58", "down", "adaptive"]
        np.testing.assert_allclose(a[shared], b[shared], atol=1e-8, rtol=0)
        check_paths(b, states.loc[states.dataset == name].reset_index(drop=True))
    return result


if __name__ == "__main__":
    tables = check(run.panel.ROOT / "results")
    print(len(tables["blocks"]), "blocks and", len(tables["summary"]), "comparisons verified")
