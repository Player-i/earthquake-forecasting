"""Negative control for v5.1 on three ETAS simulations. Run from the repository root."""
import argparse
import os

import numpy as np
import pandas as pd

from forecast_v5.geometry import augment
from forecast_v5.learner import npp, predict
from forecast_v5.run import verify_inputs
from audit.null.null_driver import simulate


def one(data, seed):
    # Fixed historical SCEDC M3.0 seeds. Do not use a difficult draw to choose a different seed.
    cap = data["m"].max() + data["cfg"]["delta_m"] / 2
    (t, la, lo, m), _, clipped = simulate(data, seed, cap)
    if clipped:
        raise RuntimeError(f"Simulation {seed} reached the size limit")
    first, last = data["T_test"], data["T_end"]
    idx = np.flatnonzero((t >= first) & (t < last))
    sim = dict(data, t=t, la=la, lo=lo, m=m, time=None, test_idx=idx)
    # Give the models the generating ETAS parameters. Under this null the
    # optimal correction is exactly one, irrespective of model complexity.
    base = npp.Base(sim)
    train, _ = npp.rows(base, sim["T_train"], first, 3., 103)
    test, _ = npp.rows(base, first, last, 5., 104)
    v3, _ = predict(data["name"], train, test)
    v5, _ = predict(data["name"], augment(base, train), augment(base, test))
    row = dict(seed=seed, simulated=len(t), targets=len(idx))
    for model, mult in (("v3", v3), ("v5", v5)):
        a, b = npp.gain_terms(test, np.log(mult))
        row[model + "_nats_vs_truth"] = (a.sum() - b.sum()) / len(idx)
        row[model + "_mc_se"] = npp.fixed_count_se(b, len(idx))
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    work = os.environ["QUAKE_WORKDIR"]
    verify_inputs(work)
    data = npp.load(work, "SCEDC_30")
    table = pd.DataFrame([one(data, seed) for seed in (1003, 2003, 3003)])
    table.to_csv(args.output, index=False, mode="x")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
