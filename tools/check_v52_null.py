"""Null comparison on the three V5.1 simulations, with matched reporting cells."""
import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

from forecast_v5.learner import npp
from forecast_v5.run import verify_inputs
from forecast_v52.models import fit_all
from forecast_v52.queries import make_base, rows
from audit.null.null_driver import simulate


def one(data, seed):
    cap = data["m"].max() + data["cfg"]["delta_m"] / 2
    (t, la, lo, m), _, clipped = simulate(data, seed, cap)
    if clipped:
        raise RuntimeError(f"Size limit reached for seed {seed}")
    start, end = data["T_test"], data["T_end"]
    idx = np.flatnonzero((t >= start) & (t < end))
    sim = dict(data, t=t, la=la, lo=lo, m=m, time=None, test_idx=idx)
    # Simulated histories stay continuous as in the generator. The observation
    # being scored and all controls receive the same grid. For a learned arm
    # versus its own base, the cell mass cancels from the event log ratio.
    base = make_base(sim, dict(theta=data["par"]["final_parameters"], m_ref=data["mc"]))
    train = rows(base, data["T_train"], start, 3., 103)
    test = rows(base, start, end, 5., 104)
    mult, _ = fit_all(data["name"], base, train, test)
    row = dict(seed=seed, simulated=len(t), targets=len(idx))
    for arm, g in mult.items():
        event, correction = npp.gain_terms(test, np.log(g))
        row[arm + "_nats_vs_generator"] = (event.sum() - correction.sum()) / len(idx)
        row[arm + "_mc_se"] = npp.fixed_count_se(correction, len(idx))
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh output path")
    work = os.environ["QUAKE_WORKDIR"]
    verify_inputs(work)
    data = npp.load(work, "SCEDC_30")
    result = pd.DataFrame([one(data, seed) for seed in (1003, 2003, 3003)])
    result.to_csv(args.output, index=False, mode="x")
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
