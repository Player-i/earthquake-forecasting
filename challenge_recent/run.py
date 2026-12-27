"""Refit the adaptive-plus-boosting challenger through 2019 and through 2025."""
import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from challenge_ml import run as ml
from challenge_rolling import run as rolling
from forecast_external import transfer
from forecast_v52 import catalog


def window(data, start, end):
    """Physically remove later reports before handing inputs to either training routine."""
    present = data["t"] < end
    arrays = {k: data[k][present] for k in ("t", "time", "la", "lo", "m")}
    return dict(data, **arrays, T_test=start, T_end=end,
                test_idx=np.flatnonzero(arrays["t"] >= start))


def estimate(models, base, edges, seed, late):
    """Compute 74 closed masses from the 2020 fit and 11 from the 2026 fit."""
    if late:
        # The standard helper also emits two days at the end of 2025.
        # Discard that first group. It belongs to the earlier model.
        draws = transfer.calibration(base, edges, seed)
        draws = draws.loc[draws.block > 0].copy().reset_index(drop=True)
        draws["block"] -= 1
    else:
        full = ml.exposure.sample(base, edges[:-1], seed)
        a, b = edges[-2:]
        mass = base.expected_region(np.array([a, b]))[0]
        density = 2. if round(2*mass) else 1./mass
        tail = ml.parent.rows(base, a, b, density, seed+73)
        tail = tail.loc[~tail.is_target].copy()
        tail["block"] = 73
        draws = pd.concat([full, tail], ignore_index=True)
    idx = draws.block.to_numpy(dtype=int)
    closed = len(edges) - 1 - int(late)
    if (draws.is_target.any() or len(np.unique(idx)) != closed or
            not ((edges[idx] <= draws.t) & (draws.t < edges[idx+1])).all()):
        raise ValueError("Bad closed intervals")
    np.testing.assert_allclose(np.bincount(idx, weights=draws.L),
                               base.expected_region(edges)[:closed], rtol=1.e-8)
    g = ml.predict(models, base, draws.drop(columns="block"))
    return np.bincount(idx, weights=draws.L.to_numpy()*g)


def period(data, edges, late, regional=False):
    cutoff = edges[0]
    train = window(data, cutoff, cutoff)
    plain, adaptive, metadata = rolling.refit(train, cutoff)
    def base_for(catalogue):
        if regional:
            return ml.parent.make_base(catalogue, plain)
        return catalog.adaptive.AdaptiveBase(catalogue, adaptive)

    print("Training to", metadata["fit_end_exclusive"], metadata["fit_reports"], flush=True)
    models = ml.fit(base_for(train))
    metadata["offsets"] = {k: float(model.alpha_) for k, model in models.items()}
    base = base_for(window(data, cutoff, edges[-1]))
    draws = []
    for seed in (ml.report.PRIMARY, *ml.report.SEEDS):
        print("Assessing", cutoff, seed, flush=True)
        density = 5. if seed == ml.report.PRIMARY else 10.
        sample, events, stats = ml.assess(models, base, edges, seed, density)
        if seed == ml.report.PRIMARY:
            main, primary = stats, events
        else:
            np.testing.assert_allclose(events, primary, atol=1.e-12, rtol=0.)
        draws.append(sample)
    masses = {k: estimate(models, base, edges, seed, late)
              for k, seed in transfer.model.SEEDS.items()}
    return main, draws, metadata, masses


def run(work, archive, output):
    if output.exists():
        raise ValueError("Choose a new output folder")
    transfer.model.transfer.inputs(work)
    with TemporaryDirectory() as tmp:
        history, _ = catalog.prepare(work, tmp, ml.TASK)
    data = transfer.extend(history, archive)
    new = transfer.boundaries(data)
    original = np.r_[np.arange(history["T_end"], new[0], 30.), new[0]]
    earlier = period(data, original, False)
    later = period(data, new, True)
    blocks = pd.concat([earlier[0], later[0]], ignore_index=True)
    for key in transfer.model.SEEDS:
        blocks[key+"_previous"] = np.r_[0., earlier[3][key], later[3][key]]
    samples = pd.concat(earlier[1] + later[1], ignore_index=True)
    output.mkdir(parents=True)
    blocks.to_csv(output / "adaptive.csv", index=False)
    samples.to_csv(output / "adaptive_draws.csv", index=False)
    info = json.dumps([earlier[2], later[2]], allow_nan=False, indent=2)
    (output/"fits.json").write_text(info + "\n")
    from .report import write
    write(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(os.environ["QUAKE_WORKDIR"], args.archive, args.output)
