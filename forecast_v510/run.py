"""Recalibrate V5.4 after each 30-day period with independent samples."""
import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from forecast_v55 import panel, score
from forecast_v59 import run as transfer
from . import exposure

parent = transfer.parent
SEEDS = {"v510": 5100, "repeat": 6100}
PAIRS = (("v510", "down"), ("v510", "v54"), ("v510", "v58"),
         ("v510", "adaptive"), ("repeat", "down"), ("repeat", "v54"))


def scales(counts, masses):
    """Return one multiplier for each block plus the final incomplete one."""
    counts, masses = np.asarray(counts, float), np.asarray(masses, float)
    if (counts.ndim != 1 or counts.shape != masses.shape or not np.isfinite(counts).all()
            or not np.isfinite(masses).all() or (masses <= 0).any() or (counts < 0).any()
            or (counts != np.floor(counts)).any()):
        raise ValueError("Invalid completed-block counts or estimates")
    return np.r_[1., np.clip((200 + counts.cumsum()) / (200 + masses.cumsum()), .6, 1.5)]


def state(name, base, edges, samples, multipliers):
    """The entire update sees only event times and independent integration rows."""
    counts = np.diff(np.searchsorted(base.t, edges, side="left"))
    state = pd.DataFrame(dict(dataset=name, start=edges, previous_n=np.r_[0, counts]))
    for key in SEEDS:
        draws = samples[key]
        idx = draws.block.to_numpy()
        t = draws.t.to_numpy()
        if (draws.is_target.any() or len(multipliers[key]) != len(idx)
                or (idx < 0).any() or (idx >= len(counts)).any()
                or not ((edges[idx] <= t) & (t < edges[idx+1])).all()):
            raise ValueError("Invalid independent queries")
        mass = np.bincount(idx, weights=draws.L.to_numpy()*multipliers[key], minlength=len(counts))
        state[key+"_previous_mass"] = np.r_[0., mass]
        state[key] = scales(counts, mass)
    return state


def evaluate(data, base, local, test, cells, samples, mult, alpha):
    """The fitted components predict assessment rows then two independent streams."""
    edges = np.arange(data["T_test"], data["T_end"], 30.)
    if data["T_end"] - edges[-1] != 2.:
        raise ValueError("Unexpected end of the temporal panel")
    offset = len(test)
    model = {k: v[:offset] for k, v in mult.items()}
    updates = {}
    for key in SEEDS:
        end = offset + len(samples[key])
        updates[key] = mult["v54"][offset:end]
        offset = end
    if offset != len(mult["v54"]):
        raise ValueError("Unexpected prediction rows")
    paths = state(data["name"], base, edges, samples, updates)
    blocks, _ = parent.evaluate(data, base, local, test, cells, model)
    np.testing.assert_array_equal(paths.previous_n.iloc[1:], blocks.events.iloc[:-1])
    p = SimpleNamespace(name=data["name"], frame=test, base=base, mult=model, blocks=blocks,
                        drift=None, sha256=None, days=np.arange(data["T_test"]-60, data["T_end"]))
    p.expected = base.expected_region(np.r_[p.days, data["T_end"]])

    def rule(q):
        frozen, _, _ = transfer.rule(q)
        arms = {k: frozen[k] for k in ("v58", "down")}
        target, idx, w = score.indices(test, blocks)
        ref = model["v54"]
        for key in SEEDS:
            arms[key] = ref * paths[key].to_numpy()[idx]
        totals = {k: float(w @ v[~target]) for k, v in dict(v54=ref, **arms).items()}
        return arms, PAIRS, dict(events=int(target.sum()), **totals)

    tables = score.evaluate(p, rule)
    tables["state"] = paths
    tables["audit"] = dict(controls=tables["audit"]["controls"], alpha=alpha,
                           replay_max_abs_block_nats=tables["audit"]["replay_max_abs_block_nats"],
                           start=data["T_test"], end=data["T_end"],
                           train_end=data["cfg"]["timewindow_end"],
                           calibration_draws={k: len(v) for k, v in samples.items()})
    return tables


def predict(data, base, train, test, samples):
    """Fitting uses the original training rows only. Drop update metadata."""
    queries = pd.concat([test] + [samples[k][test.columns] for k in SEEDS], ignore_index=True)
    return parent.fit_all(data["name"], base, train, queries)


def task(work, archive, name):
    old, plain, local = parent.fit_bases(work, name)
    train = parent.rows(parent.make_base(old, plain), old["T_train"], old["T_test"], 3., 103)
    data = transfer.extension.extend(old, archive)
    base = parent.make_base(data, plain)
    test = parent.rows(base, data["T_test"], data["T_end"], 5., 104)
    edges = np.arange(data["T_test"], data["T_end"], 30.)
    samples = {k: exposure.sample(base, edges, seed) for k, seed in SEEDS.items()}
    mult, alpha = predict(data, base, train, test, samples)
    cells = dict(regional=parent.event_logs(base),
                 adaptive=parent.event_logs(parent.adaptive.AdaptiveBase(data, local)))
    return evaluate(data, base, local, test, cells, samples, mult, alpha)


def save(output, raw, results):
    transfer.save(output, raw, results)
    path = output / "manifest.json"
    meta = json.loads(path.read_text())
    for name in ("PROTOCOL.md", "run.py", "exposure.py"):
        source = Path(__file__).parent / name
        meta["sources"][str(source.relative_to(panel.ROOT))] = parent.digest(source)
    state_path = output / "state.csv"
    pd.concat([r["state"] for r in results.values()]).to_csv(state_path, index=False)
    meta["outputs"][state_path.name] = parent.digest(state_path)
    path.write_text(json.dumps(meta, indent=2, sort_keys=True, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tasks", nargs="+", choices=transfer.TASKS, default=transfer.TASKS)
    args = parser.parse_args()
    if args.output.exists() or len(set(args.tasks)) != len(args.tasks):
        parser.error("Choose a fresh output and unique tasks")
    workdir = os.environ["QUAKE_WORKDIR"]
    frozen = transfer.inputs(workdir)
    transfer.sources()
    save(args.output, frozen, {k: task(workdir, args.archive, k) for k in args.tasks})
