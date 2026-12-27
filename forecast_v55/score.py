"""Shared matched likelihood scorer for fixed corrections to the V5.4 panel."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from forecast_v5.evaluation import summarize
from forecast_v5.learner import npp
from forecast_v5.run import digest
from . import panel


def indices(frame, blocks):
    ends = blocks.end.to_numpy()
    times = frame.t.to_numpy()
    idx = np.searchsorted(ends, times, side="right")
    if (not np.isfinite(times).all() or not (np.diff(ends) > 0).all()
            or not np.array_equal(ends[:-1], blocks.start.to_numpy()[1:])
            or (times < blocks.start.iloc[0]).any() or (idx >= len(ends)).any()):
        raise ValueError("Invalid block assignment")
    target = frame.is_target.to_numpy()
    if target.dtype.kind != "b" or not np.array_equal(
            np.bincount(idx[target], minlength=len(ends)), blocks.events.to_numpy()):
        raise ValueError("Target count mismatch")
    w = frame.L.to_numpy()[~target]
    if not np.all(np.isfinite(w) & (w > 0)):
        raise ValueError("Invalid control weights")
    return target, idx, w


def difference(index, size, g, ref):
    """Compute log rewards and exposure penalties separately, including empty blocks."""
    target, idx, w = index
    for vec in (g, ref):
        if vec.shape != target.shape or not np.all(np.isfinite(vec) & (vec > 0)):
            raise ValueError("Invalid multipliers")
    reward = np.log(g[target]) - np.log(ref[target])
    charge = w * (g[~target] - ref[~target])
    return (np.bincount(idx[target], weights=reward, minlength=size),
            np.bincount(idx[~target], weights=charge, minlength=size))


def evaluate(p, rule):
    index = indices(p.frame, p.blocks)
    target, _, w = index
    ref = p.mult["v54"]
    size = len(p.blocks)
    blocks = p.blocks[["dataset", "start", "end", "events", "adaptive", "v54"]].copy()
    replay = 0.
    for key in p.mult:
        a, b = difference(index, size, p.mult[key], ref)
        replay = max(replay, np.abs(a - b - (p.blocks[key] - blocks.v54)).max())
    if replay > 1.e-7:
        raise ValueError("Parent reconstruction failed")
    candidates, pairs, diagnostics = rule(p)
    effects = []
    for key, g in candidates.items():
        if key in blocks:
            raise ValueError("Duplicate arm")
        a, b = difference(index, size, g, ref)
        blocks[key] = blocks.v54 + a - b
        effects.append(dict(dataset=p.name, model=key, event_reward=a.sum(),
                            count_charge=b.sum(), total_nats=(a-b).sum()))
    # Adaptive ETAS is integrated analytically. Only the correction to
    # regional ETAS contributes Monte Carlo error in that comparison.
    estimates = dict(v54=ref, adaptive=np.ones_like(ref), **candidates)
    errors = {}
    for model, other in pairs:
        charge = w * (estimates[model] - estimates[other])[~target]
        errors[model, other] = npp.fixed_count_se(charge, int(target.sum()))
    return dict(blocks=blocks, summary=summarize(blocks, errors), effects=pd.DataFrame(effects),
                diagnostics=pd.DataFrame([dict(dataset=p.name, **diagnostics)]),
                audit=dict(parent_max_abs_block_nats=p.drift, replay_max_abs_block_nats=float(replay),
                           panel_sha256=p.sha256, controls=len(w)))


def main(rule, source, extra=()):
    parser = argparse.ArgumentParser(description=rule.__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tasks", nargs="+", choices=npp.DATASETS, default=npp.DATASETS)
    args = parser.parse_args()
    if args.output.exists() or len(set(args.tasks)) != len(args.tasks):
        parser.error("Choose a fresh output and unique tasks")
    panel.check_sources()
    results = {k: evaluate(panel.read(args.cache, k), rule) for k in args.tasks}
    args.output.mkdir(parents=True)
    files = {p for folder in {Path(source).parent, Path(__file__).parent}
             for p in folder.iterdir() if p.name in {"score.py", "panel.py", "PROTOCOL.md"}}
    files.update([Path(source), *map(Path, extra)])
    meta = dict(tasks={k: v["audit"] for k, v in results.items()},
                sources={str(p.relative_to(panel.ROOT)): digest(p) for p in files}, outputs={})
    for key in ("blocks", "summary", "effects", "diagnostics"):
        table = pd.concat([v[key] for v in results.values()], ignore_index=True)
        path = args.output / (key + ".csv")
        table.to_csv(path, index=False)
        meta["outputs"][path.name] = digest(path)
        if key == "summary":
            print(table.pivot(index="dataset", columns=["model", "reference"], values="gain"))
    (args.output / "manifest.json").write_text(json.dumps(meta, indent=2, sort_keys=True,
                                                          allow_nan=False) + "\n")
