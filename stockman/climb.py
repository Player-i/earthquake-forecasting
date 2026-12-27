"""Thirty validation-only greedy updates of one recipe shared across five tasks."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from .initial import digest
from .model import Panel, Tree, predict, start
from .panel import OUT, PAIRS

# Fixed before initial test scores are opened. Each tree is fit independently
# per target and cutoff. Transformations operate on the current incumbent.
MOVES = [
    Tree("geo", 160, 15, 150, 2., .075),
    Tree("recent", 160, 15, 150, 2., .075),
    Tree("both", 180, 15, 130, 4., .075),
    "scale:0.8", "scale:1.2",
    Tree("compact", 160, 10, 100, 3., .08),
    Tree("noloc", 180, 12, 100, 2., .07),
    Tree("both", 100, 7, 200, 10., .1),
    Tree("geo", 120, 7, 100, 5., .09),
    "power:0.75",
    Tree("both", 110, 23, 75, 6., .08, 11, .65),
    Tree("compact", 160, 15, 100, 6., .07, 12, .75),
    Tree("catalog", 150, 10, 120, 3., .08),
    Tree("both", 160, 15, 200, 2., .08, 14, .5),
    "power:1.25",
    Tree("geo", 180, 20, 125, 2., .07, 16, .7),
    Tree("recent", 120, 12, 125, 4., .08, 17, .7),
    Tree("both", 160, 31, 100, 4., .065, 18, .8),
    "cap:3", "floor:0.25",
    Tree("compact", 200, 22, 75, 5., .065, 21, .6),
    Tree("noloc", 140, 7, 300, 6., .09, 22, .7),
    Tree("geo", 100, 12, 250, 10., .09, 23, .5),
    Tree("both", 200, 12, 100, 5., .09, 24, .8),
    "shrink:0.5",
    Tree("both", 200, 20, 60, 7., .08, 26, .6),
    Tree("compact", 120, 7, 60, 3., .10, 27, .8),
    Tree("noloc", 180, 20, 150, 4., .07, 28, .65),
    "scale:0.9", "scale:1.1",
]
MIN_STEP = 1e-4


def transform(move, g):
    key, x = move.split(":")
    x = float(x)
    if key == "scale":
        return x*g
    if key == "power":
        return g**x
    if key == "cap":
        return np.minimum(g, x)
    if key == "floor":
        return np.maximum(g, x)
    if key == "shrink":
        return (1-x)*g+x
    raise ValueError(key)


def blend_weight(panels, current, candidates):
    """Exact one-dimensional line search, using concavity of the paired score."""
    directions, cost = [], 0.
    for p, a, b in zip(panels, current, candidates):
        if not np.all(np.isfinite(b) & (b > 0)):
            raise ValueError("Invalid candidate intensity")
        directions.append((a[:p.n], b[:p.n]-a[:p.n]))
        cost += (p.weights @ (b-a))/p.n
    def derivative(w):
        return sum((d/(a+w*d)).mean() for a, d in directions) - cost
    if derivative(0.) <= 0:
        return 0.
    if derivative(1.) >= 0:
        return 1.
    return brentq(derivative, 0, 1)


# Workers only open training and validation matrices, never test rows.
_validation = {}


def proposal(task):
    pair, tree = task
    if pair not in _validation:
        _validation[pair] = Panel("train", *pair), Panel("val", *pair)
    train, val = _validation[pair]
    if tree is None:
        return start(Tree().fit(train), val.x)
    return predict(tree.fit(train), val.x)


def description(move):
    return asdict(move) if isinstance(move, Tree) else move


def key(pair):
    return "t%d_h%d" % pair


def search():
    locks = json.loads((OUT/"initial_hashes.json").read_text())
    if any(digest(OUT.parents[1]/f) != h for f,h in locks.items()):
        raise ValueError("Initial inputs changed")
    if len(MOVES) != 30:
        raise ValueError("Expected exactly 30 proposals")
    panels = [Panel("val", *pair) for pair in PAIRS]
    def scores(gs):
        return np.array([p.gain(g) for p,g in zip(panels,gs)])
    def by_panel(gs):
        return {key(pair): score for pair,score in zip(PAIRS,scores(gs))}
    rows = []
    with ProcessPoolExecutor(max_workers=4) as pool:
        def fit(tree):
            return list(pool.map(proposal, [(pair,tree) for pair in PAIRS]))
        g = fit(None)
        initial = by_panel(g)
        print("Validation baseline", initial, flush=True)
        for i,move in enumerate(MOVES, 1):
            p = fit(move) if isinstance(move, Tree) else [transform(move, v) for v in g]
            w = blend_weight(panels, g, p)
            before = scores(g).mean()
            trial = [(1-w)*a+w*b for a,b in zip(g,p)]
            after = scores(trial).mean()
            accepted = bool(after >= before + MIN_STEP)
            if accepted:
                g = trial
            row = dict(round=i, proposal=json.dumps(description(move)), before=before,
                       proposed=scores(p).mean(), weight=w if accepted else 0.,
                       accepted=accepted, incumbent=scores(g).mean(), **by_panel(g))
            rows.append(row)
            pd.DataFrame(rows).to_csv(OUT/"rounds.csv", index=False)
            print(f"Round {i:02d} {'keep' if accepted else 'skip'}  "
                  f"weight {row['weight']:.4f}  validation {row['incumbent']:.6f}", flush=True)
    manifest = dict(initial=initial, final=by_panel(g), selection="mean joint nats/target over five tasks",
                    min_step=MIN_STEP, code=digest(__file__),
                    rounds=digest(OUT/"rounds.csv"), baseline=digest(OUT/"initial_hashes.json"),
                    weights=[r["weight"] for r in rows], moves=[description(m) for m in MOVES])
    (OUT/"selection.json").write_text(json.dumps(manifest, indent=2)+"\n")


if __name__ == "__main__":
    search()
