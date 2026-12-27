"""Refit a frozen validation recipe and assess the three panels without tuning."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import pickle

import numpy as np
import pandas as pd

from . import climb, summary
from .initial import digest
from .model import Panel, Tree, start, predict
from .panel import OUT, PAIRS, EVAL, CACHE


def read_selection():
    f = OUT/"selection.json"
    selection = json.loads(f.read_text())
    if (selection["rounds"] != digest(OUT/"rounds.csv")
            or selection["code"] != digest(climb.__file__)
            or selection["baseline"] != digest(OUT/"initial_hashes.json")
            or selection["moves"] != [climb.description(m) for m in climb.MOVES]):
        raise ValueError("Search inputs have changed")
    for name, h in json.loads((OUT/"initial_hashes.json").read_text()).items():
        if digest(OUT.parents[1]/name) != h:
            raise ValueError(f"Input changed since initial comparison: {name}")
    rounds = pd.read_csv(OUT/"rounds.csv", float_precision="round_trip")
    np.testing.assert_array_equal(rounds["round"], np.arange(1, 31))
    np.testing.assert_array_equal(rounds.weight, selection["weights"])
    return selection


def fit_recipe(train, selection):
    base = Tree().fit(train)
    accepted = []
    for move, w in zip(climb.MOVES, selection["weights"], strict=True):
        if w:
            accepted.append((move.fit(train) if isinstance(move, Tree) else move, w))
    return base, accepted


def infer(recipe, frame):
    base, accepted = recipe
    initial = start(base, frame)
    g = initial
    for move, w in accepted:
        p = climb.transform(move, g) if isinstance(move, str) else predict(move, frame)
        g = (1-w)*g + w*p
    return dict(etas=np.ones(len(g)), initial=initial, climbed=g)


def assess(pair):
    target, cut = pair
    selection = read_selection()
    train = Panel("refit", *pair)
    recipe = fit_recipe(train, selection)
    # Keep checkpoints out of source control. No untrusted pickle loads.
    with (CACHE/f"model_{target}_{cut}.pkl").open("wb") as f:
        pickle.dump(recipe, f, protocol=5)
    print(f"Refit completed for {pair}", flush=True)
    blocks = []
    for period in EVAL:
        p = Panel(period, *pair, spatial=True)
        np.testing.assert_equal(p.q, train.q)
        standard, space = infer(recipe, p.x), infer(recipe, p.space)
        for name, g in standard.items():
            blocks.append(p.ledger(name, g, space[name]))
        print(f"Assessed {pair} on {period}", flush=True)
    result = pd.concat(blocks, ignore_index=True)
    result.to_csv(CACHE/f"score_{target}_{cut}.csv", index=False)
    return result


def collect():
    parts = [pd.read_csv(CACHE/f"score_{t}_{c}.csv", float_precision="round_trip")
             for t,c in PAIRS]
    calibrated = pd.read_csv(OUT/"calibrated_blocks.csv", float_precision="round_trip")
    df = pd.concat(parts+[calibrated], ignore_index=True)
    scores, comparisons = summary.summarize(df)
    initial = pd.read_csv(OUT/"initial.csv", float_precision="round_trip")
    for r in initial.itertuples():
        x = scores[(scores.period == "official") & (scores.target == r.target) & (scores.cut == r.cut)]
        for name in ["etas", "initial"]:
            s = x[x.model == name].iloc[0]
            assert s.n == r.n
            np.testing.assert_allclose(s.joint, getattr(r, name), rtol=0, atol=1e-9)
    df.to_csv(OUT/"blocks.csv", index=False)
    scores.to_csv(OUT/"scores.csv", index=False)
    comparisons.to_csv(OUT/"comparisons.csv", index=False)
    print("Verified the original comparison. Wrote", len(scores), "scores and",
          len(comparisons), "paired contrasts.")


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=4) as pool:
        list(pool.map(assess, PAIRS))
    collect()
