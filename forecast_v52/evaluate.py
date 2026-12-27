"""Full time and reported-cell scores including the compensator."""
import numpy as np
import pandas as pd

from forecast_v5.learner import npp
from .queries import resolution, snap

ARMS = ("v3", "geometry", "recovery", "context", "v52")
PAIRS = ([(model, "adaptive") for model in ARMS]
         + [(model, "regional") for model in ARMS]
         + [(model, "geometry") for model in ("recovery", "context", "v52")]
         + [("geometry", "v3"), ("v52", "v3")])


def score(data, test, edges, logs, expected, mult):
    """Return paired block totals and the integration error for each comparison."""
    target = test.is_target.to_numpy()
    ids = data["test_idx"]
    if not np.array_equal(test.ev.to_numpy()[target], ids):
        raise ValueError("Unmatched event IDs")
    step = resolution(data["name"])
    for key in ("t", "la", "lo"):
        observed = data[key][ids]
        if key != "t":
            observed = snap(observed, step)
            if not np.array_equal(test[key].to_numpy(), snap(test[key], step)):
                raise ValueError("Off-grid query")
        if not np.array_equal(test[key].to_numpy()[target], observed):
            raise ValueError("Unmatched report")
    times = test.t.to_numpy()
    block = np.searchsorted(edges, times, side="right") - 1
    size = len(edges) - 1
    if np.any((block < 0) | (block >= size)):
        raise ValueError("Outside evaluation window")
    L = test.L.to_numpy()[~target]
    base = expected["regional"]
    if not (np.all(L > 0) and np.isclose(L.sum(), base.sum(), rtol=1e-8)):
        raise ValueError("Control weights disagree with regional count")
    if set(mult) != set(ARMS):
        raise ValueError("Incomplete model set")

    def events(values=None):
        return np.bincount(block[target], weights=values, minlength=size)

    table = pd.DataFrame(dict(dataset=data["name"], start=edges[:-1], end=edges[1:], events=events()))
    for name in ("regional", "adaptive"):
        if (logs[name].shape != ids.shape or expected[name].shape != (size,)
                or not np.isfinite(logs[name]).all() or not np.isfinite(expected[name]).all()
                or (expected[name] < 0).any()):
            raise ValueError("Invalid ETAS reference")
        table[name] = events(logs[name]) - expected[name]
    for name in ARMS:
        g = mult[name]
        if g.shape != times.shape or not np.all(np.isfinite(g) & (g > 0)):
            raise ValueError("Invalid intensity multiplier")
        # For a fixed time and cell, G is constant. It factors out of the
        # spatial integral. Estimate only the increase in expected event count.
        total = npp.corrected_integrals(base, block[~target], L, g[~target])
        table[name] = events(logs["regional"] + np.log(g[target])) - total

    errors = {}
    for model, ref in PAIRS:
        delta = mult[model] - mult.get(ref, 1.)
        errors[(model, ref)] = npp.fixed_count_se(L * delta[~target], len(ids))
    return table, errors
