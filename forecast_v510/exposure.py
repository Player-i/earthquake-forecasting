"""Independent integration controls for feedback after completed 30-day blocks."""
import numpy as np

from forecast_v52.queries import npp, resolution, snap


def sample(base, edges, seed=5100):
    """Draw two controls per expected regional report, rounded in each block.

    Pass consecutive 30-day boundaries in days, omitting a partial final block.
    Block i uses seed+i and reports before edges[i+1]. Its estimate is available
    only at or after that boundary, even for controls near the start of block i.
    Never use the evaluation controls in this calculation. The block index is
    metadata and must stay out of the trained predictor.
    """
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("Expected a nonnegative integer seed")
    edges = np.asarray(edges, dtype=float)
    if (edges.ndim != 1 or len(edges) < 2 or not np.isfinite(edges).all()
            or (np.diff(edges) != 30.).any()):
        raise ValueError("Expected consecutive complete 30-day blocks")
    expected = np.asarray(base.expected_region(edges), dtype=float)
    if (expected.shape != (len(edges)-1,) or not np.isfinite(expected).all()
            or (expected <= 0).any()):
        raise ValueError("Invalid regional exposure")

    parts = []
    for i, (start, end) in enumerate(zip(edges[:-1], edges[1:])):
        draw = base.sample_controls(start, end, 2., np.random.default_rng(int(seed) + i))
        mass = float(draw["Lam"])
        weight = float(draw["L"])
        if (not np.isfinite(mass) or not np.isfinite(weight) or weight <= 0
                or not np.isclose(mass, expected[i], rtol=1e-8, atol=1e-9)):
            raise ValueError(f"Invalid control exposure in block {i}")
        n = round(2. * mass)
        if n < 1 or draw["n"] != n:
            raise ValueError(f"Empty or incomplete control draw in block {i}")
        coords = [np.asarray(draw[k], dtype=float) for k in ("t", "la", "lo")]
        if any(x.shape != (n,) or not np.isfinite(x).all() for x in coords):
            raise ValueError(f"Invalid control coordinates in block {i}")
        if (coords[0] < start).any() or (coords[0] >= end).any():
            raise ValueError(f"Control outside block {i}")
        if not np.isclose(n * weight, mass, rtol=1e-12, atol=1e-12):
            raise ValueError(f"Control weights do not sum to exposure in block {i}")
        parts.append((*coords, np.full(n, weight), np.full(n, i, dtype=np.intp)))

    t, la, lo, weights, blocks = map(np.concatenate, zip(*parts))
    step = resolution(base.dat["name"])
    la, lo = snap(la, step), snap(lo, step)
    frame = npp.features(base, t, la, lo, groups=("cat", "base", "loc"))
    frame["is_target"] = False
    frame["t"], frame["la"], frame["lo"] = t, la, lo
    frame["L"], frame["ev"], frame["block"] = weights, -1, blocks
    return frame
