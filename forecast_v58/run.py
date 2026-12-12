"""Separate global scale, angular information and prequential rate feedback."""
from pathlib import Path
import numpy as np

from forecast_v55 import ensemble, score
from forecast_v57 import crossing
from . import feedback


def scale_ceiling(total, n):
    """Empirical gain of the hindsight-optimal constant multiplier."""
    if not (np.isfinite(total) and np.isfinite(n) and n > 0 and total > 0):
        raise ValueError("Expected a positive exposure and report count")
    ratio = total / n
    return np.exp(ratio - 1. - np.log(ratio))


def candidates(p):
    """Compare the combined correction with scale-only and adaptive controls."""
    ref = p.mult["v54"]
    pool = ensemble.pool(p.frame, p.mult)
    a, b = crossing.tilt(p.base, p.frame)
    combined = pool * (1 + .125*a + .075*b)
    arms = dict(v58=.95*combined, down=.95*ref, up=1.05*ref, combined=combined, pool=pool)
    for key, kw in (("feedback", {}), ("stale", dict(lag=30)), ("raw", dict(raw=True))):
        arms[key] = ref * feedback.adjust(p.frame, p.mult, p.days, p.expected, **kw)
    pairs = ([(k, "v54") for k in arms] +
             [("v58", k) for k in ("down", "combined", "adaptive")] +
             [("combined", "pool"), ("feedback", "stale"), ("feedback", "raw")])

    index = score.indices(p.frame, p.blocks)
    target, _, w = index
    n = int(target.sum())
    total = float(w @ ref[~target])
    q = dict(events=n, v54_count=total, v58_count=float(w @ arms["v58"][~target]),
             scale_ceiling=scale_ceiling(total, n))
    for name in ("down", "v58"):
        x, y = score.difference(index, len(p.blocks), arms[name], ref)
        if name == "down":
            np.testing.assert_allclose((x-y).sum(), n*np.log(.95) + .05*total, atol=1.e-8)
        start = np.arange(0, len(x), 6)
        delta = np.add.reduceat(x-y, start)
        size = np.add.reduceat(p.blocks.events.to_numpy(), start)
        q[name+"_min_leave_one_gain"] = np.exp((delta.sum()-delta)/(n-size)).min()
    return arms, pairs, q


if __name__ == "__main__":
    score.main(candidates, __file__, (ensemble.__file__, crossing.__file__, feedback.__file__,
                                      Path(__file__).with_name("FEEDBACK.md")))
