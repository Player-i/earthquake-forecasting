"""Daily recalibration and remaining headroom for fixed intensity averaging."""
import numpy as np

from forecast_v55 import score
from . import rate, bound


def candidates(p):
    """Check the recent and stale count residuals and static-mixture ceilings."""
    prior = p.mult["v54"]
    d = bound.certificate(p.frame, p.mult)
    d["v54_adaptive"] = np.exp((p.blocks.v54 - p.blocks.adaptive).sum() / p.blocks.events.sum())
    d["ceiling_adaptive"] = d["v54_adaptive"] * d["curved_gain"]
    arms = {}
    for name, lag in (("v56", 0), ("stale", 30)):
        factors = rate.factor(p.base.t, p.days[60:], p.days, p.expected, lag)
        ix = (np.floor(p.frame.t.to_numpy()) - p.days[60]).astype(int)
        if (ix < 0).any() or (ix >= len(factors)).any():
            raise ValueError("Missing correction day")
        arms[name] = prior * factors[ix]
        for key in ("mean", "min", "max"):
            d[f"{name}_{key}"] = getattr(factors, key)()
    pairs = [("v56", "v54"), ("stale", "v54"), ("v56", "stale"), ("v56", "adaptive")]
    return arms, pairs, d


if __name__ == "__main__":
    score.main(candidates, __file__, (rate.__file__, bound.__file__))
