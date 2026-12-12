"""Recency weighting and spatial motion on frozen V5.4 forecasts."""
import numpy as np

from . import ensemble, motion, score


def candidates(p):
    """Test the pool, motion, negative control and fixed combination together."""
    z = motion.log_tilt(p.base, p.frame)
    pool = ensemble.pool(p.frame, p.mult)
    ref = p.mult["v54"]
    arms = dict(pool=pool, forward=ref * np.exp(z), reverse=ref * np.exp(-z),
                v55=pool * np.exp(.5*z))
    pairs = [(k, "v54") for k in arms] + [("forward", "reverse"), ("v55", "adaptive")]
    index = score.indices(p.frame, p.blocks)
    target, idx, w = index
    mass = w * ref[~target]
    support = z != 0
    count = int(support[target].sum())
    exposure = mass[support[~target]].sum()
    size = len(p.blocks)
    penalty = np.bincount(idx[~target], weights=mass * (np.cosh(z[~target])-1),
                          minlength=size)
    residual = 2 * penalty
    for name in ("forward", "reverse"):
        a, b = score.difference(index, size, arms[name], ref)
        residual += a - b
    np.testing.assert_allclose(residual, 0., atol=1.e-8)
    bound = (.30 * count - np.expm1(-.3) * exposure) / target.sum()
    return arms, pairs, dict(support_events=count, support_fraction=count / target.sum(),
                             support_exposure=exposure, support_exposure_fraction=exposure/mass.sum(),
                             reversal_penalty=penalty.sum(), oracle_bound_gain=np.exp(bound))


if __name__ == "__main__":
    score.main(candidates, __file__, (ensemble.__file__, motion.__file__))
