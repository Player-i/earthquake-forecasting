import numpy as np
from scipy.special import entr


def forecast(x):
    """Blend the learned ETAS forecast toward the ensemble as relative disagreement grows."""
    p = np.clip(x[["climbed4", "etas4", "v34", "v5294"]].to_numpy(dtype=float), 0, 1)
    mean = p.mean(axis=1)
    # The fraction of predictive entropy attributable to model choice.
    total = entr(mean) + entr(1 - mean)
    within = (entr(p) + entr(1 - p)).mean(axis=1)
    disagreement = np.divide(total - within, total, out=np.zeros_like(total), where=total > 0)
    weight = np.clip(disagreement, 0, 1)
    return (1 - weight) * p[:, 0] + weight * mean
