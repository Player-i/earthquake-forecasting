"""Discount M4+ odds for sparse sequences at shallow or great depths."""

import numpy as np

from m4.model import combine, separate


def propose(x, p):
    small, big = separate(p)
    depth, n = x[["depth", "n3"]].to_numpy(float).T
    # Weaker near-surface crust gets half the deep productivity discount.
    shallow = np.clip((10 - depth) / 10, 0, 1)
    deep = np.clip((depth - 35) / 65, 0, 1)
    penalty = (0.5 * shallow + deep) * 10 / (10 + n)
    odds_ratio = np.exp2(-penalty)
    return combine(small, big * odds_ratio / (1 - big + big * odds_ratio))
