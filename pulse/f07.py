"""An active cascade several generations from the seed may persist longer
than direct offspring or a separate cluster of background events.
"""

import numpy as np


NAMES = ("immigrant_share", "immigrant_offspring", "seed_gen2_plus", "seed_gen3_plus")


def features(obs, env, radius):
    """Trace soft ancestry through the strongest earlier nonseed neighbor."""
    start = 1
    if len(obs) > 32:
        # Score the most recent 30, keeping the largest older aftershock
        # as a possible parent. Its own history is incomplete, so omit it
        # from the averages.
        anchor = 1 + np.argmax(obs[1:-30, 1])
        obs = np.concatenate((obs[:1], obs[anchor:anchor + 1], obs[-30:]))
        start = 2

    t, m, x, y = obs[:, :4].T
    dt = t[:, None] - t
    r2 = (x[:, None] - x) ** 2 + (y[:, None] - y) ** 2
    # Inverse space-time-magnitude distance (b=1, spatial dimension 1.6).
    # Soften coincidences at 1 km and about 7 minutes. Equal timestamps
    # give no evidence of a direction of triggering.
    strength = 10.0 ** (m - 3.0) / (
        (np.maximum(dt, 0.0) + 0.005) * (1.0 + r2) ** 0.8
    )
    strength[dt <= 0.0] = 0.0
    parent = 1 + np.argmax(strength[:, 1:], axis=1)
    neighbor = strength[np.arange(len(t)), parent]
    seed = strength[:, 0]
    # The background competes as strongly as an M3 about 4 km away
    # a day earlier. These are relative scores, not fitted probabilities.
    total = 0.1 + seed + neighbor
    immigrant = 0.1 / total
    direct = seed / total
    branch = neighbor / total

    # A seed descendant is either a direct child or reached through the
    # neighbor's own seed lineage. A missing parent has zero branch weight.
    gen2 = np.zeros(len(t))
    for i in range(1, len(t)):
        j = parent[i]
        gen2[i] = branch[i] * (direct[j] + gen2[j])
    gen3 = branch * gen2[parent]
    unrelated = np.maximum(branch - gen2, 0.0)
    return tuple(a[start:].mean() for a in (immigrant, unrelated, gen2, gen3))
