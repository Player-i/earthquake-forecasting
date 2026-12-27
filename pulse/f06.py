"""A tight displaced layer or sustained depth migration may signal new
fault activation. Rounded and repeatedly assigned depths can mimic a layer
or a jump when the location procedure changes.
"""

import numpy as np


NAMES = (
    "depth_agreement",
    "displaced_layer",
    "depth_rise",
    "depth_migration",
    "depth_heaping",
)


def features(obs, env, radius):
    """Measure vertical structure with a 5 km tolerance for depth errors."""
    depths = obs[:, 4]
    z = depths[1:]
    n = z.size

    # A dominant exact value is stronger evidence of fixed depths than
    # integer reporting alone. Count repeats beyond the first occurrence.
    whole = np.abs(depths - np.rint(depths)) < 1e-6
    counts = np.unique(depths, return_counts=True)[1]
    heaping = 0.4 * whole.mean() + 0.6 * (counts.max() - 1) / n
    trust = 1.0 - heaping

    # Agreement is centered at a 5 km separation. A single offset event
    # provides some evidence of mismatch but cannot define a second layer.
    agreement = np.mean(1.0 / (1.0 + ((z - depths[0]) / 5.0) ** 2))
    aligned = trust * (agreement - 0.5) * n / (n + 1)
    if n == 1:
        return aligned, 0.0, 0.0, 0.0, heaping

    center = np.median(z)
    width = np.median(np.abs(z - center))
    offset = abs(center - depths[0])
    support = trust * (n - 1) / (n + 2)
    layer = support * offset / (offset + 5.0) * 5.0 / (5.0 + width)

    # Compare equally populated halves, dropping the middle event for
    # odd n. Omit the seed so its own depth bias cannot drive migration.
    k = n // 2
    early, late = z[:k], z[-k:]
    first, last = np.median(early), np.median(late)
    noise = np.median(np.abs(early - first)) + np.median(np.abs(late - last))
    hours = 24.0 * (np.median(obs[-k:, 0]) - np.median(obs[1:k+1, 0]))
    grid_change = abs(whole[1:k+1].mean() - whole[-k:].mean())
    weight = support * hours / (hours + 1.0) * (1.0 - grid_change)
    rise = weight * (first - last) / (5.0 + noise + abs(first - last))
    return aligned, layer, rise, abs(rise), heaping
