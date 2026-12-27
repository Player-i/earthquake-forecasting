"""Outward diffusion and larger shocks near an advancing front may precede escalation."""

import numpy as np


NAMES = ("log_diffusivity", "diffusion_gain", "outer_front_mark")


def features(obs, env, radius):
    t, mag, x, y = obs[1:, :4].T
    r2 = x * x + y * y
    # A one-hour time offset limits sensitivity to immediate arrivals. D is
    # the apparent horizontal diffusivity r^2 / (4t) in km^2 per day.
    age = t + 1.0 / 24.0
    level = np.log1p(r2 / (4.0 * age)).mean()
    k = int(np.searchsorted(t, 0.25, side="right"))
    if k == 0 or k == t.size:
        return level, 0.0, 0.0

    # Project the first six hours' geometric radius as a sqrt(time) front.
    # Soften distances within 1 km and cap the prediction at the disk edge.
    log_r = 0.5 * np.log1p(r2)
    log_age = np.log(age)
    base = log_r[:k].mean()
    front = base + 0.5 * (log_age[k:] - log_age[:k].mean())
    front = np.minimum(front, 0.5 * np.log1p(radius * radius))
    residual = log_r[k:] - front
    gain = np.abs(log_r[k:] - base) - np.abs(residual)

    # Center the magnitude rank under a b=1 Gutenberg-Richter law. Give
    # most weight to late events reaching or exceeding the projected front.
    mark = 0.5 - np.power(10.0, 2.95 - mag[k:])
    reach = np.exp(2.0 * np.minimum(residual, 0.0))
    n = t.size - k
    weight = (k / (k + 2.0)) * (n / (n + 2.0))
    return level, weight * gain.mean(), weight * np.mean(mark * reach)
