"""Fixed ETAS and Omori hazard blend with a short-term activity correction."""

import numpy as np
from scipy.special import expi


def _values(frame, name, default=0.0):
    x = np.asarray(frame[name], dtype=float)
    return np.where(np.isfinite(x), x, default)


def _mean_energy(floor):
    """Gutenberg–Richter b=1 mean of the capped productivity above floor."""
    ceiling = 4.0 + 3.0 / 0.7
    floor = np.minimum(floor, ceiling)
    tail = 10.0 ** (-0.3 * (ceiling - floor))
    return 10.0 ** (0.7 * (floor - 4.0)) * (1.0 + 0.7 / 0.3 * (1.0 - tail))


def _energy_residual(frame, has_energy):
    n3 = np.maximum(_values(frame, "n3"), 1.0)
    expected = n3 * _mean_energy(2.95)
    if has_energy:
        observed = np.maximum(_values(frame, "energy"), 0.0)
        floor = np.clip(_values(frame, "cut", 2.95), -5.0, 9.0)
        # Condition on the observed number below M2.95 so a lower reporting
        # threshold does not by itself imply excess triggering.
        width = np.maximum(2.95 - floor, 1e-6)
        low_mean = (10.0 ** (0.7 * (floor - 4.0)) / 0.3
                    * np.expm1(-0.3 * np.log(10.0) * width)
                    / np.expm1(-np.log(10.0) * width))
        low_count = np.maximum(_values(frame, "n") - n3, 0.0)
        expected = n3 * _mean_energy(np.maximum(2.95, floor)) + low_count * low_mean
    else:
        # Integrate over each magnitude bin. Under b=1, one tenth of events
        # above each threshold also exceed the next threshold.
        means = _mean_energy(np.arange(3, 8) - 0.05)
        bins = (means[:-1] - 0.1 * means[1:]) / 0.9
        counts = np.stack([n3] + [_values(frame, k) for k in ("n4", "n5", "n6", "n7")])
        observed = np.sum(bins[:, None] * np.maximum(counts[:-1] - counts[1:], 0.0), axis=0)
        observed += means[-1] * np.maximum(counts[-1], 0.0)

    # Two M4-equivalent units of prior productivity stabilize small catalogs.
    return np.clip(np.log(2.0 + observed) - np.log(2.0 + expected), -2.0, 2.0)


def _activity_residual(frame, age):
    # Omori density proportional to 1/(t+c), conditioned on the history count.
    c, tau = 0.05, 0.25
    total = np.log1p(age / c)
    late_share = np.log((age + c) / (1.0 + c)) / total
    # Integrate exp(-(age-t)/tau) against the same density.
    upper = (age + c) / tau
    recent_share = np.exp(-upper) * (expi(upper) - expi(c / tau)) / total
    n = np.maximum(_values(frame, "n"), 0.0)
    late = np.clip(n - _values(frame, "d1"), 0.0, n)
    recent = np.clip(_values(frame, "recent"), 0.0, n)
    day_ratio = np.log((late + 4.0) / (n * late_share + 4.0))
    recent_ratio = np.log((recent + 1.5) / (n * recent_share + 1.5))
    return np.clip(0.14 * day_ratio + 0.20 * recent_ratio, -0.6, 0.6)


def predict(train, y, test):
    """Return one seven-day probability per row without fitting any parameters."""
    omori = np.clip(_values(test, "omori", 0.5), 1e-10, 1.0 - 1e-10)
    base = np.clip(_values(test, "base", omori), 1e-10, 1.0 - 1e-10)
    hazard = -0.8 * np.log1p(-base) - 0.2 * np.log1p(-omori)
    age = np.clip(_values(test, "age", 2.0), 1.0, 30.0)
    gap = np.maximum(_values(test, "start", age) - age, 0.0)
    # Attenuate short-lived excess activity for windows starting after a gap.
    taper = np.log1p(7.0 / (gap + 0.25)) / np.log1p(7.0 / 0.25)
    correction = 0.17 * _energy_residual(test, "energy" in train)
    if "recent" in train:
        correction += _activity_residual(test, age)
    probability = -np.expm1(-hazard * np.exp(taper * correction))
    return np.clip(probability, 1e-10, 1.0 - 1e-10)
