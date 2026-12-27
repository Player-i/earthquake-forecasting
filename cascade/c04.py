"""A bounded correction for a return to activity after a mid-sequence lull."""

import numpy as np


def _restart(frame):
    counts = np.column_stack([np.asarray(frame[f"tBin{i}"], float) for i in range(8)])
    cumulative = counts.cumsum(axis=1)
    # Integrated exposure under a reference rate proportional to 1/(t + .05),
    # with t in days. The unknown overall rate cancels in the comparisons.
    exposure = np.log1p(np.arange(1, 9) * 0.25 / 0.05)
    early = cumulative[:, 1]
    strength = np.zeros(len(frame))
    for start in range(4, 8):
        # First 12 hours, then a possible lull of at least 12 hours,
        # then a sustained or abrupt return starting on day two.
        middle = cumulative[:, start - 1] - early
        late = cumulative[:, -1] - cumulative[:, start - 1]
        gap = exposure[start - 1] - exposure[1]

        def excess(n, duration):
            # Conditional binomial contrast with one extra count in the
            # variance to damp isolated reports in nearly empty sequences.
            z = (n * gap - middle * duration) / np.sqrt(
                (n + middle + 1.0) * duration * gap
            )
            return np.clip(z / 2.5, 0.0, 1.0)

        before = excess(early, exposure[1])
        after = excess(late, exposure[-1] - exposure[start - 1])
        strength = np.maximum(strength, np.sqrt(before * after))
    return strength


def _fit(x, p, hits, network, prior):
    # One regularized Fisher scoring step for a multiplicative change in
    # cumulative hazard. Remove network-specific offsets on training data.
    p = np.clip(np.asarray(p, float), 1e-9, 1 - 1e-9)
    hazard = -np.log1p(-p)
    score = (hits - p) * hazard / p
    weight = hazard ** 2 * (1 - p) / p
    total = np.bincount(network, weights=weight)
    mean = np.bincount(network, weights=weight * x) / np.maximum(total, 1e-15)
    centered = x - mean[network]
    precision = 1.0 / 0.4 ** 2
    slope = (precision * prior + np.sum(centered * score)) / (
        precision + np.sum(weight * centered ** 2)
    )
    return np.clip(slope, -0.5, 0.5), np.average(x, weights=weight)


def predict(train, y, test):
    base = np.clip(np.asarray(test["base5"], float), 1e-9, 1 - 1e-9)
    if not len(train) or not len(test):
        return base
    network = np.unique(np.asarray(train["net"]), return_inverse=True)[1]
    x = _restart(train)
    # A change in the expected number of future shocks may affect both
    # thresholds. Partially transfer the M4 estimate to the sparse M5 fit.
    slope4, _ = _fit(x, train["base4"], y[:, 0], network, 0.0)
    slope5, center = _fit(x, train["base5"], y[:, 1], network, 0.7 * slope4)
    shift = slope5 * (_restart(test) - center)
    prediction = -np.expm1(np.log1p(-base) * np.exp(shift))
    return np.clip(prediction, 1e-12, 1 - 1e-12)
