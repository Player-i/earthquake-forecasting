import numpy as np


def shift(x, p):
    """Raise weekly M4+ odds for dense M3-only sequences under Omori decay."""
    age = np.maximum(np.asarray(x["age"], float), 0.0)
    start = np.maximum(np.asarray(x["start"], float), age)
    n = np.asarray(x["n3"], float)
    rate = -np.log1p(-np.clip(np.asarray(p, float), 1e-9, 1 - 1e-9))

    # Integrate 1/(t+c) over the observed interval and the forecast week.
    c = 0.1
    observed = np.log1p(age / c)
    weekly = np.log1p(7.0 / (start + c))
    # At b=1, the initial weekly rate implies ten times as many M3+ events.
    expected = 10.0 * rate * observed / weekly
    # Shrink sparse counts toward the initial rate with two prior events.
    ratio = (n + 2.0) / (expected + 2.0)
    swarm = np.maximum(n - 1.0, 0.0) / (n + 1.0)
    extra = rate * swarm * (ratio - 1.0) ** 2 / (1.0 + ratio)
    # Poisson event odds are exp(rate)-1. Evaluate the log ratio stably.
    delta = extra + np.log(-np.expm1(-rate - extra) / -np.expm1(-rate))
    return np.where((np.asarray(x["n4"]) == 0) & (ratio > 1.0), delta, 0.0)
