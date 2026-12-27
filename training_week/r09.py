import numpy as np
from scipy.special import expit


def forecast(x):
    """Discount ETAS hazard for a high-b swarm or background mixture in large circles."""
    p = np.asarray(x["p0"], dtype=float)
    n3 = np.asarray(x["n3"], dtype=float)
    n4 = np.asarray(x["n4"], dtype=float)
    radius = np.asarray(x["radius"], dtype=float)

    # Contamination odds scale with area relative to mainshock productivity.
    log_odds = np.log(0.1) + 2 * np.log(radius / 30) - np.log(10) * (
        np.asarray(x["mag"], dtype=float) - 5
    )
    # Compare M4 fractions for b=1.5 and b=1. Temper correlated swarm marks.
    q = 10 ** -1.5
    evidence = n4 * np.log(q / 0.1) + (n3 - n4) * np.log((1 - q) / 0.9)
    weight = expit(log_odds + 0.5 * evidence)

    # Keep half the hazard independent of the observed small-event population.
    reduced = 1 - (1 - p) ** (0.5 + 0.5 * q / 0.1)
    return np.clip(p + weight * (reduced - p), 0, 1)
