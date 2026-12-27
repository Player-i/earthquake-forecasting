import numpy as np


def forecast(x):
    """Shrink learned weekly M4+ risk toward raw ETAS using aftershock evidence."""
    raw = np.clip(np.asarray(x["etas4"], dtype=float), 0.0, 1.0)
    learned = np.clip(np.asarray(x["climbed4"], dtype=float), 0.0, 1.0)
    n3 = np.asarray(x["n3"], dtype=float)
    n4 = np.asarray(x["n4"], dtype=float)

    # Under b=1, ten M3-only events carry roughly one M4 equivalent.
    evidence = 1.0 + n4 + 0.1 * np.maximum(n3 - n4, 0.0)
    # Give the ETAS prior one pseudo-observation in a beta posterior mean.
    prior_weight = 1.0 / (1.0 + evidence)
    return prior_weight * raw + (1.0 - prior_weight) * learned
