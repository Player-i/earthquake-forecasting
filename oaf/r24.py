"""Hedge geographic transfer risk with one-eighth weight on V5.29 at both thresholds."""

import numpy as np


def propose(x, p):
    control = x[["v5293", "v5294"]].to_numpy(dtype=float)
    return .875 * np.asarray(p, dtype=float) + .125 * control
