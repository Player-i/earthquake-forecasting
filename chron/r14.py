import numpy as np


def forecast(x):
    """Pool weekly M4+ cumulative hazards with one-quarter weight on V3."""
    current = np.clip(np.asarray(x["climbed4"], dtype=float), 0.0, 1.0 - 1e-15)
    older = np.clip(np.asarray(x["v34"], dtype=float), 0.0, 1.0 - 1e-15)
    return -np.expm1(0.75 * np.log1p(-current) + 0.25 * np.log1p(-older))
