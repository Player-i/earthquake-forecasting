"""Weekly count controls from forecast_v529/model.py and forecast_v547/model.py
at 036ca0b552a45c4dedbe0774b14c1ec6b448d29f.

V5.47 needs two full forecast lengths of observed history. At the 48-hour
issue it cannot run, so its V5.29 fallback is already represented once.
For older issues the released likelihood also needs individual recent M3+
event times. Aggregate counts establish those times only for empty histories.
Never fill them from a revised catalog or by interpolating between updates.
"""

import numpy as np


def v547_available(issues):
    """Rows on which the issued counts alone permit exact weekly V5.47."""
    return ((issues["age"] >= 14) & (issues["n3"] == 0)).to_numpy()


def controls(issues):
    """Return paired P(M≥3), P(M≥4) arrays in issue order, using days as units."""
    values = issues[["age", "start", "n3", "n4", "mcat"]].to_numpy(dtype=float)
    age, start, n3, n4, mc = values.T
    if (not np.isfinite(values).all() or (age <= 0).any() or (start < age).any()
            or (n4 < 0).any() or (n4 > n3).any()
            or (n3 % 1 != 0).any() or (n4 % 1 != 0).any()):
        raise ValueError("Invalid issue times, Mcat or nested M3/M4 counts")

    rate = 2 + np.log1p(age / .05)
    exposure = np.log1p(7 / (start + .05))
    q0 = 10. ** (np.maximum(3., mc) - np.maximum(4., mc))
    q = np.column_stack((np.ones_like(n3), (n4 + (.1 + q0)) / (n3 + 2)))
    a = np.log1p(q * exposure[:, None] / rate[:, None])
    base = -np.expm1(-(n3[:, None] + .25) * a)
    result = {"v529": base}

    eligible = v547_available(issues)
    if eligible.any():
        # No M3 events means the sole assignment has zero background events.
        # With equal model priors, its Bayes factor gives the posterior odds.
        odds = (35 / (35 + 14)) ** .1
        b = np.log1p(q[eligible] * 7 / (35 + 14))
        local = -np.expm1(-.25 * a[eligible] - .1 * b)
        mixed = base.copy()
        mixed[eligible] = (base[eligible] + odds * local) / (1 + odds)
        result["v547" if eligible.all() else "v547_fallback"] = mixed
    return result
