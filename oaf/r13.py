"""Allow slower Omori decay in sequences with many M3+ events.

Secondary triggering can sustain activity in productive sequences. Let
the exponent fall from 1 toward 0.9, halfway at ten observed M3+ events
(one expected M4+ under b=1). Normalize the decay curves to the same
elapsed exposure, preserving the incumbent's inferred productivity and
relative M4+ hazard.
"""

import numpy as np


def propose(x, p):
    data = x[["age", "start", "n3"]].to_numpy(dtype=float, na_value=np.nan)
    age, start, n = data.T
    use = np.isfinite(data).all(axis=1) & (age > 0) & (start >= age) & (n > 0)
    delta = .1 * n[use] / (10. + n[use])  # one minus the new exponent
    elapsed = np.log1p(age[use] / .05)
    week = np.log1p(7. / (start[use] + .05))

    # Ratio of weekly to elapsed Omori integrals, relative to exponent 1.
    scale = (np.exp(delta * np.log1p(start[use] / .05))
             * np.expm1(delta * week) / np.expm1(delta * elapsed)
             * elapsed / week)
    q = np.array(p, dtype=float, copy=True)
    with np.errstate(divide="ignore"):
        q[use] = -np.expm1(np.log1p(-q[use]) * scale[:, None])
    return q
