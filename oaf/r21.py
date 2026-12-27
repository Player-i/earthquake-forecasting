"""Allow a small residual chance of M4+ descendants after a first M3–3.9 shock."""

import numpy as np


def propose(x, p):
    start, radius = x[["start", "radius"]].to_numpy(dtype=float, na_value=np.nan).T
    q = np.array(p, dtype=float, copy=True)
    use = (np.isfinite(start) & (start >= 0.) & np.isfinite(radius)
           & (radius > 0.) & (q[:, 0] > q[:, 1]))
    if not use.any():
        return q

    # SCEDC M3 fit in results/stockman/fits/30_2014.json. Integrate the
    # spatial kernel over a disk centered on each prospective parent.
    mag = np.arange(30, 40) / 10.
    weights = np.exp(-2.367138682229099 * (mag - 3.))
    weights /= weights.sum()
    big = 1082 / 11154
    rho = .589238901606724
    d = 10. ** -.3196905602918918 * np.exp(.7482932807825468 * (mag - 2.95))
    amp = 10. ** -2.3731216946720424 * np.exp(1.500706404534005 * (mag - 2.95))
    amp *= np.pi / (rho * d ** rho)
    local = amp * (1. - (1. + radius[use, None] ** 2 / d) ** -rho)

    # Time kernel for parents at bin midpoints and children in later
    # portions of the week. Evaluate the slow exponential taper at mid-lag.
    edges = np.linspace(0., 7., 29)
    mid = .5 * (edges[1:] + edges[:-1])
    lag = np.maximum(edges[None, :] - mid[:, None], 0.)
    c, exponent = 10. ** -2.706911658942671, .018405387414445976
    kernel = np.diff((lag + c) ** exponent, axis=1) / exponent
    kernel *= np.exp(-.5 * (lag[:, 1:] + lag[:, :-1]) / 10. ** 3.6616308148870833)

    # A child either hits M4+ directly or starts its own subthreshold tree.
    branch = np.zeros((len(local), len(mid)))
    for _ in range(16):
        exposure = (big + (1. - big) * branch) @ kernel.T
        hits = -np.expm1(-exposure[:, :, None] * local[:, None, :])
        branch = (hits * weights).sum(axis=2)

    # First-arrival distribution under an Omori rate matched to weekly P3.
    active, large = q[use].T
    elapsed = np.log1p(edges / (start[use, None] + .05))
    fraction = elapsed / elapsed[:, -1:]
    first = -np.diff((1. - active[:, None]) ** fraction, axis=1) / active[:, None]
    # The learned transfer already models branching. Apply only one eighth
    # of this conditional increment to the remaining M3-only probability.
    q[use, 1] += (active - large) * (first * branch).sum(axis=1) / 8.
    return q
