"""Shared, regularized odds update for changes in aftershock transmission."""

import numpy as np
from scipy.special import expit, logit


def _features(frame):
    def f(name):
        return np.asarray(frame[name], dtype=float)

    n = f("n3")
    b = np.clip(f("branch"), 0, 1)
    d = np.clip(f("daughter"), 0, 1)
    # Compare the fraction of pressure from offspring now with the fraction
    # of transmissions attributed to offspring earlier in the sequence.
    odds_change = logit(.02 + .96 * d) - logit(.02 + .96 * b)
    replacement = np.tanh(odds_change / 3) * (n - 1) / (n + 2)
    chain = np.sqrt(b * d)

    # Separate sustained activity from a single burst. Condition the expected
    # number of occupied second-day bins on the observed sequence size.
    edges = np.arange(4, 9) * .25
    mass = np.diff(np.log(edges + .03)) / np.log(2.03 / .03)
    occupied = sum((f("tBin%d" % j) > 0).astype(float) for j in range(4, 8))
    expected = -np.expm1(n[:, None] * np.log1p(-mass)).sum(axis=1)
    continuity = np.tanh((occupied - expected) / 1.6)
    growth = np.tanh(f("zClock") / np.sqrt(4 + .12 * n))
    surge = np.tanh(np.maximum(f("switchBF"), 0) / 3)
    restart = np.tanh(f("restart") / 3) * np.exp(-.5 * f("lastClockGap"))
    relocated = f("recenter") * f("follow") / (2 + f("follow"))

    # Activity outside the disk can seed new chains. Damp the signal in
    # naturally busy rings and allow a larger effect near the disk boundary.
    early, late = f("shellEarly"), f("shellLate")
    baseline = (f("shellPrior") + 1) / 730
    pressure = np.log1p((.5 * early + late) / (1.5 + 1.5 * baseline))
    pressure = 3 * np.tanh(pressure / 3)
    total = early + late
    accelerating = np.tanh((late - early) / np.sqrt(3 + total + .05 * total**2))
    external = np.clip(f("shellMax") - 3.5, 0, 3) * np.tanh(.4 + pressure)
    rim = (f("outer") - .35) * n / (1 + n)

    # Each scale is a prior standard deviation in log odds per feature unit.
    return np.column_stack((
        .14 * d, .12 * b, .16 * replacement, .11 * growth,
        .14 * continuity, .23 * chain * surge, .20 * chain * restart,
        .18 * d * relocated, .11 * pressure, .11 * accelerating,
        .15 * external, .16 * pressure * rim,
    ))


def _prior(frame):
    return np.clip(np.asarray(frame[["r4", "r5", "r6"]], float), 1e-10, 1 - 1e-10)


def _maximum(frame):
    return np.maximum(np.asarray(frame["mag"], float), np.asarray(frame["maxmag"], float))


def predict(train, y, test):
    base = _prior(test)
    if not len(train) or not len(test):
        return np.minimum.accumulate(base, axis=1)
    x, xt = _features(train), _features(test)
    p = _prior(train)
    maximum, maximum_t = _maximum(train), _maximum(test)
    net = np.asarray(train["net"], int)
    k = x.shape[1]
    info = np.eye(2 * k)
    score = np.zeros(2 * k)
    designs = []
    for j, threshold in enumerate((3.95, 4.95, 5.95)):
        first = maximum < threshold
        first_t = maximum_t < threshold
        w = p[:, j] * (1 - p[:, j])
        # Remove each network's mean offset separately for first crossings
        # and repeats. At prediction only pooled training centers are used.
        z = np.empty_like(x)
        zt = xt.copy()
        for status in (False, True):
            rows = first == status
            pool = rows if rows.any() else np.ones_like(rows)
            zt[first_t == status] -= np.average(x[pool], axis=0, weights=w[pool])
            for group in np.unique(net[rows]):
                mask = rows & (net == group)
                z[mask] = x[mask] - np.average(x[mask], axis=0, weights=w[mask])

        # Pool slopes across all magnitude thresholds with a smaller,
        # partially pooled difference between first crossings and repeats.
        z = np.column_stack((z, z * (first[:, None] - .5)))
        designs.append(np.column_stack((zt, zt * (first_t[:, None] - .5))))
        emphasis = np.where(first, 1., .65)
        residual = (np.asarray(y) >= threshold) - p[:, j]
        score += np.einsum("ni,n->i", z, emphasis * residual)
        info += np.einsum("ni,nj->ij", z, z * (w * emphasis)[:, None])

    # One Fisher step from the calibrated prior, with bounded extrapolation.
    beta = np.linalg.solve(info, score)
    update = np.column_stack([np.einsum("ni,i->n", z, beta) for z in designs])
    result = expit(logit(base) + .65 * np.tanh(update / .65))
    return np.minimum.accumulate(result, axis=1)
