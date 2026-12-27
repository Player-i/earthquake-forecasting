"""Credibility estimates of first-crossing odds relative to the incumbent."""

import numpy as np
from scipy.special import expit, logit


def _groups(x):
    # Distinguish a lull in a recurrent source from an isolated sequence.
    history = (x["coreQuiet"].to_numpy() >= 0.90).astype(int)
    history += 2 * (x["core7"].to_numpy() > 0)

    # Treat renewed activity just outside the disk separately from local decay.
    shell = x["shellLate"].to_numpy()
    active = (shell > x["shellEarly"].to_numpy()) & (
        shell > (x["shellPrior"].to_numpy() + 1) / 730
    )
    context = history + 4 * active

    rising = ((x["decayErr"].to_numpy() > 1.2)
              | (x["growthErr"].to_numpy() > 1.2)
              | (x["jumpLate"].to_numpy() >= 0.7))
    phase = np.select(
        [x["last"].to_numpy() <= 0.5, x["last"].to_numpy() <= 1, rising],
        [0, 1, 3], default=2,
    )
    return phase, context, 8 * phase + context


def _inputs(x):
    p = np.clip(x[["r4", "r5", "r6"]].to_numpy(dtype=float), 1e-10, 1 - 1e-10)
    peak = np.maximum(x["mag"].to_numpy(), x["maxmag"].to_numpy())
    return p, peak[:, None] < np.array([3.95, 4.95, 5.95])


def predict(train, y, test):
    base, first = _inputs(train)
    prior, eligible = _inputs(test)
    _, region = np.unique(train["net"].to_numpy(), return_inverse=True)
    score = np.zeros(len(train))
    info = np.zeros(len(train))

    for j, cutoff in enumerate((3.95, 4.95, 5.95)):
        p = base[:, j]
        residual = first[:, j] * ((y >= cutoff) - p)
        weight = first[:, j] * p * (1 - p)
        # Remove the average odds error within each training network.
        total = np.bincount(region, weights=residual)
        exposure = np.bincount(region, weights=weight)
        score += residual - weight * (total / np.maximum(exposure, 1e-9))[region]
        info += weight

    # One log-odds step with credibility I/(I+K). Blend the two marginal
    # estimates with the finer joint estimate to stabilize sparse cells.
    shift = np.zeros(len(test))
    for a, b, share, k in zip(_groups(train), _groups(test),
                              (0.3, 0.3, 0.4), (24, 24, 16)):
        numerator = np.bincount(a, weights=score, minlength=32)
        precision = np.bincount(a, weights=info, minlength=32)
        shift += share * (numerator / (precision + k))[b]

    odds_change = np.clip(shift, -0.40, 0.40)[:, None] * eligible
    return np.minimum.accumulate(expit(logit(prior) + odds_change), axis=1)
