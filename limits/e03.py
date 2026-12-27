"""A shared odds correction for changes in low-magnitude detection."""

import numpy as np
from scipy.special import expit, logit


def _features(frame):
    def col(name):
        return frame[name].to_numpy(dtype=float)

    # Compare the recorded upper-half fraction with that implied by the
    # tail slope. Missing small events increase this ratio at fixed b.
    local_weight = col("local3") / (col("local3") + 80.0)

    def pooled(suffix):
        return (local_weight * col("loc" + suffix)
                + (1.0 - local_weight) * col("area" + suffix))

    high = np.clip(1.0 - pooled("Capture"), 0.10, 0.95)
    factor = 0.5 * np.log(10.0)
    deficit = np.log(high) + factor * pooled("TailB")
    change = (-pooled("Drift") / high
              + factor * (pooled("NewB") - pooled("OldB")))

    n = col("n3")
    # Shrink the two-day estimate toward the local catalog. A shift in the
    # low fraction between days is more reliable when both days are busy.
    excess = np.log((col("n35") + 10.0 * high) / ((n + 10.0) * high))
    first, second = col("d1"), n - col("d1")
    balance = first * second / (first * second + 4.0 * n)
    shift = col("shiftLow") * balance
    busy = np.tanh(np.log(n / 5.0))
    late = np.tanh(col("decayErr") / 2.0)

    x = np.column_stack((
        deficit, pooled("Floor") - 3.0, change, -pooled("Drift") * 2.0,
        deficit * busy, excess, excess * busy, excess * late, shift * 2.0,
    ))
    return np.clip(x, -0.8, 0.8)


def _prior(frame):
    p = frame[["r4", "r5", "r6"]].to_numpy(dtype=float)
    return np.minimum.accumulate(np.clip(p, 1e-10, 1.0 - 1e-10), axis=1)


def predict(train, y, test):
    x = _features(train)
    p = _prior(train)
    peak = np.maximum(train["mag"].to_numpy(), train["maxmag"].to_numpy())
    _, region = np.unique(train["net"].to_numpy(), return_inverse=True)
    information = 30.0 * np.eye(x.shape[1])
    score = np.zeros(x.shape[1])

    # One regularized logistic scoring step around the incumbent. Profile
    # out a nuisance intercept per training network and threshold so that
    # only within-network comparisons inform the common slopes.
    for j, cutoff in enumerate((3.95, 4.95, 5.95)):
        weight = np.where(peak < cutoff, 1.0, 0.35)
        v = weight * p[:, j] * (1.0 - p[:, j])
        mass = np.bincount(region, weights=v)
        sums = np.column_stack([np.bincount(region, weights=v * f) for f in x.T])
        centered = x - (sums / np.maximum(mass[:, None], 1e-12))[region]
        residual = weight * ((y >= cutoff) - p[:, j])
        score += np.einsum("i,ij->j", residual, centered)
        information += np.einsum("ij,ik->jk", centered * v[:, None], centered)

    coef = np.linalg.solve(information, score)
    offset = np.einsum("ij,j->i", _features(test), coef)
    # The same bounded log-odds shift preserves nesting at all thresholds.
    return expit(logit(_prior(test)) + 0.35 * np.tanh(offset[:, None] / 0.35))
