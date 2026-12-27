"""Estimate a shared rate correction for activity moving from ring to disk."""

import numpy as np


def _features(rows):
    def nonnegative(name):
        x = np.asarray(rows[name], dtype=float)
        return np.where(np.isfinite(x), np.maximum(x, 0.0), 0.0)

    early = nonnegative("shellEarly")
    late = nonnegative("shellLate")
    ring = early + late
    disk = nonnegative("n3")
    day1 = np.minimum(nonnegative("d1"), disk)
    day2 = disk - day1

    # Compare the two day splits. A common decay profile cancels even if
    # the ring has a much larger area. Soften the contrast for sparse pairs.
    scale = np.sqrt((ring + 2) * (disk + 2) * (ring + disk + 2))
    lead = np.tanh(2 * np.maximum(early * day2 - late * day1, 0) / scale)

    arrivals = np.minimum(nonnegative("f07_immigrant_share"), 1)
    offspring = np.minimum(nonnegative("f07_immigrant_offspring"), 1)
    secondary = np.minimum(nonnegative("daughter"), 1)
    external = np.minimum(arrivals + offspring, 1)
    # A large ring peak lends support, but its day is unknown. Use it
    # only as a modest modifier of the directional evidence.
    peak = np.clip((nonnegative("shellMax") - 3) / 1.5, 0, 1)
    inward = lead * (0.8 + 0.2 * peak)
    return np.column_stack((
        inward,
        inward * external,
        inward * (offspring + arrivals * secondary - arrivals * (1 - secondary)),
    ))


def predict(train, y, test):
    x = _features(train)
    z = _features(test)
    _, region = np.unique(np.asarray(train["net"]), return_inverse=True)
    score = np.zeros(x.shape[1])
    info = np.eye(x.shape[1]) / 0.32**2
    center = np.zeros(x.shape[1])

    # One regularized Fisher step for a log multiplier on cumulative
    # hazard. The more frequent M4 hits inform productivity even in a
    # fold with no M5 hits. Discount their contribution for tail transfer.
    for j, name, weight in ((0, "base4", 0.5), (1, "base5", 1.0)):
        p = np.clip(np.asarray(train[name], dtype=float), 1e-10, 1 - 1e-10)
        derivative = -np.log1p(-p) / p
        fisher = p * (1 - p) * derivative**2
        if j == 1 and len(p):
            center = np.average(x, axis=0, weights=fisher)

        # Project out nuisance regional offsets in training only.
        total = np.bincount(region, weights=fisher)
        xc = x.copy()
        for k in range(x.shape[1]):
            sums = np.bincount(region, weights=fisher * x[:, k])
            xc[:, k] -= (sums / total)[region]
        residual = derivative * (y[:, j] - p)
        score += weight * np.sum(xc * residual[:, None], axis=0)
        info += weight * (xc.T @ (xc * fisher[:, None]))

    beta = np.linalg.solve(info, score)
    change = 0.45 * np.tanh(((z - center) @ beta) / 0.45)
    base = np.clip(np.asarray(test["base5"], dtype=float), 1e-10, 1 - 1e-10)
    prob = -np.expm1(np.log1p(-base) * np.exp(change))
    return np.clip(prob, 1e-12, 1 - 1e-12)
