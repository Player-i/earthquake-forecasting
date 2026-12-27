"""A shrunk case-control ranking update to the incumbent first-crossing odds."""

import numpy as np
from scipy.linalg import solve
from scipy.special import expit, logit


def _context(frame):
    def col(name):
        return np.asarray(frame[name], dtype=float)

    # Occupancy is less affected by a single prolific sequence than raw counts.
    occupied = np.log1p(104 * (1 - col("coreQuiet")))
    weekly_rate = -np.log((104 * col("locQuiet") + 1) / 106)
    lull = np.log1p(weekly_rate * col("locGap") / 7)
    paired = (col("locPairs") + 1) / (col("locActive") + 4)

    # A power-law tail predicts the share above 3.45 when detection starts
    # at 2.95. Positive residuals suggest missing small reports.
    def deficit(prefix):
        return (np.log1p(-col(prefix + "Capture"))
                + 0.5 * np.log(10) * col(prefix + "TailB"))

    area = deficit("area")
    local = deficit("loc")
    late = np.arcsinh((col("decayErr") + col("growthErr")) / 2)
    quiet = (col("d1") == col("n3")) & (col("shellLate") == 0)
    peak = np.maximum(col("mag"), col("maxmag"))
    features = np.column_stack((
        peak, np.log1p(col("n3")), occupied, col("coreBurst"), lull,
        col("locGap") / (7 + col("locSilence")), paired,
        area, local - area, col("locTailB"),
        col("locNewB") - col("locOldB"), col("locDrift"),
        late, np.log1p(col("lastClockGap")), quiet,
        quiet * (occupied - 2), late * local, col("shiftLow"),
        col("jumpLate") * np.maximum(late, 0),
    ))
    prior = np.clip(frame[["r4", "r5", "r6"]].to_numpy(dtype=float),
                    1e-10, 1 - 1e-10)
    return features, peak, prior


def _ranking(x, p, outcome, net):
    """Score and expected curvature of all discordant within-network pairs."""
    score = np.zeros(x.shape[1])
    info = np.zeros((x.shape[1], x.shape[1]))
    for region in np.unique(net):
        mask = net == region
        q, z, event = p[mask], x[mask], outcome[mask]
        # Weight a discordant pair by its prior probability of discordance.
        # Its logistic ranking score then factors into a case and a control
        # weight, so there is no need to sample or materialize pairs.
        case = (1 - q) * event
        control = q * (~event)
        v = q * (1 - q)
        total = v.sum()
        denom = total + 2
        weights = (control.sum() * case - case.sum() * control) / denom
        score += np.einsum("i,ij->j", weights, z)
        # Each pair contributes v_i v_j times the outer product of the
        # feature difference in expectation.
        z = z - np.average(z, axis=0, weights=v)
        info += (total / denom) * np.einsum("ij,ik->jk", z * v[:, None], z)
    return info, score


def predict(train, y, test):
    features, peak, prior = _context(train)
    future, observed, base = _context(test)
    net = np.asarray(train["net"])
    y = np.asarray(y)
    dim = features.shape[1] + 1
    # Penalize both absolute slopes and deviations between M4 and M5.
    eye = np.eye(dim)
    info = np.block([[650 * eye, -500 * eye], [-500 * eye, 650 * eye]])
    score = np.zeros(2 * dim)
    design = []
    for j, cutoff in enumerate((3.95, 4.95)):
        risk = peak < cutoff
        p = prior[risk, j]
        if not p.size:
            design.append(np.zeros((len(test), dim)))
            continue
        v = p * (1 - p)
        x = np.column_stack((features[risk], logit(p)))
        xt = np.column_stack((future, logit(base[:, j])))
        center = np.average(x, axis=0, weights=v)
        scale = np.sqrt(np.average((x - center) ** 2, axis=0, weights=v) + 0.0025)
        x = np.clip((x - center) / scale, -3, 3)
        xt = np.clip((xt - center) / scale, -3, 3)
        design.append(xt - np.average(x, axis=0, weights=v))
        h, g = _ranking(x, p, y[risk] >= cutoff, net[risk])
        block = slice(j * dim, (j + 1) * dim)
        info[block, block] += h
        score[block] += g

    slopes = solve(info, score, assume_a="pos").reshape(2, dim)
    odds = logit(base)
    for j, cutoff in enumerate((3.95, 4.95)):
        change = np.einsum("ij,j->i", design[j], slopes[j])
        update = 0.45 * np.tanh(change / 0.5) * (observed < cutoff)
        odds[:, j] += update
        if j == 1:
            odds[:, 2] += 0.4 * update
    return np.minimum.accumulate(expit(odds), axis=1)
