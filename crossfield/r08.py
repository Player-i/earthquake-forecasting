import numpy as np
from scipy.special import expit, logit


def _scorecard(x):
    p = np.asarray(x["p"], dtype=float)
    offset = logit(np.clip(np.nan_to_num(p, nan=0.5), 1e-6, 1 - 1e-6))
    blocks = []
    # Whole magnitude classes and conventional shallow/intermediate/deep foci.
    for name, edges in (("mag", [5, 6, 7]), ("depth", [70, 300])):
        values = np.asarray(x[name], dtype=float)
        bins = np.searchsorted(edges, values, side="right")
        block = np.eye(len(edges) + 1)[bins]
        block[~np.isfinite(values)] = 0
        blocks.append(block)
    return offset, np.column_stack(blocks)


def predict(train, y, test):
    """Add shrunken magnitude and depth evidence scores to incumbent log odds."""
    base, design = _scorecard(train)
    target = np.asarray(y, dtype=float)
    scores = np.zeros(design.shape[1])
    # Independent N(0, 0.25^2) log-odds priors keep sparse classes near zero.
    precision = 16 * np.eye(scores.size)
    for _ in range(40):
        prob = expit(base + design @ scores)
        evidence = design.T @ (target - prob) - precision @ scores
        weights = prob * (1 - prob)
        info = design.T @ (weights[:, None] * design) + precision
        step = np.linalg.solve(info, evidence)
        size = np.max(np.abs(step))
        scores += step / max(1.0, 2 * size)
        if size < 1e-9:
            break

    offset, cards = _scorecard(test)
    return np.clip(expit(offset + np.sum(cards * scores, axis=1)), 1e-6, 1 - 1e-6)
