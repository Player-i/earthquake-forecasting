"""Discounted paired scores with a training-size prior and rate shrinkage."""

import numpy as np


def predict(history, ctx):
    n = history["n"]
    # Prior odds rise with the precision of the fitted V3 model.
    odds = 1.25 + 8.0 * ctx["past"] / (ctx["past"] + 400.0)
    if not n.size:
        return odds / (1.0 + odds), 1.0 / (1.0 + odds)

    days = history["days"]
    age = np.cumsum(days[::-1])[::-1] - days
    # Phase in the newest block to damp reactions to ongoing sequences.
    weight = np.exp(-age / 720.0) * (1.0 - 0.5 * np.exp(-age / 30.0))
    v, e = history["v"], history["e"]
    noise = np.sqrt(1.0 + 0.5 * (n + 0.5 * (v + e)))
    evidence = np.dot(weight, np.tanh(history["dv"] / (2.0 * noise)))
    share = 1.0 / (1.0 + np.exp(-np.log(odds) - np.clip(evidence, -4, 4)))

    expected = share * v + (1.0 - share) * e
    # Limit leverage of swarms and shrink the count ratio toward one.
    precision = weight / (1.0 + 0.1 * (n + expected))
    scale = (24.0 + np.dot(precision, n)) / (24.0 + np.dot(precision, expected))
    scale = float(np.clip(scale, 0.75, 1.3))
    return float(scale * share), float(scale * (1.0 - share))
