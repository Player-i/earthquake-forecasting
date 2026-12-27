"""Pool two rate-calibrated forecasts using the consistency of their past scores."""

import math

import numpy as np


def predict(history, ctx):
    # A small training catalog leaves more uncertainty about V3's fitted shape.
    past = max(0.0, ctx["past"])
    prior_v = 0.28 + 0.46 * past / (past + 100.0)

    # Treat each model's unknown multiplier as Gamma distributed, centered at
    # one. Keep some prior weight even in catalogs with many events per month.
    strength = 24.0 + 5.0 * max(0.0, ctx["rate"])
    shape = bv = be = strength
    scores = []
    for n, v, e, dv in zip(history["n"], history["v"], history["e"], history["dv"]):
        # Integrating the multiplier changes the original score difference.
        # The Gamma terms that depend only on observed counts cancel.
        adjusted = (dv + (v - e) + n * math.log(be / bv)
                    + (shape + n) * (math.log1p(e / be) - math.log1p(v / bv)))
        scores.append(adjusted)
        shape += n
        bv += v
        be += e

    # Group neighboring blocks so one aftershock sequence is less likely
    # to look like many independent wins. One exceptional quarter alone
    # can shift the log odds by at most one, regardless of its raw score.
    signal = 0.0
    if scores:
        quarterly = np.add.reduceat(scores, np.arange(0, len(scores), 3))
        evidence = 5.0 * np.arcsinh(quarterly / 5.0)
        signal = float(evidence.sum()) / math.sqrt(4.0 + float(evidence @ evidence))

    log_odds = math.log(prior_v / (1.0 - prior_v)) + 2.7 * math.tanh(signal / 2.7)
    weight = 1.0 / (1.0 + math.exp(-log_odds))
    rate_v = min(1.45, max(0.62, shape / bv))
    rate_e = min(1.45, max(0.62, shape / be))
    return weight * rate_v, (1.0 - weight) * rate_e
