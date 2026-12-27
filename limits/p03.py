"""Discount activity changes confined to the least complete magnitudes."""
import math
import numpy as np


def predict(history, ctx):
    total, high = ctx["small365"], ctx["high365"]
    recent, strong = ctx["small30"], ctx["high30"]
    # Use the upper band as a control for changes in detection near the cut.
    # The control itself is noisy, particularly during a new sequence.
    share = (high - strong + 8.) / (total - recent + 25.)
    excess = math.log((recent * share + 10.) / (strong + 10.))
    change = (0.6 * math.tanh(excess)
              + 0.4 * math.tanh(ctx["shift"] / max(share, 0.24)))
    incomplete = min(1., max(0., (ctx["mode"] - ctx["cut"] - 0.1) / 0.5))
    incomplete *= total / (total + 120.)
    activity = math.tanh(math.log((strong + 6.) /
                                  ((high - strong) * 30. / 335. + 6.)))

    # Discount old scores and limit the leverage of any one aftershock burst.
    n, v, e = history["n"], history["v"], history["e"]
    w = np.exp(-np.cumsum(history["days"][::-1])[::-1] / 540.)
    w /= 1. + (n + v + e) / 240.
    advantage = np.dot(w, np.clip(history["dv"], -5., 5.))
    eta = (0.23 + 0.12 * activity) * (1. - 0.55 * abs(change))
    eta *= 1. - 0.30 * incomplete
    eta *= math.exp(-0.95 * math.tanh(advantage / 10.))

    forecast = (1. - eta) * v + eta * e
    calibration = math.log((30. + np.dot(w, n)) /
                           (30. + np.dot(w, forecast)))
    # Correct only part of a reporting shift. Near the target magnitude
    # the observed target count may itself move with detection efficiency.
    gap = min(1., max(0., (ctx["target"] - ctx["cut"]) / 0.8))
    bias = (0.06 - 0.22 * gap) * change
    scale = math.exp(0.25 * math.tanh(calibration / 0.42) + bias)
    return scale * (1. - eta), scale * eta
