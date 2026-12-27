"""Postprocess the supplied forecast with shallow trees on log-odds errors.

Model P(M4) and the conditional chances of advancing one magnitude level.
Pooling both advances lets scarce M6 reports borrow information from M5.
"""

import numpy as np
from scipy.special import expit, logit
from sklearn.ensemble import HistGradientBoostingClassifier


def _columns(frame):
    return {k: frame[k].to_numpy(dtype=float) for k in frame.columns}


def _reporting(train, data):
    """Smooth the regional fraction of observed M3s reaching M4.

    Cap the influence of large sequences and average offset grids so that
    neither a single swarm nor a cell boundary determines the estimate.
    """
    total = np.minimum(train["n3"], 15.)
    large = total * train["n4"] / np.maximum(train["n3"], 1.)
    background = (large.sum() + 2.) / (total.sum() + 15.)

    def cell(x, shift):
        i = np.floor((np.nan_to_num(x["lat"]) + 90.) / 6. + shift)
        j = np.floor(np.nan_to_num(x["lon"]) / 6. + shift) % 60
        return (60 * i.clip(0, 30) + j).astype(int)

    result = 0.
    for shift in (0., .5):
        idx = cell(train, shift)
        a = np.bincount(idx, weights=large, minlength=31 * 60)
        b = np.bincount(idx, weights=total, minlength=31 * 60)
        result += .5 * ((a + 45. * background) / (b + 45.))[cell(data, shift)]
    return result


def _features(x, regional):
    n3, n4 = x["n3"], x["n4"]
    mag, age, start, lag = x["mag"], x["age"], x["start"], x["lag"]
    lon, lat = np.radians(x["lon"]), np.radians(x["lat"])
    # Integrated Omori exposure for the forecast and the most recent window.
    exposure = np.log1p(age / .05)
    ahead = np.log1p(7. / (start + .05)) / exposure
    share = 1. - np.log1p(np.maximum(age - lag, 0.) / .05) / exposure
    recent = x["inc3"]
    features = [
        mag, x["depth"], x["radius"], x["lat"], x["lon"],
        np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), regional,
        n3, n4, x["n5"], x["n6"], x["p4"],
        (n4 + .5) / (n3 + 2.), np.log10(n3) - mag,
        (n4 + 5. * regional) / (n3 + 5.),
        age, lag, start - age, ahead, n3 * ahead,
        recent, x["inc4"], x["inc5"],
        (recent + .35) / (.35 + n3 * share),
        (x["inc4"] + .2) / (.2 + n4 * share),
        (recent + .25) / (lag + .5) * (age + .05) / (start + 3.5),
    ]
    if "recent" in x:
        largest = x["maxmag"]
        features.extend([
            x["recent"], x["last6"], x["last"], x["d1"], x["d1_4"],
            x["recent"] / n3, largest, x["avgmag"], x["energy"],
            x["radial"], x["outer"], x["energy"] / n3,
        ])
    else:
        largest = 3. + sum(x["n" + str(k)] > 0 for k in range(4, 8))
    peak = np.maximum(mag, largest)
    features.extend([peak, largest - mag])
    return np.column_stack(features), peak


def _advance(x, features, peak, k, rows):
    """Features and baseline conditional probability at one threshold."""
    m = x["mag"][rows]
    p = x["p" + str(k)][rows]
    prev = x["p" + str(k - 1)][rows]
    q = p / np.maximum(prev, 1e-12)
    threshold = np.full(len(m), float(k))
    design = np.column_stack([
        features[rows], threshold, m - k, peak[rows] - k,
        (peak[rows] >= k - .05), x["n" + str(k)][rows],
        x["n" + str(k - 1)][rows], prev, q,
    ])
    return design, q


def _correct(train, y, prior, test, base, tail=False):
    """Fit an additive logit correction without estimating the prior anew.

    Weight positives by 1-p and negatives by p. Conditional on the features,
    the weighted class odds are then the true odds divided by the prior odds.
    """
    prior = np.clip(prior, 1e-7, 1. - 1e-7)
    base = np.clip(base, 1e-7, 1. - 1e-7)
    w = np.where(y, 1. - prior, prior)
    pos, neg = w[y].sum(), w[~y].sum()
    smooth = 4. if tail else 2.
    shift = np.log((pos + smooth) / (neg + smooth))
    if min(pos, neg) >= 5.:
        tree = HistGradientBoostingClassifier(
            loss="log_loss", max_bins=48, max_depth=2 if tail else 3,
            max_leaf_nodes=4 if tail else 7, min_samples_leaf=65,
            l2_regularization=5. if tail else 3.,
            learning_rate=.085, max_iter=42 if tail else 62,
            early_stopping=False, random_state=404,
        )
        tree.fit(train, y, sample_weight=w)
        deviation = tree.decision_function(test) - np.log(pos / neg)
        shift = shift + deviation * (min(pos, neg) / (min(pos, neg) + 15.))
    return expit(logit(base) + shift)


def predict(train, y, test):
    if len(test) == 0:
        return np.empty((0, 3), dtype=float)
    a, b = _columns(train), _columns(test)
    y = np.asarray(y, dtype=float)
    X, peak = _features(a, _reporting(a, a))
    Z, test_peak = _features(b, _reporting(a, b))
    p4 = _correct(X, y >= 3.95, a["p4"], Z, b["p4"])

    # Train each transition only on weeks known to reach the lower level.
    designs, priors, labels, queries, bases = [], [], [], [], []
    for k in (5, 6):
        rows = y >= (k - 1) - .05
        design, prior = _advance(a, X, peak, k, rows)
        query, base = _advance(b, Z, test_peak, k, slice(None))
        designs.append(design)
        priors.append(prior)
        labels.append(y[rows] >= k - .05)
        queries.append(query)
        bases.append(base)
    conditional = _correct(
        np.vstack(designs), np.concatenate(labels), np.concatenate(priors),
        np.vstack(queries), np.concatenate(bases), tail=True,
    )
    q5, q6 = np.split(conditional, 2)
    p5 = p4 * q5
    return np.clip(np.column_stack([p4, p5, p5 * q6]), 1e-12, 1. - 1e-12)
