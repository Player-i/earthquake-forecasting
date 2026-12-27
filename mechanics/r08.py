"""Smooth residual log odds among physically similar sequences.

At comparable initial risk, size, depth and early activity, sequences with
similar faulting, strain or prior stress may share a bias in the frozen
forecast. Each mechanical comparison adds weight only when observed on both
sides. A ridge penalty and a bounded step keep the forecast near its offset.
"""

import numpy as np
from scipy.special import expit, logit
from scipy.spatial.distance import cdist


def _features(frame):
    def col(name):
        return frame[name].to_numpy(dtype=float)

    activity = np.column_stack((
        logit(col("p")) / 1.3,
        col("mag") / 0.8,
        np.log1p(np.maximum(col("depth"), 0) / 5),
        np.log1p(col("radius") / 10) / 0.9,
        np.log1p(col("n3")) / 1.7,
        np.log1p(col("n4")) / 1.2,
    ))
    fault = np.column_stack((
        col("fm_thrust") / 0.45,
        col("fm_normal") / 0.45,
        col("fm_strike") / 0.45,
        col("fm_coherence") / 0.4,
    ))
    strain = np.column_stack((
        np.arcsinh(col("gps_shear") / 20) / 1.2,
        np.arcsinh(col("gps_dilation") / 15) / 1.2,
    ))
    stress = np.column_stack((
        np.arcsinh(col("stress_signed") / 10) / 1.5,
        np.log1p(col("stress_abs") / 10) / 1.5,
        col("stress_positive") / 0.45,
    ))
    fault_quality = col("fm_ok") / np.hypot(1, col("fm_dist") / 150)
    strain_quality = col("gps_ok") / (
        np.hypot(1, col("gps_distance") / 150)
        * np.hypot(1, col("gps_misfit") / 5)
    )
    views = (
        (fault, fault_quality),
        (strain, strain_quality),
        (stress, (col("stress_count") > 0).astype(float)),
    )
    return activity, views


def _similarity(query, reference):
    kernel = cdist(query, reference, metric="sqeuclidean")
    kernel *= -0.5
    return np.exp(kernel, out=kernel)


def predict(train, y, test):
    reference, train_views = _features(train)
    query, test_views = _features(test)
    p = train["p"].to_numpy(dtype=float)
    residual = np.asarray(y, dtype=float) - p
    information = p * (1 - p)
    offset = logit(test["p"].to_numpy(dtype=float))
    result = np.empty(len(test), dtype=float)

    # Bound pairwise storage even for large prediction batches.
    for start in range(0, len(test), 128):
        rows = slice(start, start + 128)
        weights = _similarity(query[rows], reference)
        agreement = np.full_like(weights, 0.25)
        for (ref, rq), (trial, tq) in zip(train_views, test_views):
            kernel = _similarity(trial[rows], ref)
            kernel *= rq
            kernel *= 0.25 * tq[rows, None]
            agreement += kernel
        weights *= agreement

        # One penalized Newton step for a local intercept at the frozen odds.
        score = np.sum(weights * residual, axis=1)
        curvature = np.sum(weights * information, axis=1)
        step = score / (18.0 + curvature)
        result[rows] = expit(offset[rows] + 0.30 * np.tanh(step / 0.60))
    return result
