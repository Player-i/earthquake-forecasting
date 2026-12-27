import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit


def predict(train, y, test):
    """Adjust incumbent odds using credibility-weighted M4+ versus M3-only counts."""
    def counts(x):
        def clean(key):
            return np.clip(np.nan_to_num(np.asarray(x[key], float), nan=0.), 0., 1e12)
        large = clean("n4")
        return large, np.maximum(clean("n3") - large, 0.)

    # Shrink the portfolio reporting ratio toward Gutenberg-Richter b=1.
    large, small = counts(train)
    ratio = (small.sum() + 9.) / (large.sum() + 1.)

    def features(x):
        large, small = counts(x)
        proxy = small / ratio
        # Give the small-event proxy at most one equivalent M4+ count
        # of precision, since local reporting error persists at high volume.
        exposure = ratio / (1. + small)
        pooled = (large + exposure * proxy) / (1. + exposure)
        # One pseudo-claim protects against zero and sparse histories.
        adjustment = np.log1p(pooled) - np.log1p(proxy)
        p = np.nan_to_num(np.asarray(x["p"], float), nan=0.5)
        return logit(np.clip(p, 1e-6, 1. - 1e-6)), np.column_stack(
            (np.ones_like(p), adjustment)
        )

    offset, design = features(train)
    precision = np.array([100., 16.])  # prior standard deviations 0.10, 0.25

    def objective(beta):
        z = offset + design @ beta
        loss = np.sum(np.logaddexp(0., (1. - 2. * y) * z))
        penalty = precision * beta
        return loss + 0.5 * beta @ penalty, design.T @ (expit(z) - y) + penalty

    fit = minimize(objective, np.zeros(2), jac=True, method="L-BFGS-B",
                   bounds=[(None, None), (0., 1.)])
    beta = fit.x if fit.success and np.isfinite(fit.x).all() else np.zeros(2)
    offset, design = features(test)
    return np.clip(expit(offset + design @ beta), 1e-6, 1. - 1e-6)
