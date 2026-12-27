import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit


def _landmark(x):
    def col(name):
        return np.asarray(x[name], dtype=float)

    p = col("p")
    offset = logit(np.clip(np.where(np.isfinite(p), p, 0.5), 1e-6, 1 - 1e-6))
    age = col("age")
    available = (col("has_day1") == 1) & np.isfinite(age) & (age > 1)
    # Relative exposure after day one under a 1/(t + 0.05 day) decay.
    late = np.log1p((np.where(available, age, 1.) - 1.) / 1.05)
    early = np.log1p(1. / 0.05)
    q = late / (early + late)

    def change(level):
        total, first = col("n" + level), col("d1_" + level)
        valid = available & np.isfinite(total) & (first >= 0) & (first <= total)
        total = np.where(valid, total, 0.)
        first = np.where(valid, first, 0.)
        # Variance-stabilized contrast of observed and expected late counts.
        return 2 * (np.sqrt((total - first) + 0.375) - np.sqrt(total * q + 0.375))

    return offset, np.column_stack((change("3"), change("4")))


def predict(train, y, test):
    """Update incumbent log odds using post-day-one M3+ and M4+ activity changes."""
    offset, features = _landmark(train)
    target_offset, target_features = _landmark(test)

    def objective(beta):
        z = offset + features @ beta
        loss = np.logaddexp(0., (1 - 2. * y) * z).sum()
        gradient = features.T @ (expit(z) - y)
        # Independent zero-centered priors with log-odds scale 0.1.
        return loss + 50 * (beta @ beta), gradient + 100 * beta

    fit = minimize(objective, np.zeros(2), jac=True, method="L-BFGS-B")
    beta = fit.x if fit.success and np.isfinite(fit.x).all() else np.zeros(2)
    return np.clip(expit(target_offset + target_features @ beta), 1e-6, 1 - 1e-6)
