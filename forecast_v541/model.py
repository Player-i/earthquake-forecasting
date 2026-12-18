"""Average models with and without a persistent rate using pre-cutoff evidence."""
import math

from forecast_v538.model import posterior
from forecast_v540.model import forecast as controls


def inclusion(times, d):
    """Posterior probability of a nonzero background under equal prior odds."""
    # The j=0 term of the two-rate marginal likelihood is the one-rate
    # likelihood times the probability of zero background reports.
    zero_assignment = posterior(times, d)[0]
    zero_background = math.exp(-.1 * math.log1p(d/35.))
    return zero_background / (zero_background + zero_assignment)


def forecast(times, n4, d, s, mc):
    """A single mixture weight for both magnitude thresholds."""
    arms = controls(times, n4, d, s, mc)
    arms["pulse"] = arms.pop("candidate")
    weight = inclusion(times, d)
    arms["candidate"] = (1-weight)*arms["nested"] + weight*arms["persistent"]
    return arms
