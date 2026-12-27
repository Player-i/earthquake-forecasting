import numpy as np


def forecast(x):
    """Blend ETAS with an Omori rate corrected for transient catalog incompleteness."""
    age = np.maximum(x.age.to_numpy(float), 1e-6)
    start = np.maximum(x.start.to_numpy(float), age)
    mag = x.mag.to_numpy(float)
    c = 0.03
    # Equal intervals in log(t+c) carry equal expected Omori counts.
    elapsed = np.log1p(age / c)
    t = c * np.expm1(elapsed[:, None] * ((np.arange(32) + 0.5) / 32))
    mc = np.maximum(x.mcat.to_numpy(float)[:, None],
                    mag[:, None] - 4.5 - 0.75 * np.log10(t))
    # With b=1, a complete M3 catalog samples ten times the M4 rate.
    exposure = elapsed * np.mean(10.0 ** (4 - np.maximum(mc, 3)), axis=1)
    future = np.log1p(7 / (start + c))
    prior = np.clip(x.climbed4.to_numpy(float), 1e-8, 1 - 1e-8)
    rate = -np.log1p(-prior) / future
    # Gamma-Poisson prediction with two prior events, tempered because
    # the ETAS forecast already uses the observed aftershock history.
    shape = 2 + x.n3.to_numpy(float)
    count_prob = -np.expm1(-shape * np.log1p(future / (exposure + 2 / rate)))
    return np.clip(0.7 * prior + 0.3 * count_prob, 0, 1)
