import numpy as np


def forecast(x):
    """Adjust weekly M4+ hazard for aftershock spreading beyond the forecast circle."""
    radius = np.maximum(x.radius.to_numpy(dtype=float), 1e-6)
    age = np.maximum(x.age.to_numpy(dtype=float), 0.0)
    start = np.maximum(x.start.to_numpy(dtype=float), age)
    p = np.clip(x.climbed4.to_numpy(dtype=float), 0.0, 1.0 - 1e-15)

    # Half a rupture length at one day, with slow aftershock diffusion.
    scale = 0.5 * 10.0 ** (0.5 * np.clip(x.mag.to_numpy(dtype=float), 0, 10) - 1.8)
    # Median times under Omori decay with a 0.05-day offset.
    past = np.sqrt(0.05 * (age + 0.05))
    future = np.sqrt(start + 0.05) * np.sqrt(start + 7.05)
    a = scale * past ** 0.15
    b = scale * future ** 0.15

    # Ratio of enclosed masses for a planar kernel proportional to (r²+a²)^(-3/2).
    ha = np.hypot(radius, a)
    hb = np.hypot(radius, b)
    retention = (ha / hb) * ((ha + a) / (hb + b))
    return -np.expm1(retention * np.log1p(-p))
