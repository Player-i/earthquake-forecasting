import numpy as np


def forecast(x):
    """Blend learned ETAS with a Båth-law prior updated by observed M3+ counts."""
    # For b=1, the Gumbel mean maximum exceeds its location by 0.25.
    # Set the mean to Mmain - 1.2, then infer lifetime M4+ productivity.
    mag = np.asarray(x.mag, dtype=float)
    mean4 = 10.0 ** np.clip(mag - 1.2 - 0.25 - 4.0, -12, 12)

    # Normalized Omori decay with p=1.1 and a 0.01 day offset.
    age = np.maximum(np.asarray(x.age, dtype=float), 0.0)
    start = np.maximum(np.asarray(x.start, dtype=float), age)
    elapsed = -np.expm1(-0.1 * (np.log(age + 0.01) - np.log(0.01)))
    survival = np.exp(-0.1 * (np.log(start + 0.01) - np.log(0.01)))
    week = survival * -np.expm1(-0.1 * np.log1p(7.0 / (start + 0.01)))

    # Exponential productivity prior, with ten M3+ events per M4+ event.
    shape = 1.0 + np.asarray(x.n3, dtype=float)
    rate = 1.0 / mean4 + 10.0 * elapsed
    bath = -np.expm1(-shape * np.log1p(week / rate))
    learned = np.clip(np.asarray(x.climbed4, dtype=float), 0.0, 1.0)
    return np.clip(0.8 * learned + 0.2 * bath, 1e-9, 1.0 - 1e-9)
