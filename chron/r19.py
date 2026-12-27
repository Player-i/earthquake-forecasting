import numpy as np


def forecast(x):
    """Adjust weekly ETAS hazard for excess magnitude-weighted parent productivity."""
    counts = np.clip(x[['n3', 'n4', 'n5', 'n6', 'n7']].to_numpy(dtype=float), 0, 1e15)
    bins = np.column_stack((counts[:, :-1] - counts[:, 1:], counts[:, 4]))
    # Capped ETAS productivity and its mean under a b=1 Gutenberg-Richter law.
    weights = 10.0 ** (0.65 * np.arange(5))
    expected = np.dot(weights, [0.9, 0.09, 0.009, 0.0009, 0.0001])
    # Include the original parent in both hazards to damp sparse-sequence shifts.
    main = 10.0 ** (0.65 * np.clip(x.mag.to_numpy(dtype=float) - 3, 0, 6))
    ratio = (main + bins @ weights) / (main + counts[:, 0] * expected)
    # Partial adjustment since the catalog already captures some offspring.
    scale = np.sqrt(np.clip(ratio, 0.25, 4.0))
    p = np.clip(x.climbed4.to_numpy(dtype=float), 0, 1 - 1e-15)
    return -np.expm1(scale * np.log1p(-p))
