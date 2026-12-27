"""Gaussian masses for the 0.001-degree SCEDC reporting grid."""
import numpy as np
from scipy.special import ndtr


LOW = np.array([32., -122.])
HIGH = np.array([37., -114.])
SIZE = ((HIGH - LOW) * 1000).astype(int)
KM = np.deg2rad(.001) * 6371 * np.array([1., np.cos(np.deg2rad(34.5))])


def _coords(frame):
    return frame[["lat", "lon"]].to_numpy(dtype=float, na_value=np.nan)


def _inside(x):
    return ((x >= LOW) & (x < HIGH)).all(axis=1)


def inside(frame):
    """Mask in input order, excluding missing coordinates and upper edges."""
    return _inside(_coords(frame))


def _axis(source, target, size, km, sigma):
    """Integrate along one axis, measuring distances in units of grid cells."""
    scale = km / sigma
    # The first and last *centers* are 0 and size - 1.
    total = ndtr((size - .5 - source) * scale) - ndtr((-.5 - source) * scale)
    # Reflect to the lower tail to avoid subtracting two values near one.
    d = np.abs(target[:, None] - source)
    return (ndtr((.5 - d) * scale) - ndtr((-.5 - d) * scale)) / total


def mass(sources, targets, sigma):
    """One row per target, one column per source, with widths in km.

    Condition each Gaussian on the full box of reporting cells. Repeated
    targets get repeated rows. The observed cells alone need not sum to one.
    """
    sigma = np.asarray(sigma, dtype=float)
    if sigma.shape != (len(sources),) or not np.isfinite(sigma).all() or (sigma <= 0).any():
        raise ValueError("Expected one positive finite width per source")
    src, dst = _coords(sources), _coords(targets)
    if not _inside(src).all() or not _inside(dst).all():
        raise ValueError("Unknown or out-of-box coordinates")
    src = src * 1000 - LOW * 1000
    dst = np.floor(dst * 1000 + .5) - LOW * 1000
    if (dst >= SIZE).any():
        raise ValueError("Target cell center outside the reporting grid")
    result = _axis(src[:, 0], dst[:, 0], SIZE[0], KM[0], sigma)
    result *= _axis(src[:, 1], dst[:, 1], SIZE[1], KM[1], sigma)
    return result


def background(sources, targets):
    """Fixed 2017 M>=2 mixture, with 5% uniform mass over all 40M cells."""
    mag = sources.mag.to_numpy(dtype=float, na_value=np.nan)
    selected = sources.loc[inside(sources) & np.isfinite(mag) & (mag >= 2.)]
    if selected.empty:
        raise ValueError("No eligible background events")
    result = np.full(len(targets), .05 / SIZE.prod())
    batch = max(1, 500_000 // len(selected))
    for start in range(0, len(targets), batch):
        block = slice(start, start + batch)
        for width, weight in ((4., .70), (25., .30)):
            p = mass(selected, targets.iloc[block], np.full(len(selected), width))
            result[block] += .95 * weight * p.mean(axis=1)
    return result
