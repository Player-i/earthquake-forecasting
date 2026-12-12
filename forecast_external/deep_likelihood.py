"""Regional full log likelihood for Deep-STPP, including both window edges.

Each forecast between events is a sum of diagonal Gaussian densities times
exponential time kernels. Transform the cell corners to the model's coordinates
and integrate there. No density Jacobian remains after this change of variables.
"""
import numpy as np
from scipy.special import log_ndtr, logsumexp


def rectangle_logmass(lo, hi, means, precision):
    """Log probability in each rectangular cell, without subtracting near-one CDFs."""
    a = (np.asarray(lo) - means) * np.sqrt(precision)
    b = (np.asarray(hi) - means) * np.sqrt(precision)
    if np.any(b <= a):
        raise ValueError('Empty rectangle or nonpositive precision')
    # Use the negative tail when both endpoints lie above the mean.
    swap = a > 0
    lower = log_ndtr(np.where(swap, -b, a))
    upper = log_ndtr(np.where(swap, -a, b))
    x = upper + np.log(-np.expm1(lower-upper))
    if not np.all(np.isfinite(x)):
        raise ValueError('Unresolved Gaussian tail')
    return x.sum(-1)


def integral(decay, duration):
    """Integral of exp(-decay * t) from 0 to duration, including zero decay."""
    x = decay * duration
    factor = np.divide(-np.expm1(-x), x, out=np.ones_like(x, dtype=float), where=x != 0.)
    return duration * factor


def block_scores(t, edges, cells, step, bounds, origin, scale,
                 age, weight, decay, means, precision):
    """Return counts, summed log cell rates and regional exposure for each block.

    t contains the last earlier report followed by all assessment times.
    Each row of the kernel arrays uses the history ending with that row's
    report. Row i thus predicts report i+1. The last row predicts the tail.
    """
    t, edges, cells, bounds, scale, origin = map(np.asarray, (t, edges, cells, bounds, scale, origin))
    if (not len(t) or len(edges) < 2 or np.any(np.diff(t) <= 0)
            or np.any(np.diff(edges) <= 0) or t[0] >= edges[0] or t[-1] >= edges[-1]
            or (len(t)>1 and t[1]<edges[0]) or cells.shape != (len(t)-1, 2)):
        raise ValueError('History or target times do not match the evaluation window')
    if (origin.shape != (3,) or origin[2] != 0 or scale.shape != (3,) or np.any(scale <= 0)
            or step <= 0 or bounds.shape != (2, 2) or np.any(bounds[1] <= bounds[0])):
        raise ValueError('Invalid coordinates')
    if (weight.ndim != 2 or len(weight) != len(t) or age.shape != weight.shape
            or weight.shape != decay.shape or means.shape != (*weight.shape, 2)
            or means.shape != precision.shape or np.any(weight <= 0) or np.any(precision <= 0)
            or not all(np.isfinite(x).all() for x in (t, edges, cells, bounds, origin, scale,
                                                     age, weight, decay, means, precision))):
        raise ValueError('Invalid mixture parameters')
    lo, hi = (bounds-origin[:2])/scale[:2]
    cell_lo = np.maximum(lo, (cells-step/2-origin[:2])/scale[:2])
    cell_hi = np.minimum(hi, (cells+step/2-origin[:2])/scale[:2])
    cell_mass = rectangle_logmass(cell_lo[:, None], cell_hi[:, None], means[:-1], precision[:-1])
    region = rectangle_logmass(lo, hi, means, precision)
    if np.any(cell_mass > region[:-1] + 1.e-9):
        raise ValueError('Cell outside region')

    # Per-day rate at each report. No information from that report enters
    # the history used for the weights, centers, ages or decays here.
    logw = np.log(weight) - decay*age
    x = np.diff(t)[:, None]/scale[2]
    event = logsumexp(logw[:-1]-decay[:-1]*x+cell_mass, axis=1)-np.log(scale[2])
    event_id = np.searchsorted(edges, t[1:], side='right')-1
    nblocks = len(edges)-1
    observed = np.bincount(event_id, minlength=nblocks)
    reward = np.bincount(event_id, weights=event, minlength=nblocks)

    # Partition the window into intervals on which one set of weights and
    # centers applies. dt includes the Jacobian for normalized time.
    cuts = np.union1d(t[1:], edges)
    left = cuts[:-1]
    k = np.searchsorted(t, left, side='right')-1
    lag = (left-t[k])[:, None]/scale[2]
    dt = np.diff(cuts)[:, None]/scale[2]
    components = np.exp(logw[k] - decay[k]*lag + region[k]) * integral(decay[k], dt)
    block_id = np.searchsorted(edges, left, side='right')-1
    exposure = np.bincount(block_id, weights=components.sum(1), minlength=nblocks)
    if not np.all(np.isfinite([reward, exposure])) or np.any(exposure <= 0):
        raise ValueError('Invalid event or integral scores')
    return observed, reward, exposure


def calibrated(counts, reward, mass):
    """Carry the same cumulative count adjustment into 2026 across the two-day tail."""
    n = np.r_[0, np.cumsum(counts[:-1])]
    exposure = np.r_[0., np.cumsum(mass[:-1])]
    s = np.clip((200 + n)/(200 + exposure), .6, 1.5)
    return s, reward+counts*np.log(s)-s*mass
