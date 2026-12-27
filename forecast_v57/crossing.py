"""Source-centered second and fourth angular harmonics. See PROTOCOL.md."""
import numpy as np

from forecast_v5.geometry import prior_neighbors, xyz


_KM = 6378.1 * np.pi / 180
_LAGS = np.arange(1, 97)
_BATCH = 2048


def _phase(x, y, r2, keep):
    """exp(2i theta) for retained offsets, zero elsewhere, including duplicates."""
    return np.divide((x + 1j*y)**2, r2, out=np.zeros_like(x, dtype=complex), where=keep)


def _axes(t, la, lo, start, min_km):
    """Freeze two orientation moments before each potential source time."""
    points = xyz(la, lo)
    stop = np.searchsorted(t, t[start:], side="left")
    neighbors = prior_neighbors(points, points[start:], stop, k=32)
    axes = np.zeros((len(t), 2), dtype=complex)
    for i in range(start, len(t), _BATCH):
        sl = slice(i, i + _BATCH)
        near = neighbors[i-start:i-start+_BATCH]
        ids = np.maximum(near, 0)
        x = _KM * (lo[ids] - lo[sl, None]) * np.cos(np.radians(la[sl, None]))
        y = _KM * (la[ids] - la[sl, None])
        r2 = x*x + y*y
        # Filter AFTER nearest-neighbor selection. No backfilling or jitter.
        keep = (near >= 0) & (r2 >= min_km**2) & (r2 <= 100.)
        z = _phase(x, y, r2, keep)
        norm = 8. + keep.sum(1)
        axes[sl, 0] = z.sum(1) / norm
        axes[sl, 1] = (z*z).sum(1) / norm
    return axes


def _mixture(m, prod, age, r2):
    """V5.4 isotropic spatial proxy, with distances in the query's local plane."""
    source = .01 * 10.**(m - 2.)
    weight = prod * (age + 1 / 1440.)**-1.1 / (2 * np.pi)

    def kernel(sigma):
        var = source + sigma**2
        return weight / var * np.exp(-.5 * r2 / var)

    return .6 * kernel(.25) + .3 * kernel(1.5) + .1 * kernel(5.)


def _batch(catalog, query, stops, axes, prod, min_km):
    t, la, lo, m = catalog
    qt, qla, qlo = query
    ids = stops[:, None] - _LAGS
    seen = ids >= 0
    ids[~seen] = 0  # padded positions always have zero weight
    age = np.where(seen, qt[:, None] - t[ids], 0.)
    dlon = _KM * (qlo[:, None] - lo[ids])
    y = _KM * (qla[:, None] - la[ids])
    qx = dlon * np.cos(np.radians(qla[:, None]))
    w = _mixture(m[ids], prod[ids] * seen, age, qx*qx + y*y)
    # Use the source's local plane for both bearings. Short offsets have
    # zero directional contribution but retain their isotropic proxy mass.
    x = dlon * np.cos(np.radians(la[ids]))
    r2 = x*x + y*y
    z = _phase(x, y, r2, seen & (r2 >= min_km**2)).conj()
    share = w / (w.sum(1, keepdims=True) + 1e-24) * (r2 / (r2 + .2**2))
    a2 = (share * (axes[ids, 0] * z).real).sum(1)
    a4 = (share * (axes[ids, 1] * z*z).real).sum(1)
    return a2, a4


def tilt(base, frame, min_km=.2):
    """Return (A2, A4) arrays in query order, using only strictly earlier events.

    Apply the same minimum distance to both historical and query bearings.
    These are signed angular terms for a linear intensity multiplier.
    """
    if not np.isfinite(min_km) or not 0. < min_km <= 10.:
        raise ValueError("Expected a minimum distance in (0, 10] km")
    catalog = tuple(np.asarray(x, dtype=float) for x in (base.t, base.la, base.lo, base.m))
    query = tuple(frame[c].to_numpy(dtype=float) for c in ("t", "la", "lo"))
    t, la, lo, m = catalog
    if t.ndim != 1 or any(x.shape != t.shape for x in catalog) or (np.diff(t) < 0).any():
        raise ValueError("Expected a sorted catalog with matching one-dimensional arrays")
    if not np.isfinite(base.mc) or not all(np.isfinite(x).all() for x in catalog + query):
        raise ValueError("Non-finite input")
    stops = np.searchsorted(t, query[0], side="left")
    a2, a4 = np.zeros((2, len(frame)))
    rows = np.flatnonzero(stops >= 2)
    if len(rows):
        # Only construct axes for the range of sources that can enter a query.
        first = max(0, int(stops[rows].min()) - len(_LAGS))
        end = int(stops.max())
        axes = _axes(t[:end], la[:end], lo[:end], first, min_km)
        prod = 10.**(.8 * np.clip(m[:end] - base.mc, 0., 5.))
        for i in range(0, len(rows), _BATCH):
            s = rows[i:i + _BATCH]
            a2[s], a4[s] = _batch(catalog, tuple(x[s] for x in query),
                                  stops[s], axes, prod, min_km)
    return a2, a4
