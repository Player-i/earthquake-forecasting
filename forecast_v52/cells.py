"""Regional likelihoods for spatially coarsened observations."""
import numpy as np
import shapely

from forecast_v5.learner import npp
from .queries import resolution, snap


def nodes(poly, lat, lon, step, order):
    """Quadrature points in the (latitude, longitude) polygon with weights in km²."""
    x, w = np.polynomial.legendre.leggauss(order)
    x, w = (x + 1) / 2, w / 2
    u, v = np.repeat(x, order), np.tile(x, order)
    weight = np.outer(w, w).ravel()
    h = step / 2
    boxes = shapely.box(lat - h, lon - h, lat + h, lon + h)
    full = shapely.covers(poly, boxes)
    i = np.flatnonzero(full)
    parts = [(np.repeat(i, len(u)), (lat[i, None] + step * (u - .5)).ravel(),
              (lon[i, None] + step * (v - .5)).ravel(), np.tile(weight * step**2, len(i)))]
    for j in np.flatnonzero(~full):
        piece = poly.intersection(boxes[j])
        if piece.area <= 0:
            raise ValueError("Report assigned to a cell without regional area")
        # Triangulate only inside the clipped polygon. A square maps to a
        # triangle with Jacobian (1-u) times the parallelogram area.
        for tri in shapely.constrained_delaunay_triangles(piece).geoms:
            a, b, c = np.asarray(tri.exterior.coords)[:3]
            points = a + u[:, None] * (b-a) + ((1-u)*v)[:, None] * (c-a)
            jac = abs(np.linalg.det([b-a, c-a])) * (1-u)
            parts.append((np.full(len(u), j), *points.T, weight * jac))
    ids, la, lo, area = (np.concatenate(col) for col in zip(*parts))
    return ids, la, lo, area * npp.KM_DEG**2 * np.cos(np.radians(la)), int((~full).sum())


def mass(base, times, lat, lon, step, order, bg_order):
    """Integrate the spatial rate at each event time, holding earlier reports fixed."""
    def integrate(k, background):
        idx, la, lo, weights, clipped = nodes(base.dat["poly"], lat, lon, step, k)
        mu = base.mu_at(la, lo)
        val = mu if background else base.rate(times[idx], la, lo)[0] - mu
        return np.bincount(idx, weights=weights * val, minlength=len(times)), clipped

    triggered, clipped = integrate(order, False)
    bg, _ = integrate(bg_order, True)
    value = triggered + bg
    if not np.all(np.isfinite(value) & (value > 0)):
        raise ValueError("Nonpositive or invalid cell intensity")
    return value, clipped


def event_logs(base):
    """Check convergence before using a rule on all reports in a task."""
    d = base.dat
    ids = d["test_idx"]
    step = resolution(d["name"])
    t, la, lo = base.t[ids], snap(base.la[ids], step), snap(base.lo[ids], step)
    i = np.linspace(0, len(t) - 1, min(128, len(t)), dtype=int)
    for order in range(2, 7):
        k = order + 4
        check = (base, t[i], la[i], lo[i], step)
        low, _ = mass(*check, order, k)
        high, _ = mass(*check, order + 2, k + 2)
        error = float(np.max(np.abs(np.log(low / high))))
        if error <= .001:
            values, clipped = mass(base, t, la, lo, step, order, k)
            return np.log(values), dict(trigger_order=order, background_order=k, clipped=clipped,
                                        checked=len(i), max_log_change=error)
    raise ValueError("Cell quadrature convergence check failed")
