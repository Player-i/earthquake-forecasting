"""Spherical reporting cells for EarthquakeNPP polygons in (latitude, longitude).

Edges are straight in the supplied angular coordinates, as in the catalog filter.
The auxiliary mixture is a density in degrees, while ETAS is per square km.
"""
import numpy as np
import shapely
from scipy.spatial import cKDTree
from scipy.special import ndtr

from forecast_v4.npp.npp import KM_DEG, RE

HALF = .0005
NODES, WEIGHTS = np.polynomial.legendre.leggauss(48)


def area(poly):
    """Surface area in km² by integrating sin(latitude) d(longitude) along edges."""
    y, x = np.asarray(poly, float).T
    # Center the primitive to reduce cancellation for small regions.
    a = np.radians(y - y[0])
    m = (a + np.roll(a, -1)) / 2
    h = (a - np.roll(a, -1)) / 2
    ref = np.radians(y[0])
    avg = (2*np.sin(m/2)*np.cos(ref + m/2)
           + np.sin(ref + m)*(np.sinc(h/np.pi) - 1))
    return RE**2 * abs(avg @ np.radians(np.roll(x, -1) - x))


def _layout(poly, lat, lon):
    """Return clipped bounding boxes and the actual nonrectangular intersections."""
    region = shapely.Polygon(poly)
    if not region.is_valid or region.is_empty:
        raise ValueError("Invalid region")
    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    a, b, c, d = region.bounds
    bounds = np.array([np.maximum(a, lat-HALF), np.maximum(b, lon-HALF),
                       np.minimum(c, lat+HALF), np.minimum(d, lon+HALF)])
    rect = region.equals(shapely.box(a, b, c, d))
    if rect:
        return region, rect, bounds, np.empty(0, int), np.empty(0, object)
    shapely.prepare(region)
    boxes = shapely.box(*bounds)
    idx = np.flatnonzero(~shapely.covers(region, boxes))
    parts = shapely.intersection(region, boxes[idx])
    return region, rect, bounds, idx, parts


def _nodes(poly, lat, lon):
    """Return cell indices, quadrature locations and weights in km²."""
    _, _, (a, b, c, d), idx, parts = _layout(poly, lat, lon)
    full = (a < c) & (b < d)
    full[idx] = False
    # Tensor 2 x 2 Gauss rule, including any clipped rectangle.
    g = np.array([-1., 1.])/np.sqrt(3.)
    dy, dx = (c-a)[full, None]/2, (d-b)[full, None]/2
    y = ((a+c)[full, None]/2 + dy*np.repeat(g, 2)).ravel()
    x = ((b+d)[full, None]/2 + dx*np.tile(g, 2)).ravel()
    w = np.repeat(dy*dx, 4)
    ids = np.repeat(np.flatnonzero(full), 4)
    if idx.size:
        # Constrained triangles also handle concavities and disconnected pieces.
        tris, owner = shapely.get_parts(shapely.constrained_delaunay_triangles(parts),
                                        return_index=True)
        vertices = shapely.get_coordinates(tris).reshape(-1, 4, 2)[:, :3]
        # Six-point, degree-four symmetric triangle rule (Dunavant).
        u, v = .445948490915965, .091576213509771
        bary = np.vstack([q + (1-3*q)*np.eye(3) for q in (u, v)])
        pts = (bary @ vertices).reshape(-1, 2)
        weights = np.repeat([.223381589678011, .109951743655322], 3)
        ids = np.r_[ids, np.repeat(idx[owner], 6)]
        y, x = np.r_[y, pts[:, 0]], np.r_[x, pts[:, 1]]
        w = np.r_[w, (shapely.area(tris)[:, None]*weights).ravel()]
    return ids, y, x, w * KM_DEG**2 * np.cos(np.radians(y))


def cells(b, t, lat, lon):
    """ETAS intensity integrated over each snapped, clipped reporting cell."""
    ids, y, x, w = _nodes(b.poly_xy, lat, lon)
    rate = b.rate(np.broadcast_to(t, (len(lat),))[ids], y, x)[0]
    return np.bincount(ids, w*rate, minlength=len(lat))


def fraction(poly, lat, lon):
    """Uniform spherical probability of each reporting cell."""
    ids, _, _, w = _nodes(poly, lat, lon)
    return np.bincount(ids, w, minlength=len(lat)) / area(poly)


def _box_mass(bounds, y, x, sy, sx):
    a, b, c, d = bounds

    def axis(lo, hi, center, sigma):
        left = np.maximum(-8, (lo-center)/sigma)
        right = np.minimum(8, (hi-center)/sigma)
        return np.maximum(0, ndtr(right)-ndtr(left))

    return axis(a, c, y, sy) * axis(b, d, x, sx)


def _polygon_mass(region, y, x, sy, sx):
    """Gaussian mass via Green's theorem on each component's ±8σ support.

    Integrate Φ(u) φ(v) dv around each clipped polygon in standardized
    coordinates. Clipping first bounds variation along even very steep edges.
    """
    support = shapely.box(y-8*sy, x-8*sx, y+8*sy, x+8*sx)
    clipped = shapely.intersection(region, support)
    parts, owner = shapely.get_parts(clipped, return_index=True)
    rings = shapely.get_exterior_ring(shapely.orient_polygons(parts))
    coords, ring = shapely.get_coordinates(rings, return_index=True)
    i = np.flatnonzero(np.diff(ring) == 0)
    src = owner[ring[i]]
    lo, hi = coords[i], coords[i+1]
    u = ((lo[:, 0]+hi[:, 0])/2-y[src])/sy[src]
    v = ((lo[:, 1]+hi[:, 1])/2-x[src])/sx[src]
    du = (hi[:, 0]-lo[:, 0])/(2*sy[src])
    dv = (hi[:, 1]-lo[:, 1])/(2*sx[src])
    out = np.zeros(len(y))
    for start in range(0, len(i), 4096):
        s = slice(start, start+4096)
        a = u[s, None] + du[s, None]*NODES
        z = v[s, None] + dv[s, None]*NODES
        val = (ndtr(a)*np.exp(-.5*z*z)) @ WEIGHTS
        np.add.at(out, src[s], dv[s]*val/np.sqrt(2*np.pi))
    return np.maximum(0, out)


def auxiliary(b, start, lat, lon):
    """Equal mixture of individually normalized auxiliary epicenter Gaussians."""
    aux = b.t < start
    y, x = b.la[aux], b.lo[aux]
    if len(y) < 6:
        return fraction(b.poly_xy, lat, lon)
    a, z = np.radians(y), np.radians(x)
    unit = np.column_stack((np.cos(a)*np.cos(z), np.cos(a)*np.sin(z), np.sin(a)))
    chord = cKDTree(unit).query(unit, k=[6])[0][:, 0]
    sy = np.maximum(2*RE*np.arcsin(np.minimum(chord/2, 1)), .5) / KM_DEG
    sx = sy/np.cos(a)
    points, inverse = np.unique(np.column_stack((lat, lon)), axis=0, return_inverse=True)
    region, rect, bounds, idx, parts = _layout(b.poly_xy, *points.T)
    if rect:
        norm = _box_mass(region.bounds, y, x, sy, sx)
    else:
        norm = _polygon_mass(region, y, x, sy, sx)
    if not np.all(norm > 0):
        raise ValueError("Auxiliary source has no support in this region")
    partial = np.full(len(points), -1, int)
    partial[idx] = np.arange(len(idx))
    tree = cKDTree(points)
    result = np.zeros(len(points))
    # Limit memory even when a broad component overlaps every target cell.
    batch = max(1, min(512, 500_000 // max(1, len(points))))
    for j in range(0, len(y), batch):
        centers = np.column_stack((y[j:j+batch], x[j:j+batch]))
        hits = tree.query_ball_point(centers, 8*sx[j:j+batch]+HALF, p=np.inf)
        src = np.repeat(np.arange(len(hits))+j, [len(v) for v in hits])
        dst = np.concatenate(hits).astype(int)
        mass = _box_mass(bounds[:, dst], y[src], x[src], sy[src], sx[src])
        edge = (partial[dst] >= 0) & (mass > 0)
        if np.any(edge):
            k = src[edge]
            mass[edge] = _polygon_mass(parts[partial[dst[edge]]], y[k], x[k], sy[k], sx[k])
        result += np.bincount(dst, mass/norm[src], minlength=len(points))
    return result[inverse] / len(y)
