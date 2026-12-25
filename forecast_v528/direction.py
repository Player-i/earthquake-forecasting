"""Causal, zero-integral angular perturbation of the SCEDC ETAS trigger.

Every modified ring is entirely inside the region. The kernel, taper and
spherical area Jacobian are constant on a ring, while cos(2a) and sin(2a)
integrate to zero. Thus the regional compensator is unchanged for all times.
"""
import numpy as np
from scipy.spatial import cKDTree

RE = 6378.1  # km, as in npp.Base
LIMIT = 20.0
STEP = 0.001


def _xyz(lat, lon):
    p, l = np.radians(lat), np.radians(lon)
    return np.column_stack((np.cos(p)*np.cos(l), np.cos(p)*np.sin(l), np.sin(p)))


def _chord(km):
    return 2*np.sin(km/(2*RE))


def _radius(lat, lon):
    """Bound distance to each parallel and each complete meridian great circle."""
    a = np.minimum(lat-32., 37.-lat)
    b = np.minimum(lon+122., -114.-lon)
    m = np.arcsin(np.cos(np.radians(lat))*np.sin(np.radians(b)))
    return np.clip(RE*np.minimum(np.radians(a), m), 0., LIMIT)


def _polar(p, l, q, u):
    """Radians in, great-circle km² and unit double bearings from east out."""
    east = np.cos(q)*np.sin(u-l)
    north = np.sin(q-p) + 2*np.sin(p)*np.cos(q)*np.sin((u-l)/2)**2
    # All pairs lie well inside a hemisphere.
    s = east**2 + north**2
    r2 = (RE*np.arcsin(np.sqrt(s)))**2
    d = np.where(s > 0, s, 1.)
    return r2, (east**2-north**2)/d, 2*east*north/d


def _axes(base, history):
    """Nearest 16 prior, noncoincident reports. Break equal distances by t, lat, lon."""
    ht, ha, ho = (history[k].to_numpy(dtype=float) for k in ('t', 'la', 'lo'))
    if np.any(np.diff(ht) < 0):
        raise ValueError("history must be sorted by availability")
    axes = np.zeros((len(base.t), 2))
    if not len(ht):
        return axes
    xyz = _xyz(ha, ho)
    parents = _xyz(base.la, base.lo)
    # Limit the tree to a time prefix for early parents. Future entries within
    # the block are filtered out *before* ranking. Expand until the 16th valid
    # distance is strictly inside the queried set or all neighbors are known.
    for start in range(0, len(parents), 4096):
        todo = np.arange(start, min(start+4096, len(parents)))
        end = np.searchsorted(ht, base.t[todo].max(), side='left')
        if not end:
            continue
        tree = cKDTree(xyz[:end])
        k = min(32, end)
        while len(todo):
            unresolved = []
            for ids in np.array_split(todo, 1 + len(todo)*k//500000):
                d, j = tree.query(parents[ids], k=k, distance_upper_bound=_chord(LIMIT))
                d, j = d.reshape(len(ids), k), j.reshape(len(ids), k)
                j = np.minimum(j, end-1)
                good = np.isfinite(d) & (d > 0) & (ht[j] < base.t[ids, None])
                if k < end:
                    more = np.isfinite(d[:, -1]) & ((good & (d < d[:, -1:])).sum(1) < 16)
                    unresolved.append(ids[more])
                    good[more] = False
                row, col = np.nonzero(good)
                h = j[row, col]
                rank = np.lexsort((ho[h], ha[h], ht[h], d[row, col], row))
                row, h = row[rank], h[rank]
                counts = np.bincount(row, minlength=len(ids))
                keep = np.arange(len(row)) - (np.cumsum(counts)-counts)[row] < 16
                row, h = row[keep], h[keep]
                i = ids[row]
                _, c, s = _polar(np.radians(base.la[i]), np.radians(base.lo[i]),
                                 np.radians(ha[h]), np.radians(ho[h]))
                for axis, values in enumerate((c, s)):
                    axes[ids, axis] = np.bincount(row, weights=values, minlength=len(ids)) / (
                        np.minimum(counts, 16)+4)
            if k == end:
                break
            todo = np.concatenate(unresolved)
            k = min(k*2, end)
    return axes


def _nodes(la, lo, order):
    """Gauss-Legendre nodes in radians, weights in spherical km², one row per cell."""
    x, w = np.polynomial.legendre.leggauss(order)

    def bounds(v, low, high):
        a = np.radians(np.maximum(low, v-STEP/2))
        b = np.radians(np.minimum(high, v+STEP/2))
        if np.any(a >= b):
            raise ValueError("empty SCEDC reporting cell")
        return (a+b)[:, None]/2, (b-a)[:, None]/2

    p, dp = bounds(la, 32., 37.)
    l, dl = bounds(lo, -122., -114.)
    q = p + dp*np.repeat(x, order)
    u = l + dl*np.tile(x, order)
    return q, u, (RE**2*dp*dl)*np.cos(q)*np.outer(w, w).ravel()


def correction(base, t, la, lo, history, order):
    """Signed trigger mass per day in each cell, before external coefficients.

    base.t and history.t must both be availability times in the query epoch.
    The caller has already offset c and productivity for delayed sources.
    Subtract this result instead of adding it for the 90-degree control.
    """
    t, la, lo = (np.asarray(v, float) for v in (t, la, lo))
    q, u, w = _nodes(la, lo, order)
    out = np.zeros(len(t))
    if not len(t) or not len(base.t):
        return out
    axes = _axes(base, history)
    radius = _radius(base.la, base.lo)
    p, l = np.radians(base.la), np.radians(base.lo)
    sources = cKDTree(_xyz(base.la, base.lo))
    targets = _xyz(la, lo)
    # A full degree diagonal bound also covers cells clipped at the border.
    margin = RE*np.radians(STEP)*np.sqrt(2.)
    for start in range(0, len(t), 64):
        pairs = cKDTree(targets[start:start+64]).sparse_distance_matrix(
            sources, _chord(LIMIT+margin), output_type='ndarray')
        i, j = pairs['i']+start, pairs['j']
        keep = ((t[i] > base.t[j]) & (radius[j] > 0) &
                (pairs['v'] <= _chord(radius[j]+margin)))
        i, j = i[keep], j[keep]
        for offset in range(0, len(i), 16384):
            a, b = i[offset:offset+16384], j[offset:offset+16384]
            dt = t[a]-base.t[b]
            amp = np.exp(base.lnA[b] - dt/base.tau - (1+base.omega)*np.log(dt+base.c))
            r2, c, s = _polar(p[b, None], l[b, None], q[a], u[a])
            taper = np.maximum(0., 1-r2/radius[b, None]**2)**2 * r2/(r2+.2**2)
            delta = .75*taper*(axes[b, 0, None]*c + axes[b, 1, None]*s)
            mass = (w[a]*delta*(r2+base.D[b, None])**(-1-base.rho)).sum(axis=1)
            out += np.bincount(a, weights=mass*amp, minlength=len(t))
    return out
