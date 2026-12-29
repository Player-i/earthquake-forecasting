"""Fixed-issuance, mass-matched elliptical ETAS-like triggering (synthetic prototype).

All coordinates and reporting rectangles are native *Cartesian kilometre*
coordinates with disjoint interiors; no latitude/longitude reinterpretation.
Origin and availability are continuous days in the same declared clock.
Caller owns canonical event identity, historical immutable event versions,
the projection, reporting cells, target magnitude population, archive
provenance and preassessment calibration. This module
does not read data, fit parameters, score targets, or simulate descendants.

The spatial distribution is a normalized 2D Student-t with df=2(q-1)
and scale d*M/df, where q>1, d>0 km² and det(M)=1. Integrate each
rectangle via exact conditional-t reduction and deterministic 1D adaptive
quadrature. (Conditional t formula: https://doi.org/10.1080/00031305.2016.1164756.)
A finite mask conserves each parent's isotropic expected count, so our
geometry intervention cannot win by merely changing the regional count.
"""
from bisect import bisect_left, insort
from dataclasses import dataclass
import heapq
import math

import numpy as np
from scipy.integrate import quad
from scipy.special import stdtr, stdtrit


@dataclass(frozen=True)
class Source:
    x: float
    y: float
    origin: float
    available: float
    productivity: float
    scale2: float
    event_id: str


@dataclass(frozen=True)
class Cell:
    x0: float
    x1: float
    y0: float
    y1: float

    @property
    def area(self):
        return (self.x1 - self.x0) * (self.y1 - self.y0)


RADIUS_KM = 20.0
AGE_LIMIT_DAYS = 365.0
DIST_BANDWIDTH_KM = 10.0
AGE_DECAY_DAYS = 90.0
ESS_SHRINKAGE = 8.0
MAX_AXIS_RATIO = 2.5
# Each one-dimensional mass integral must meet a checked error tolerance.
EPS_ABS = 1e-13
EPS_REL = 1e-8
MAX_ERR_REL = 1e-5
ARM_NAMES = ("isotropic", "aligned", "rotated")


def _source(s):
    values = (s.x, s.y, s.origin, s.available, s.productivity, s.scale2)
    if (not all(math.isfinite(v) for v in values)
            or s.origin > s.available or s.productivity < 0 or s.scale2 <= 0):
        raise ValueError("invalid causal source or productivity/scale")
    if not isinstance(s.event_id, str) or not s.event_id.strip():
        raise ValueError("eligible source lacks canonical event ID")
    return s


def _availability(s):
    """Validate the only source field needed to decide report eligibility."""
    if not math.isfinite(s.available):
        raise ValueError("nonfinite source availability")
    return s.available


def _unique_source(s, seen):
    """Reject repeated eligible canonical identities rather than guess revisions."""
    _source(s)
    if s.event_id in seen:
        raise ValueError("duplicate eligible canonical event ID")
    seen.add(s.event_id)
    return s


def validate_cells(cells):
    """Reject nonfinite, empty or overlapping native Cartesian rectangles."""
    cells = tuple(cells)
    if not cells:
        raise ValueError("empty reporting mask")
    for c in cells:
        if (not all(math.isfinite(v) for v in (c.x0, c.x1, c.y0, c.y1))
                or not c.x1 > c.x0 or not c.y1 > c.y0
                or not math.isfinite(c.area) or c.area <= 0):
            raise ValueError("invalid reporting cell")
    ordered = sorted(range(len(cells)), key=lambda i: (cells[i].x0, i))
    active_y = []
    expiry = []
    for i in ordered:
        c = cells[i]
        while expiry and expiry[0][0] <= c.x0:
            _, j = heapq.heappop(expiry)
            d = cells[j]
            key = (d.y0, d.y1, j)
            index = bisect_left(active_y, key)
            if index >= len(active_y) or active_y[index] != key:
                raise RuntimeError("invalid active sweep state")
            active_y.pop(index)
        key = (c.y0, c.y1, i)
        index = bisect_left(active_y, key)
        if ((index > 0 and active_y[index - 1][1] > c.y0)
                or (index < len(active_y) and active_y[index][0] < c.y1)):
            raise ValueError("overlapping reporting cell interiors")
        insort(active_y, key)
        heapq.heappush(expiry, (c.x1, i))
    return cells


def causal_shape(parent, history):
    """Area-preserving shape matrix from *earlier* available physical origins.

    Use weighted uncentered second moments of local parent-relative offsets,
    with radial/age kernel weights. Shrink the eigen-axis aspect ratio to one
    by the effective sample size and normalized eigenvalue difference.
    No tie at parent availability or parent origin enters the shape. The
    parent's shape is never revised at a later issuance.
    """
    _source(parent)
    offsets, weights = [], []
    seen = {parent.event_id}
    for s in history:
        # Strict temporal exclusions precede access to spatial values.
        if not _availability(s) < parent.available:
            continue
        if not math.isfinite(s.origin):
            raise ValueError("nonfinite prior source origin")
        if not s.origin < parent.origin:
            continue
        _unique_source(s, seen)
        age = parent.origin - s.origin
        dx, dy = s.x - parent.x, s.y - parent.y
        r = math.hypot(dx, dy)
        if not (0 < r <= RADIUS_KM and 0 < age <= AGE_LIMIT_DAYS):
            continue
        offsets.append((dx, dy))
        weights.append(math.exp(-0.5 * (r / DIST_BANDWIDTH_KM) ** 2
                                - age / AGE_DECAY_DAYS))
    if not weights:
        return np.eye(2)
    xy = np.asarray(offsets)
    w = np.asarray(weights)
    sw = math.fsum(weights)
    neff = sw ** 2 / float(np.dot(w, w))
    scatter = (xy.T * w) @ xy / sw
    value, basis = np.linalg.eigh(scatter)
    total = float(value.sum())
    if total <= 0:
        return np.eye(2)
    coherence = min(1.0, max(0.0, float(value[1] - value[0]) / total))
    ratio = math.exp(math.log(MAX_AXIS_RATIO) * coherence
                     * neff / (neff + ESS_SHRINKAGE))
    major = basis[:, 1]
    # Relative axis stretch sqrt(ratio) / sqrt(1/ratio) = ratio.
    shape = np.eye(2) / ratio + (ratio - 1.0 / ratio) * np.outer(major, major)
    if not math.isclose(float(np.linalg.det(shape)), 1.0, rel_tol=1e-12):
        raise ArithmeticError("shape determinant error")
    return shape


def _matrix(shape, scale2, q):
    mat = np.asarray(shape, dtype=float)
    if (mat.shape != (2, 2) or not np.isfinite(mat).all()
            or not np.allclose(mat, mat.T, rtol=0, atol=1e-12)
            or not math.isclose(float(np.linalg.det(mat)), 1.0, rel_tol=1e-10)
            or not float(np.linalg.eigvalsh(mat)[0]) > 0
            or not math.isfinite(q) or q <= 1.0
            or not math.isfinite(scale2) or scale2 <= 0):
        raise ValueError("invalid unit-determinant shape or spatial parameters")
    df = 2.0 * (q - 1.0)
    return df, mat * (scale2 / df)


def density(dx, dy, shape, scale2, q):
    """Normalized whole-plane trigger density, in inverse square kilometres."""
    _matrix(shape, scale2, q)
    x = np.asarray((dx, dy), dtype=float)
    if not np.isfinite(x).all():
        raise ValueError("nonfinite point")
    radial = float(x @ np.linalg.solve(np.asarray(shape), x)) / scale2
    return (q - 1.0) / (math.pi * scale2) * math.exp(-q * math.log1p(radial))


def _t_interval(df, lo, hi):
    # Right-tail survival is computed by reflecting the symmetric t CDF.
    # This avoids subtracting two values rounded to one.
    if lo >= 0:
        return float(stdtr(df, -lo) - stdtr(df, -hi))
    return float(stdtr(df, hi) - stdtr(df, lo))


def rectangle_mass(cell, parent, shape, q):
    """Rectangle probability by deterministic conditional-t integration.

    X~t_df and Y|X~t_(df+1). Integrate in X's probability coordinate;
    transform positive tails through the survival coordinate, reducing
    avoidable float cancellation and making wide cells less pathological.
    Raises rather than returning an unresolved or nonpositive probability.
    """
    _source(parent)
    validate_cells((cell,))
    df, scale = _matrix(shape, parent.scale2, q)
    sx = math.sqrt(float(scale[0, 0]))
    slope = float(scale[1, 0] / scale[0, 0])
    schur = float(scale[1, 1] - slope * scale[0, 1])
    if not schur > 0:
        raise ArithmeticError("degenerate conditional scale")
    a, b = (cell.x0 - parent.x) / sx, (cell.x1 - parent.x) / sx
    y0, y1 = cell.y0 - parent.y, cell.y1 - parent.y

    def conditional(z):
        mean = slope * sx * z
        sy = math.sqrt(schur * (df + z * z) / (df + 1.0))
        return _t_interval(df + 1.0, (y0 - mean) / sy, (y1 - mean) / sy)

    masses, errs = [], []
    # For each half-plane, integrate u=F(x) <= 1/2, reflecting x if x>=0.
    for left, right, sign in ((a, min(b, 0.0), 1.0),
                              (-b, -max(a, 0.0), -1.0)):
        if not left < right:
            continue
        u0, u1 = float(stdtr(df, left)), float(stdtr(df, right))
        if not 0 <= u0 < u1 <= 0.5:
            raise ArithmeticError("unresolved marginal cell mass")
        result = quad(lambda u: conditional(sign * float(stdtrit(df, u))),
                      u0, u1, epsabs=EPS_ABS, epsrel=EPS_REL,
                      limit=200, full_output=True)
        if len(result) != 3:
            raise ArithmeticError("conditional-t quadrature failed")
        value, err, _ = result
        if not math.isfinite(value) or not math.isfinite(err):
            raise ArithmeticError("nonfinite quadrature")
        masses.append(value)
        errs.append(err)
    mass = math.fsum(masses)
    err = math.fsum(errs)
    if (not 0 < mass <= 1.0 + 1e-12
            or err > max(EPS_ABS, MAX_ERR_REL * mass)):
        raise ArithmeticError("unresolved rectangle probability")
    return min(1.0, mass)


def temporal_mass(origin, issue, end, c, p):
    """Normalized Omori probability over strictly post-origin exposure."""
    if (not all(math.isfinite(v) for v in (origin, issue, end, c, p))
            or not origin <= issue < end or c <= 0 or p <= 1):
        raise ValueError("invalid temporal exposure or Omori parameters")
    age = issue - origin
    a = (1.0 - p) * math.log1p(age / c)
    delta = (1.0 - p) * math.log1p((end - issue) / (c + age))
    return math.exp(a) * -math.expm1(delta)


def masses_on_mask(parent, cells, history, q):
    """Per-parent masses in fixed cells, equal regional sum in all three arms."""
    cells = validate_cells(cells)
    shape = causal_shape(parent, history)
    identity = np.eye(2)
    ninety = np.asarray(((0.0, -1.0), (1.0, 0.0)))
    matrices = (identity, shape, ninety @ shape @ ninety.T)
    result = {}
    for name, matrix in zip(ARM_NAMES, matrices):
        if name != "isotropic" and np.allclose(matrix, identity, atol=1e-14, rtol=0):
            result[name] = result["isotropic"].copy()
            continue
        vals = np.asarray([rectangle_mass(c, parent, matrix, q) for c in cells])
        mass = math.fsum(vals)
        if not 0 < mass <= 1.0 + 1e-6:
            raise ArithmeticError("invalid total mask mass")
        if name != "isotropic":
            vals *= math.fsum(result["isotropic"]) / mass
        if not np.isfinite(vals).all() or np.any(vals <= 0):
            raise ArithmeticError("nonpositive/invalid matched mask mass")
        result[name] = vals
    sums = [math.fsum(v) for v in result.values()]
    if not all(math.isclose(sums[0], s, rel_tol=1e-12) for s in sums):
        raise ArithmeticError("per-parent mask count not conserved")
    return result


def issue_counts(history, cells, issue, end, *, background_density, c, p, q):
    """Integrated expected counts in each cell for a fixed issuance.

    history may include postissue rows; no report available at/after issue
    contributes to productivity or geometry, and its ID is not inspected.
    Eligible sources must have unique canonical event IDs; duplicate rows
    fail closed. Caller must reconstruct immutable historical versions as
    actually available to each parent, not a later revised snapshot.
    Every known-source trigger is
    integrated from issue through end, with its original age (no delay reset).
    background_density is a positive *precalibrated* constant or a per-cell
    vector in events/(km² day); cells are spatially disjoint.
    """
    cells = validate_cells(cells)
    if (not all(math.isfinite(v) for v in (issue, end, c, p, q))
            or not issue < end or c <= 0 or p <= 1 or q <= 1):
        raise ValueError("invalid issuance or kernel parameters")
    seen = set()
    known = tuple(_unique_source(s, seen) for s in history if _availability(s) < issue)
    b = np.asarray(background_density, dtype=float)
    if b.ndim == 0:
        b = np.full(len(cells), float(b))
    if b.shape != (len(cells),) or not np.isfinite(b).all() or np.any(b <= 0):
        raise ValueError("background must be positive and match reporting cells")
    background = b * np.asarray([x.area for x in cells]) * (end - issue)
    result = {name: background.copy() for name in ARM_NAMES}
    for parent in known:
        if parent.productivity == 0:
            continue
        amplitude = parent.productivity * temporal_mass(parent.origin, issue, end, c, p)
        for name, masses in masses_on_mask(parent, cells, known, q).items():
            result[name] += amplitude * masses
    totals = [math.fsum(v) for v in result.values()]
    if (not all(np.isfinite(v).all() and np.all(v > 0) for v in result.values())
            or not all(math.isclose(totals[0], t, rel_tol=1e-12) for t in totals)):
        raise ArithmeticError("finite issuance count/mask matching failed")
    return result
