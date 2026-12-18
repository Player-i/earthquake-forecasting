"""Fit a constant mixture, then certify its log score independently of the solver."""

from fractions import Fraction
from decimal import Context, Decimal, ROUND_CEILING, ROUND_FLOOR, localcontext

D = Decimal
ZERO = D(0)
ONE = D(1)
PREC = 44
GRID = 10**14


def _fit(q):
    """Exchange mass between two coordinates by bisection on a rational grid.

    Each q row has been divided by its largest entry. The solver is only
    a source of feasible witnesses. A separate interval check decides whether
    the final solution is accurate enough.
    """
    k = len(q[0])
    n = len(q)
    units = [GRID // k] * k
    units[0] += GRID - sum(units)
    for _ in range(1200):
        mass = [sum(x*w for x, w in zip(row, units)) for row in q]
        g = [sum(row[i] / z for row, z in zip(q, mass)) for i in range(k)]
        i = max(range(k), key=g.__getitem__)
        if g[i] * GRID - n < D('1e-9'):
            break
        j = min((j for j in range(k) if units[j]), key=g.__getitem__)
        if i == j:
            break
        slopes = [row[i] - row[j] for row in q]
        lo, hi = 0, units[j]
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if sum(d / (z + mid*d) for d, z in zip(slopes, mass)) > 0:
                lo = mid
            else:
                hi = mid
        # Test the midpoint of the final one-unit interval. Avoid subtracting
        # the final positive mass for a tiny likelihood at the endpoint.
        mid = D(lo + hi) / 2
        step = hi if sum(d / (z + mid*d) for d, z in zip(slopes, mass)) > 0 else lo
        if not step:
            break
        units[j] -= step
        units[i] += step
    return tuple(D(v) / GRID for v in units)


def certify(scores, weights):
    """Enclose the maximum summed log likelihood on the whole simplex.

    All score inputs are the original CSV decimals. No solver derivatives
    or solver likelihoods are reused. Directed arithmetic encloses each
    algebraic operation. Decimal.exp/ln always round to nearest, so take
    their outer neighbors. Compute the supporting plane's maximum using an
    upper bound on every gradient entry.
    """
    down = Context(prec=PREC, rounding=ROUND_FLOOR)
    up = Context(prec=PREC, rounding=ROUND_CEILING)
    if (not scores or not weights or any(len(r) != len(weights) for r in scores)
            or any(not w.is_finite() or w < 0 for w in weights)
            or sum(map(Fraction, weights)) != 1):
        raise ValueError('Invalid simplex witness or score shape')
    low = high = ceiling = ZERO
    gradient = [ZERO] * len(weights)
    for row in scores:
        if not all(x.is_finite() for x in row):
            raise ValueError('Nonfinite score')
        m = max(row)
        ceiling = up.add(ceiling, m)
        lower = [down.next_minus(down.exp(down.subtract(x, m))) for x in row]
        upper = [up.next_plus(up.exp(up.subtract(x, m))) for x in row]
        a = b = ZERO
        for w, x, y in zip(weights, lower, upper):
            a = down.add(a, down.multiply(w, x))
            b = up.add(b, up.multiply(w, y))
        if a <= 0:
            raise ArithmeticError('Likelihood below certification precision')
        low = down.add(low, down.add(m, down.next_minus(down.ln(a))))
        high = up.add(high, up.add(m, up.next_plus(up.ln(b))))
        for i, y in enumerate(upper):
            gradient[i] = up.add(gradient[i], up.divide(y, a))
    return low, min(ceiling, up.add(high, up.subtract(max(gradient), D(len(scores)))))


def optimize(scores):
    with localcontext(Context(prec=PREC)):
        q = [[(x - m).exp() for x in row] for row, m in zip(scores, map(max, scores))]
        w = _fit(q)
        low, high = certify(scores, w)
        if not ZERO <= high - low < D('1e-6'):
            raise ArithmeticError(f'Unresolved mixture gap of {high - low} nats')
        return w, low, high
