"""Hindsight ceilings for static convex mixtures on a frozen evaluation panel."""
import numpy as np

from forecast_v55.ensemble import ARMS


def _quadratic_ceiling(d, h):
    """Upper-bound max_w d'w - w'Hw/2 over the six-arm simplex.

    H is positive semidefinite. Dropping (w-u)'H(w-u)/2 gives an upper
    bound of u'Hu/2 + max_i (d-Hu)_i at ANY u. Zero gives the linear
    bound. Try additional tangents from 32 deterministic Frank-Wolfe steps
    on this small quadratic. The bound never relies on convergence.
    """
    best = d.max()
    u = np.full_like(d, 1. / len(d))
    for _ in range(32):
        hu = h @ u
        grad = d - hu
        vertex = grad.argmax()
        best = min(best, .5 * (u @ hu) + grad[vertex])
        direction = -u
        direction[vertex] += 1.
        slope = grad @ direction
        if slope <= 0.:
            break
        curvature = direction @ h @ direction
        step = 1. if curvature <= slope else slope / curvature
        u += step * direction
    return best


def certificate(frame, mult):
    """Bound any constant nonnegative, sum-one mix of the V5.4 intensities.

    For m0 = V5.4, put r_i = m_i/m0 - 1 on targets. Return the six
    directional derivatives d_i = (sum_events r_i - sum_controls L(m_i-m0))/N
    in nats per event. For mixture weights w, log(1 + r'w) <= r'w and
    the exposure charge is linear, giving bound_gain = exp(max_i d_i).

    For each event take M = max(1, 1 + max_i r_i). For -1 < x = r'w <= M-1,
    x - log(1+x) = x² integral_0^1 t/(1+tx) dt >= x²/(2M).
    Thus with H = mean_events(rr'/M), the score gain in nats per event
    is at most d'w - w'Hw/2. curved_gain exponentiates a bound on this
    expression. Both inequalities are in exact arithmetic, subject to the
    floating-point precision of the panel and reductions.

    These are task-specific hindsight diagnostics for the sampled score,
    conditional on the same Monte Carlo controls, weights and reference.
    They do not bound exact integrals, future performance, dynamic mixtures,
    rate rescaling or additional models. No fitted weights are returned.
    """
    target = frame["is_target"].to_numpy()
    if target.dtype.kind != "b" or not target.any() or target.all():
        raise ValueError("Expected a Boolean mask with events and controls")
    exposure = frame["L"].to_numpy(dtype=float)[~target]
    if not np.all(np.isfinite(exposure) & (exposure > 0)):
        raise ValueError("Invalid control weights")
    if any(k not in mult or np.shape(mult[k]) != target.shape for k in ARMS):
        raise ValueError("Missing or misaligned arm")
    m = np.column_stack([np.asarray(mult[k], dtype=float) for k in ARMS])
    if not np.all(np.isfinite(m) & (m > 0)):
        raise ValueError("Expected finite positive multipliers")
    equal = m.mean(axis=1)
    ref = np.asarray(mult.get("v54", equal), dtype=float)
    if ref.shape != target.shape or not np.allclose(ref, equal, rtol=1e-12, atol=0.):
        raise ValueError("Expected V5.4 equal-intensity reference")
    delta = m - ref[:, None]
    r = delta[target] / ref[target, None]
    d = (r.sum(axis=0) - exposure @ delta[~target]) / len(r)
    scale = 1. + np.maximum(0., r.max(axis=1))
    h = r.T @ (r / scale[:, None]) / len(r)
    return {**dict(zip(ARMS, d.tolist())), "bound_gain": float(np.exp(d.max())),
            "curved_gain": float(np.exp(_quadratic_ceiling(d, h)))}
