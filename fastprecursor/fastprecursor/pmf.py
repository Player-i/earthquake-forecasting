"""
Projected matched filter (PMF): a detector for precursory slip in 5-minute GPS data.

Model for station k of event e at epoch t (east, north):

    u_k(t) = A(t) g_k + C_k c(t) + m_k(t) + n_k(t)

    A(t)   slip history being tested; g_k is the unit-slip template (as in Bletery & Nocquet)
    c(t)   network-wide (common-mode) noise. C_k spans uniform shifts ("uniform", 2 terms)
           or uniform shifts plus linear spatial gradients ("gradient", 6 terms). With
           "far", c(t) is instead measured on reference stations far from the source
    m_k    multipath, which repeats every GPS ground-track repeat (about one sidereal day)
    n_k    station noise with weight W_k = diag(1/s_E^2, 1/s_N^2)

Steps
1. Sidereal filter: subtract each station's mean position at the same satellite geometry on
   the previous N days. Only past data is used, so nothing after an earthquake leaks in.
2. Generalized least squares with c(t) as a nuisance. For one event,
        A_e(t) = sum_k W_k (g_k - C_k b) . u_k(t) / D,      b = M^-1 v,
   with M = sum C'WC, v = sum C'Wg, q = sum g'Wg, D = q - v'b over the stations present.
   This estimate is exactly blind to any common-mode c(t) and keeps the part of the
   expected pattern that is not common-mode; D / q is the share of sensitivity kept.
   With no nuisance terms the numerator is exactly the Bletery & Nocquet stack.
   "far" (far-field reference): c(t) is the inverse-variance mean of the reference series
   (e.g. stations more than 200 km away, where slip at the hypocenter moves nothing),
   subtracted from every series before stacking. Also exactly blind to uniform c(t); it
   keeps more of the signal than the joint fit when the network is one-sided. The stack is
   scaled by kappa = q' / r (response over variance) so that, as for GLS, its response is
   D A(t) and its variance D, with D = q'^2 / r.
3. Inverse-variance combination over events: A(t) = sum_e num_e(t) / sum_e D_e.
4. Matched filter in time for exponential acceleration exp(t / tau) over a grid of tau,
   after window mean removal and AR(p) prewhitening fitted to the data.
5. Calibration: the statistic Z = max over tau of the standardized scores is compared with
   its distribution over millions of random windows, so p-values need no noise model and
   already include the search over tau.

Speed
Every step before the final max is linear in the data. So for each event, its contribution
to a window's scores is precomputed for every possible window end, in O(1) per end
(recursions for the exponential, constant and linear parts of the templates). A random
window then costs one lookup per event, instead of reading thousands of station series.
"""
from __future__ import annotations

import numpy as np
from numba import njit, prange

from .core import StackProblem, WINDOW_48H, _gap_runs, draw_random_ends

REPEAT_S = 86154.0          # GPS ground-track repeat (s), about one sidereal day minus 10 s
DT = 300.0
NUISANCE = {"none": 0, "uniform": 2, "gradient": 6, "far": 2}


# =========================================================================== station level
@njit(parallel=True, cache=True)
def _sidereal_filter(U, lag, n_days, n_min, out):
    n_st, T, _ = U.shape
    kk = np.empty(n_days, np.int64)          # U at t - n*lag = (1-f) U[t-k] + f U[t-k+1]
    ff = np.empty(n_days)
    for n in range(n_days):
        x = (n + 1) * lag
        kk[n] = int(np.ceil(x))
        ff[n] = kk[n] - x
    for st in prange(n_st):
        for t in range(T):
            x0 = U[st, t, 0]
            y0 = U[st, t, 1]
            sx = 0.0
            sy = 0.0
            cnt = 0
            if x0 == x0 and y0 == y0:
                for n in range(n_days):
                    i0 = t - kk[n]
                    if i0 < 0:
                        break
                    fr = ff[n]
                    a0 = U[st, i0, 0]
                    b0 = U[st, i0, 1]
                    a1 = U[st, i0 + 1, 0]
                    b1 = U[st, i0 + 1, 1]
                    if a0 == a0 and b0 == b0 and a1 == a1 and b1 == b1:
                        sx += (1.0 - fr) * a0 + fr * a1
                        sy += (1.0 - fr) * b0 + fr * b1
                        cnt += 1
            if cnt >= n_min:
                out[st, t, 0] = x0 - sx / cnt
                out[st, t, 1] = y0 - sy / cnt
            else:
                out[st, t, 0] = np.nan
                out[st, t, 1] = np.nan


def sidereal_filter(U, n_days=7, min_days=4, repeat_s=REPEAT_S):
    """Remove multipath: subtract the mean of the previous n_days at the same geometry.
    Epochs with fewer than min_days usable earlier days become NaN."""
    dtype = np.float64 if U.dtype == np.float64 else np.float32
    if n_days == 0:
        out = np.array(U, dtype=dtype, copy=True)
        out[np.isnan(out).any(axis=2)] = np.nan
        return out
    out = np.empty(U.shape, dtype=dtype)
    _sidereal_filter(np.ascontiguousarray(U), repeat_s / DT, n_days, min_days, out)
    return out


# =========================================================================== kernels
@njit(parallel=True, cache=True)
def _base_stacks(U, ev_ptr, ev_series, station, A, B):
    n_ev, nb, T = B.shape
    for e in prange(n_ev):
        for idx in range(ev_ptr[e], ev_ptr[e + 1]):
            k = ev_series[idx]
            st = station[k]
            for t in range(T):
                x = U[st, t, 0]
                y = U[st, t, 1]
                if x == x and y == y:
                    for i in range(nb):
                        B[e, i, t] += A[k, i, 0] * x + A[k, i, 1] * y


@njit(parallel=True, cache=True)
def _fill_event(B_e, U, station, A, seg_lo, seg_hi, seg_off, seg_b, mem_ptr, members, L, R):
    nb = B_e.shape[0]
    for m in prange(len(seg_lo)):                          # segments write disjoint ranges
        off = seg_off[m]
        if off < 0:
            continue
        a0 = seg_lo[m] - L
        n = seg_hi[m] - seg_lo[m] + L - 1
        for t in range(n):
            v = B_e[0, a0 + t]
            for i in range(1, nb):
                v -= seg_b[m, i - 1] * B_e[i, a0 + t]
            R[off + t] = v
        for q in range(mem_ptr[m], mem_ptr[m + 1]):       # stations excluded in this segment
            k = members[q]
            st = station[k]
            we = A[k, 0, 0]
            wn = A[k, 0, 1]
            for i in range(1, nb):
                we -= seg_b[m, i - 1] * A[k, i, 0]
                wn -= seg_b[m, i - 1] * A[k, i, 1]
            for t in range(n):
                x = U[st, a0 + t, 0]
                y = U[st, a0 + t, 1]
                if x == x and y == y:
                    R[off + t] -= we * x + wn * y


@njit(cache=True, inline="always")
def _find_segment(seg_lo, i, j, end):
    while j - i > 1:
        m = (i + j) // 2
        if seg_lo[m] <= end:
            i = m
        else:
            j = m
    return i


@njit(parallel=True, cache=True)
def _pmf_windows(Nfull, R, seg_ptr, seg_lo, seg_off, seg_D, ends, L, num, dsum):
    K, n_ev = ends.shape
    for s in prange(K):
        dd = 0.0
        for e in range(n_ev):
            end = ends[s, e]
            if end < 0:
                continue
            i = _find_segment(seg_lo, seg_ptr[e], seg_ptr[e + 1], end)
            D = seg_D[i]
            if D <= 0.0:
                continue
            dd += D
            a = end - L
            off = seg_off[i]
            if off == -1:
                for t in range(L):
                    num[s, t] += Nfull[e, a + t]
            else:
                base = off + end - seg_lo[i]
                for t in range(L):
                    num[s, t] += R[base + t]
        dsum[s] = dd


@njit(parallel=True, cache=True)
def _pmf_scores(Nfull, R, seg_ptr, seg_lo, seg_hi, seg_off, seg_D, L, rr, rL,
                alpha, beta, gamma, edge_idx, edge_w, Z, Dend):
    n_ev = Nfull.shape[0]
    n_tau = rr.shape[0]
    n_edge = edge_idx.shape[0]
    for e in prange(n_ev):
        E = np.zeros(n_tau)
        for m in range(seg_ptr[e], seg_ptr[e + 1]):
            lo = seg_lo[m]
            hi = seg_hi[m]
            off = seg_off[m]
            D = seg_D[m]
            if D <= 0.0:
                for end in range(lo, hi):
                    Dend[e, end - L] = 0.0
                    for j in range(n_tau):
                        Z[e, end - L, j] = 0.0
                continue
            if off == -1:
                src = Nfull[e]
                shift = 0
            else:
                src = R
                shift = off - (lo - L)
            S1 = 0.0
            St = 0.0
            step = 0
            for end in range(lo, hi):
                a = end - L
                if step % 1024 == 0:                       # exact restart bounds rounding drift
                    S1 = 0.0
                    St = 0.0
                    for j in range(n_tau):
                        E[j] = 0.0
                    for t in range(L):
                        x = src[shift + a + t]
                        S1 += x
                        St += t * x
                        for j in range(n_tau):
                            E[j] = E[j] * rr[j] + x
                else:
                    xo = src[shift + a - 1]
                    xn = src[shift + a + L - 1]
                    S1 = S1 - xo + xn
                    St = St + L * xn - S1
                    for j in range(n_tau):
                        E[j] = rr[j] * E[j] - rL[j] * xo + xn
                Dend[e, a] = D
                for j in range(n_tau):
                    v = alpha[j] * E[j] + beta[j] * S1 + gamma[j] * St
                    for q in range(n_edge):
                        v += edge_w[j, q] * src[shift + a + edge_idx[q]]
                    Z[e, a, j] = v
                step += 1


@njit(parallel=True, cache=True)
def _pmf_lookup(Z, Dend, ends, L, out, dsum):
    K, n_ev = ends.shape
    n_tau = Z.shape[2]
    for s in prange(K):
        dd = 0.0
        for j in range(n_tau):
            out[s, j] = 0.0
        for e in range(n_ev):
            end = ends[s, e]
            if end < 0:
                continue
            a = end - L
            D = Dend[e, a]
            if D <= 0.0:
                continue
            dd += D
            for j in range(n_tau):
                out[s, j] += Z[e, a, j]
        dsum[s] = dd


# =========================================================================== small helpers
def random_window_ends(n_epochs, n, n_events, L, rng, forbidden=None, lookback=0, after=288):
    """Random window ends, drawn independently per event.

    forbidden: earthquake epochs, either one array for all events or one array per event.
    A window [end - L, end) is redrawn if a forbidden epoch falls inside it, within `after`
    epochs after it (no window precedes a quake), or within `lookback` epochs before it
    (no filter look-back reaches across a quake).
    """
    if forbidden is None:
        return rng.integers(L, n_epochs + 1, size=(n, n_events))
    per_event = isinstance(forbidden, (list, tuple))
    starts, cums, ptr, totals = [], [], [0], []
    for e in range(n_events):
        fb = np.sort(np.asarray(forbidden[e] if per_event else forbidden, dtype=np.int64))
        # allowed ends: [L, n_epochs] minus [q - after + 1, q + L + lookback] for each quake q
        lo, hi = fb - after + 1, fb + L + lookback + 1
        a_lo, a_hi, cur = [], [], L
        for x0, x1 in zip(lo, hi):
            if x0 > cur:
                a_lo.append(cur); a_hi.append(min(x0, n_epochs + 1))
            cur = max(cur, x1)
            if cur > n_epochs:
                break
        if cur <= n_epochs:
            a_lo.append(cur); a_hi.append(n_epochs + 1)
        a_lo, a_hi = np.asarray(a_lo, np.int64), np.asarray(a_hi, np.int64)
        keep = a_hi > a_lo
        a_lo, a_hi = a_lo[keep], a_hi[keep]
        if len(a_lo) == 0:
            raise RuntimeError(f"event {e}: no window end avoids the forbidden epochs")
        lens = a_hi - a_lo
        starts.append(a_lo)
        cums.append(np.cumsum(lens) - lens)
        totals.append(int(lens.sum()))
        ptr.append(ptr[-1] + len(a_lo))
    u = rng.integers(0, np.asarray(totals)[None, :], size=(n, n_events))
    ends = np.empty((n, n_events), dtype=np.int64)
    _map_allowed(u, np.concatenate(starts), np.concatenate(cums), np.asarray(ptr, np.int64), ends)
    return ends


@njit(parallel=True, cache=True)
def _map_allowed(u, starts, cums, ptr, ends):
    n, n_ev = u.shape
    for s in prange(n):
        for e in range(n_ev):
            i = ptr[e]
            j = ptr[e + 1]
            x = u[s, e]
            while j - i > 1:                  # last allowed interval starting at or before x
                m = (i + j) // 2
                if cums[m] <= x:
                    i = m
                else:
                    j = m
            ends[s, e] = starts[i] + (x - cums[i])



def solve_bd(M, v, q, n_present, p, rel_tol=1e-9):
    """Nuisance coefficients b and kept sensitivity D for one set of present stations."""
    if n_present == 0 or q <= 0.0:
        return np.zeros(p), 0.0
    if p == 0:
        return np.zeros(0), float(q)
    if 2 * n_present <= p:
        return np.zeros(p), 0.0
    try:
        b = np.linalg.solve(M, v)
    except np.linalg.LinAlgError:
        b = np.linalg.lstsq(M, v, rcond=None)[0]
    D = float(q - v @ b)
    if not np.isfinite(D) or D <= rel_tol * q:
        return np.zeros(p), 0.0
    return b, D


def _solve_bd_batch(M0, v0, q0, Mk, vk, qk, members, starts, n_total, nbad, p, rel_tol=1e-9):
    """solve_bd for many segments at once: full-network sums minus excluded stations."""
    qx = np.add.reduceat(qk[members], starts)
    q = q0 - qx
    n_present = n_total - nbad
    if p == 0:
        D = np.where((n_present > 0) & (q > 0), q, 0.0)
        return np.zeros((len(starts), 0)), D
    M = M0[None] - np.add.reduceat(Mk[members], starts, axis=0)
    v = v0[None] - np.add.reduceat(vk[members], starts, axis=0)
    empty = (n_present == 0) | (2 * n_present <= p) | (q <= 0)
    M[empty] = np.eye(p)                                # placeholders; these end up with D = 0
    try:
        b = np.linalg.solve(M, v[..., None])[..., 0]
    except np.linalg.LinAlgError:                       # rare: fall back one by one
        b = np.stack([solve_bd(M[i], v[i], q[i], n_present[i], p)[0] for i in range(len(q))])
    D = q - (v * b).sum(1)
    bad = (n_present == 0) | (q <= 0) | (2 * n_present <= p) | ~np.isfinite(D) | (D <= rel_tol * q)
    b[bad] = 0.0
    D[bad] = 0.0
    return b, D


def far_coeffs(Wf, Vfar, q, V, F, min_far=3, rel_tol=1e-9):
    """Far-field reference for many sets of present series at once.
    Wf (n, 2): sum of weights of the present reference series; Vfar (n, 2): their sum of W g;
    q (n,): sum of g'Wg over all present series; V (n, 2): sum of W g over all present series;
    F (n,): number of present reference series.
    Returns b = V / Wf (subtracted reference mean, per component), D = q'^2 / r and
    kappa = q' / r, with q' the response to the template and r the variance under the
    station noise model."""
    Wf, Vfar, V = np.atleast_2d(Wf), np.atleast_2d(Vfar), np.atleast_2d(V)
    q = np.atleast_1d(np.asarray(q, dtype=np.float64))
    F = np.atleast_1d(F)
    ok = (F >= min_far) & (Wf > 0).all(1) & (q > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        b = np.where(ok[:, None], V / Wf, 0.0)
        cross = (V * Vfar / Wf).sum(1)
        qp = q - cross
        r = q - 2.0 * cross + (V ** 2 / Wf).sum(1)
        ok &= np.isfinite(qp) & np.isfinite(r) & (qp > rel_tol * q) & (r > 0)
        D = np.where(ok, qp ** 2 / r, 0.0)
        kap = np.where(ok, qp / r, 0.0)
    b[~ok] = 0.0
    return b, D, kap


def nuisance_basis(n_series, kind, xy=None, scale_km=500.0):
    """C_k for every series: (n_series, 2, p)."""
    p = NUISANCE[kind]
    C = np.zeros((n_series, 2, p))
    if p >= 2:
        C[:, 0, 0] = 1.0
        C[:, 1, 1] = 1.0
    if p == 6:
        if xy is None:
            raise ValueError("gradient nuisance needs station coordinates xy (km)")
        x, y = xy[:, 0] / scale_km, xy[:, 1] / scale_km
        C[:, 0, 2], C[:, 0, 3] = x, y
        C[:, 1, 4], C[:, 1, 5] = x, y
    return C


def _event_segments(ks, station, run_ptr, run_start, run_end, L, T, n_series):
    """Window-end segments with a fixed set of gap-excluded series (as in FastStacker)."""
    iv_lo, iv_hi, iv_k = [], [], []
    for k in ks:
        st = station[k]
        a, b = run_ptr[st], run_ptr[st + 1]
        lo = np.maximum(run_start[a:b] + 1, L)
        hi = np.minimum(run_end[a:b] + L, T + 1)
        keep = lo < hi
        iv_lo.append(lo[keep]); iv_hi.append(hi[keep])
        iv_k.append(np.full(int(keep.sum()), k, dtype=np.int64))
    cat = lambda xs: np.concatenate(xs) if xs else np.zeros(0, np.int64)
    iv_lo, iv_hi, iv_k = cat(iv_lo), cat(iv_hi), cat(iv_k)
    bps = np.unique(np.concatenate([[L, T + 1], iv_lo, iv_hi]).astype(np.int64))
    seg_lo, seg_hi = bps[:-1], bps[1:]
    m0, m1 = np.searchsorted(bps, iv_lo), np.searchsorted(bps, iv_hi)
    cnt = m1 - m0
    seg_of = np.repeat(m0, cnt) + (np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt))
    key = np.unique(seg_of * (n_series + 1) + np.repeat(iv_k, cnt))
    mem_seg = key // (n_series + 1)
    members = (key % (n_series + 1)).astype(np.int64)
    nbad = np.bincount(mem_seg, minlength=len(seg_lo)).astype(np.int64)
    mem_ptr = np.zeros(len(seg_lo) + 1, dtype=np.int64)
    np.cumsum(nbad, out=mem_ptr[1:])
    return seg_lo, seg_hi, mem_ptr, members, nbad


def _templates(L, taus_hours, ar, mode):
    """Effective window templates h_tau and their split into exponential, constant, linear
    and edge parts, so window scores can be updated in O(1) per step."""
    t = np.arange(L, dtype=np.float64)
    p = len(ar)

    def P(x):
        x = x - x.mean()
        if mode == "linear":
            tc = t - t.mean()
            x = x - (x @ tc) / (tc @ tc) * tc
        return x

    W = np.zeros((L - p, L))
    for i in range(L - p):
        W[i, i + p] = 1.0
        for j, aj in enumerate(ar, start=1):
            W[i, i + p - j] = -aj
    edge = p + 1
    interior = np.arange(edge, L - edge)
    edge_idx = np.concatenate([np.arange(edge), np.arange(L - edge, L)]).astype(np.int64)
    n_tau = len(taus_hours)
    rr = np.exp(-1.0 / (np.asarray(taus_hours, dtype=np.float64) * 12.0))
    alpha, beta, gamma = np.zeros(n_tau), np.zeros(n_tau), np.zeros(n_tau)
    edge_w = np.zeros((n_tau, len(edge_idx)))
    H = np.zeros((n_tau, L))
    for j, r in enumerate(rr):
        f = r ** (L - 1 - t)
        h = P(W.T @ (W @ P(f)))
        basis = np.stack([f, np.ones(L), t], axis=1)
        coef = np.linalg.lstsq(basis[interior], h[interior], rcond=None)[0]
        resid = h - basis @ coef
        bad = np.abs(resid[interior]).max() / np.abs(h).max()
        if bad > 1e-8:
            raise RuntimeError(f"template split failed (residual {bad:.1e})")
        alpha[j], beta[j], gamma[j] = coef
        edge_w[j] = resid[edge_idx]
        H[j] = h
    rL = rr ** L
    return H, rr, rL, alpha, beta, gamma, edge_idx, edge_w


# =========================================================================== detector
class PMF:
    """Projected matched filter. Build once per dataset, then score any windows.

    problem    StackProblem (U, station, event, window); problem.weight is not used
    g          (n_series, 2) unit-slip templates
    s          (n_series,) or (n_series, 2) noise amplitudes (m)
    xy         (n_series, 2) station position relative to the epicenter (km), for "gradient"
    nuisance   "none" (the paper's stack), "uniform", "gradient" or "far"
    far        (n_series,) bool, reference series for "far"; a window of an event needs at
               least `min_far` of them present, else that event is left out of the window
    """

    def __init__(self, problem: StackProblem, g, s, xy=None, nuisance="uniform",
                 sidereal_days=5, min_days=None, repeat_s=REPEAT_S,
                 taus_hours=(0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0), ar_order=1, ar=None,
                 mode="mean", forbidden=None, n_ar_windows=3000, seed=0, segment_budget_gb=3.0,
                 score_dtype=np.float64, far=None, min_far=3):
        """min_days defaults to sidereal_days: every station then gets the same filter at
        every epoch, which keeps the estimate exactly blind to common-mode noise. `ar`
        fixes the prewhitening coefficients instead of fitting them."""
        if min_days is None:
            min_days = sidereal_days
        if mode not in ("mean", "linear"):
            raise ValueError("mode must be 'mean' or 'linear'")
        self.problem = problem
        self.L = L = problem.window
        self.mode = mode
        self.taus_hours = np.asarray(taus_hours, dtype=np.float64)
        self.forbidden = forbidden
        self.sidereal_days = sidereal_days
        n_series = len(problem.event)
        T = problem.n_epochs
        n_ev = problem.n_events
        g = np.asarray(g, dtype=np.float64)
        s = np.asarray(s, dtype=np.float64)
        s2 = np.stack([s, s], axis=1) if s.ndim == 1 else s
        Wd = 1.0 / s2 ** 2                                     # (n_series, 2) diagonal weights
        self.far_mode = far_mode = nuisance == "far"
        if far_mode:
            if far is None:
                raise ValueError("nuisance='far' needs `far`, a mask of the reference series")
            far = np.asarray(far, dtype=bool)
            C = nuisance_basis(n_series, "uniform") * far[:, None, None]
        else:
            C = nuisance_basis(n_series, nuisance, xy)
        p = C.shape[2]
        self.p = p

        import time
        clock = time.perf_counter
        self.timings = {}
        t0 = clock()
        # 1. station-level filter, then gap structure of the filtered data
        self.U = sidereal_filter(problem.U, sidereal_days, min_days, repeat_s)
        self.timings["sidereal_filter"] = clock() - t0
        t0 = clock()
        self.run_ptr, self.run_start, self.run_end = _gap_runs(self.U)
        self.timings["gaps"] = clock() - t0
        t0 = clock()

        # 2. per-series pieces of the GLS problem
        A = np.zeros((n_series, 1 + p, 2))                     # weight vectors of the base stacks
        A[:, 0, :] = Wd * g
        for i in range(p):
            A[:, 1 + i, :] = Wd * C[:, :, i]
        Mk = np.einsum("kci,kc,kcj->kij", C, Wd, C)
        vk = np.einsum("kci,kc,kc->ki", C, Wd, g)
        qk = np.einsum("kc,kc,kc->k", g, Wd, g)
        self.q_series = qk
        if far_mode:
            Vk = Wd * g                                        # sum of these: V over all series
            fk = far.astype(np.float64)

        order = np.argsort(problem.event, kind="stable").astype(np.int64)
        ev_ptr = np.zeros(n_ev + 1, dtype=np.int64)
        np.cumsum(np.bincount(problem.event, minlength=n_ev), out=ev_ptr[1:])
        self.ev_ptr, self.ev_series = ev_ptr, order

        B = np.zeros((n_ev, 1 + p, T))
        _base_stacks(self.U, ev_ptr, order, problem.station, A, B)
        self.timings["base_stacks"] = clock() - t0
        t0 = clock()

        # 3. segments: GLS coefficients per fixed set of present stations
        # pass 1: segments and their GLS coefficients; pass 2 fills one preallocated buffer
        budget = int(segment_budget_gb * 1e9 / 8)
        Nfull = np.zeros((n_ev, T))
        plan = []
        total = 0
        self.kept_share_full = np.zeros(n_ev)
        for e in range(n_ev):
            ks = order[ev_ptr[e]:ev_ptr[e + 1]]
            seg_lo, seg_hi, mem_ptr, members, nbad = _event_segments(
                ks, problem.station, self.run_ptr, self.run_start, self.run_end, L, T, n_series)
            n_seg = len(seg_lo)
            M0, v0, q0 = Mk[ks].sum(0), vk[ks].sum(0), qk[ks].sum()
            if far_mode:
                V0, F0 = Vk[ks].sum(0), fk[ks].sum()
                bb, dd, kk = far_coeffs(np.diag(M0)[None], v0[None], q0, V0[None], F0, min_far)
                b_full, D_full, k_full = bb[0], float(dd[0]), float(kk[0])
            else:
                b_full, D_full = solve_bd(M0, v0, q0, len(ks), p)
                k_full = 1.0
            self.kept_share_full[e] = D_full / q0 if q0 > 0 else 0.0
            Nfull[e] = (B[e, 0] - (b_full @ B[e, 1:] if p else 0.0)) * k_full
            seg_b = np.tile(b_full, (n_seg, 1)) if p else np.zeros((n_seg, 0))
            seg_D = np.full(n_seg, D_full)
            seg_k = np.full(n_seg, k_full)
            has = np.flatnonzero(nbad > 0)
            if len(has):
                if far_mode:
                    st = mem_ptr[has]
                    Wf = np.diagonal(M0[None] - np.add.reduceat(Mk[members], st, axis=0),
                                     axis1=1, axis2=2)
                    seg_b[has], seg_D[has], seg_k[has] = far_coeffs(
                        Wf, v0[None] - np.add.reduceat(vk[members], st, axis=0),
                        q0 - np.add.reduceat(qk[members], st),
                        V0[None] - np.add.reduceat(Vk[members], st, axis=0),
                        F0 - np.add.reduceat(fk[members], st), min_far)
                else:
                    seg_b[has], seg_D[has] = _solve_bd_batch(
                        M0, v0, q0, Mk, vk, qk, members, mem_ptr[has], len(ks), nbad[has], p)
            length = np.where((nbad > 0) & (seg_D > 0), seg_hi - seg_lo + L - 1, 0)
            off = np.where(length > 0, np.cumsum(length) - length, -1).astype(np.int64)
            plan.append((seg_lo, seg_hi, mem_ptr, members, seg_b, seg_D, off, int(length.sum()),
                         seg_k))
            total += int(length.sum())
            if total > budget:
                raise MemoryError("segments exceed segment_budget_gb; shorten the record or raise "
                                  "the budget")
        self.timings["segments"] = clock() - t0
        t0 = clock()
        self.R = np.empty(total)
        seg_ptr, used = [0], 0
        for e, (seg_lo, seg_hi, mem_ptr, members, seg_b, seg_D, off, need, seg_k) in enumerate(plan):
            _fill_event(B[e], self.U, problem.station, A, seg_lo, seg_hi, off, seg_b,
                        mem_ptr, members, L, self.R[used:used + need])
            if far_mode:                                   # scale each segment's stack by kappa
                for m in np.flatnonzero(off >= 0):
                    a0 = used + off[m]
                    self.R[a0:a0 + seg_hi[m] - seg_lo[m] + L - 1] *= seg_k[m]
            plan[e] = (seg_lo, seg_hi, np.where(seg_D > 0, np.where(off >= 0, off + used, off), -2),
                       seg_D)
            used += need
            seg_ptr.append(seg_ptr[-1] + len(seg_lo))
        del B
        self.Nfull = Nfull
        self.seg_ptr = np.asarray(seg_ptr, dtype=np.int64)
        self.seg_lo = np.concatenate([x[0] for x in plan]).astype(np.int64)
        self.seg_hi = np.concatenate([x[1] for x in plan]).astype(np.int64)
        self.seg_off = np.concatenate([x[2] for x in plan]).astype(np.int64)
        self.seg_D = np.concatenate([x[3] for x in plan])
        del plan
        self.timings["fill"] = clock() - t0
        t0 = clock()

        # 4. noise color: AR(p) fitted to the combined estimate on random windows
        self.ar = np.zeros(0) if ar is None else np.asarray(ar, dtype=np.float64)
        if ar is None and ar_order > 0:
            rng = np.random.default_rng(seed)
            ends = self.random_ends(n_ar_windows, rng)
            y = self.estimate(ends)[0]
            y = y[np.isfinite(y).all(1)]
            gam = np.array([np.mean((y[:, j:] * y[:, :L - j]).sum(1)) / L for j in range(ar_order + 1)])
            Tm = np.array([[gam[abs(i - j)] for j in range(ar_order)] for i in range(ar_order)])
            self.ar = np.linalg.solve(Tm, gam[1:])

        self.timings["noise_fit"] = clock() - t0
        t0 = clock()
        # 5. templates and per-event score series for every window end
        (self.H, rr, rL, al, be, ga, ei, ew) = _templates(L, self.taus_hours, self.ar, mode)
        self.Z = np.zeros((n_ev, T - L + 1, len(self.taus_hours)), dtype=score_dtype)
        self.Dend = np.zeros((n_ev, T - L + 1))
        _pmf_scores(self.Nfull, self.R, self.seg_ptr, self.seg_lo, self.seg_hi, self.seg_off,
                    self.seg_D, L, rr, rL, al, be, ga, ei, ew, self.Z, self.Dend)
        self.timings["scores"] = clock() - t0
        self.mu = None
        self.sd = None

    # ------------------------------------------------------------------ windows
    def random_ends(self, n, rng):
        return random_window_ends(self.problem.n_epochs, n, self.problem.n_events, self.L, rng,
                                  self.forbidden, lookback=self.lookback)

    @property
    def lookback(self):
        return int(np.ceil(self.sidereal_days * REPEAT_S / DT)) + 2

    def estimate(self, ends):
        """Combined slip estimate A(t) for each window (after window preprocessing), the
        per-epoch standard error under white noise, and sum of D."""
        ends = np.ascontiguousarray(np.atleast_2d(ends), dtype=np.int64)
        K = ends.shape[0]
        num = np.zeros((K, self.L))
        dsum = np.zeros(K)
        _pmf_windows(self.Nfull, self.R, self.seg_ptr, self.seg_lo, self.seg_off, self.seg_D,
                     ends, self.L, num, dsum)
        with np.errstate(divide="ignore", invalid="ignore"):
            y = num / dsum[:, None]
            se = 1.0 / np.sqrt(dsum)
        y = y - y.mean(axis=1, keepdims=True)
        if self.mode == "linear":
            tc = np.arange(self.L) - (self.L - 1) / 2
            y = y - (y @ tc)[:, None] / (tc @ tc) * tc
        return y, se, dsum

    def raw_scores(self, ends):
        """Unstandardized score per tau: sum_e score_e / sqrt(sum_e D_e)."""
        ends = np.ascontiguousarray(np.atleast_2d(ends), dtype=np.int64)
        K = ends.shape[0]
        out = np.zeros((K, len(self.taus_hours)))
        dsum = np.zeros(K)
        _pmf_lookup(self.Z, self.Dend, ends, self.L, out, dsum)
        with np.errstate(divide="ignore", invalid="ignore"):
            return out / np.sqrt(dsum)[:, None], dsum

    def calibrate(self, n=200_000, seed=1):
        """Null mean and spread of each tau's score, from random windows."""
        z, d = self.raw_scores(self.random_ends(n, np.random.default_rng(seed)))
        z = z[d > 0]
        self.mu, self.sd = z.mean(0), z.std(0)
        return self

    def statistic(self, ends, chunk=1_000_000):
        """Z = max over tau of standardized scores, and the best tau index, per window."""
        if self.mu is None:
            self.calibrate()
        ends = np.atleast_2d(ends)
        Zmax = np.empty(len(ends))
        arg = np.empty(len(ends), dtype=np.int64)
        for i in range(0, len(ends), chunk):
            z, d = self.raw_scores(ends[i:i + chunk])
            zs = (z - self.mu) / self.sd
            zs[d <= 0] = -np.inf
            Zmax[i:i + chunk] = zs.max(1)
            arg[i:i + chunk] = zs.argmax(1)
        return Zmax, arg

    def null(self, n=1_000_000, seed=2, chunk=1_000_000):
        rng = np.random.default_rng(seed)
        out = []
        for i in range(0, n, chunk):
            out.append(self.statistic(self.random_ends(min(chunk, n - i), rng))[0])
        return np.concatenate(out)

    def test(self, ends, n_null=1_000_000, seed=2):
        """Statistic, best tau and p-value for the given windows (e.g. the real events)."""
        Zmax, arg = self.statistic(ends)
        nullZ = np.sort(self.null(n_null, seed))
        n_ge = len(nullZ) - np.searchsorted(nullZ, Zmax, side="left")
        p = (1 + n_ge) / (1 + len(nullZ))
        return {"Z": Zmax, "tau_hours": self.taus_hours[arg], "p": p, "null": nullZ}
