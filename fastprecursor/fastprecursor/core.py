"""
Fast, exact engine for the GPS precursor stack of Bletery & Nocquet (2023, Science):

    S(t) = sum_i sum_j  u_ij(t) . g_ij / s_ij**2

    u_ij(t)  horizontal displacement (east, north) of station j in the window before event i
    g_ij     horizontal displacement at j for unit precursory slip on event i's fault
    s_ij     noise amplitude of station j

Two engines compute the same numbers:

    reference_stacks()   straightforward loops: one window, one station series at a time
    FastStacker          the fast engine

Why the fast engine is fast
---------------------------
1. Linearity. The stack is a weighted sum, so all stations of one event can be
   collapsed into a single projected series P_e(tau) = sum_j w_j . u_j(tau) once,
   over the whole record. A window of the stack then costs one read per event
   instead of one read per station (90 instead of ~3,000 for the paper's data).
2. Exact exclusion of incomplete windows. A station whose window has a gap is
   excluded, as in the paper. P_e is built with gaps zero-filled, so excluding a
   station means subtracting its own zero-filled window. Gap checks are a binary
   search over that station's gap list, not a scan of the window.
3. Preprocessing after summing. Removing the window start, mean or linear trend
   is linear, so applying it to the summed window equals applying it to every
   station first (all included windows are gap-free).
4. Compiled kernels (numba), parallel over random windows, and batched statistics.
5. Gap-corrected segments (FastStacker._build_segments): the excluded set only changes at
   gap edges, so P_e minus the excluded stations is stored once per segment and each
   window becomes a single contiguous read. Step 2 remains as the fallback when the
   segments for an event exceed the memory budget.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

try:
    from numba import njit, prange
except ImportError as exc:  # pragma: no cover
    raise ImportError("fastprecursor needs numba: pip install numba") from exc

EPOCHS_PER_HOUR = 12          # 5-minute sampling
WINDOW_48H = 48 * EPOCHS_PER_HOUR   # 576 epochs
MODES = ("none", "start", "mean", "linear")


# --------------------------------------------------------------------------- data model
@dataclass
class StackProblem:
    """Everything the stack needs.

    U        (n_stations, n_epochs, 2) east/north displacement in meters on a regular
             5-minute grid, NaN where there is no solution. float32 or float64. Can be a
             numpy memmap.
    station  (n_series,) row of U used by each station-event series
    event    (n_series,) event index of each series (0..n_events-1)
    weight   (n_series, 2) g_ij / s_ij**2 for each series
    window   epochs per window (576 = 48 h)
    """
    U: np.ndarray
    station: np.ndarray
    event: np.ndarray
    weight: np.ndarray
    window: int = WINDOW_48H

    def __post_init__(self):
        self.station = np.ascontiguousarray(self.station, dtype=np.int64)
        self.event = np.ascontiguousarray(self.event, dtype=np.int64)
        self.weight = np.ascontiguousarray(self.weight, dtype=np.float64)
        if self.U.ndim != 3 or self.U.shape[2] != 2:
            raise ValueError("U must have shape (n_stations, n_epochs, 2)")
        if not (len(self.station) == len(self.event) == len(self.weight)):
            raise ValueError("station, event and weight must have one row per series")

    @property
    def n_events(self) -> int:
        return int(self.event.max()) + 1

    @property
    def n_epochs(self) -> int:
        return self.U.shape[1]


# --------------------------------------------------------------------------- preprocessing
def preprocess(x: np.ndarray, mode: str) -> np.ndarray:
    """Apply a linear per-window preprocessing along the last axis."""
    if mode == "none":
        return x
    if mode == "start":
        return x - x[..., :1]
    if mode == "mean":
        return x - x.mean(axis=-1, keepdims=True)
    if mode == "linear":
        n = x.shape[-1]
        t = np.arange(n, dtype=np.float64) - (n - 1) / 2.0
        slope = (x * t).sum(axis=-1, keepdims=True) / (t * t).sum()
        return x - x.mean(axis=-1, keepdims=True) - slope * t
    raise ValueError(f"mode must be one of {MODES}")


# --------------------------------------------------------------------------- statistics
def window_stats(S: np.ndarray, ma_len: int = 22, r_cut: int = 24, std_cut: int = 22,
                 mono_len: int = 23, keep_ma: bool = False) -> dict:
    """Statistics of the paper, for one stack (L,) or many stacks (K, L).

    ma       trailing moving average over ma_len samples (22 x 5 min = 1 h 50 min)
    last     last moving-average value (ends at the last epoch before the quake)
    r        last / max(ma) over [-48 h, -2 h]          (r_cut = 24 epochs = 2 h)
    snr      last / std(ma) over [-48 h, -1 h 50 min]   (std_cut = 22 epochs)
    mono     the last mono_len ma values increase strictly
    """
    S = np.atleast_2d(np.asarray(S, dtype=np.float64))
    K, L = S.shape
    c = np.zeros((K, L + 1))
    np.cumsum(S, axis=1, out=c[:, 1:])
    ma = (c[:, ma_len:] - c[:, :-ma_len]) / ma_len          # ma[:, j] ends at sample j + ma_len - 1
    last = ma[:, -1]
    j_r = L - r_cut - (ma_len - 1)                           # index of t = -2 h in ma
    j_s = L - std_cut - (ma_len - 1)                         # index of t = -1 h 50 min in ma
    peak = ma[:, : j_r + 1].max(axis=1)
    noise = ma[:, : j_s + 1].std(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = last / peak
        snr = last / noise
    mono = np.all(np.diff(ma[:, -mono_len:], axis=1) > 0, axis=1)
    out = {"last": last, "r": r, "snr": snr, "mono": mono}
    if keep_ma:
        out["ma"] = ma
    return out


# --------------------------------------------------------------------------- window ends
def draw_random_ends(n_epochs: int, n_samples: int, n_events: int, window: int,
                     rng: np.random.Generator, forbidden=None, post_buffer: int = 288,
                     max_tries: int = 100) -> np.ndarray:
    """Random window ends, one per event per sample, drawn independently.

    A window covers epochs [end - window, end). If `forbidden` epochs are given
    (earthquake origin epochs), windows that contain one, or are followed by one
    within post_buffer epochs, are redrawn, so no window precedes an earthquake.
    """
    ends = rng.integers(window, n_epochs + 1, size=(n_samples, n_events))
    if forbidden is None or len(forbidden) == 0:
        return ends
    fb = np.sort(np.asarray(forbidden, dtype=np.int64))
    for _ in range(max_tries):
        i = np.searchsorted(fb, ends - window, side="left")
        hit = (i < len(fb)) & (fb[np.minimum(i, len(fb) - 1)] < ends + post_buffer)
        if not hit.any():
            return ends
        ends[hit] = rng.integers(window, n_epochs + 1, size=int(hit.sum()))
    raise RuntimeError("could not draw windows that avoid all forbidden epochs")


# --------------------------------------------------------------------------- reference engine
def reference_stacks(problem: StackProblem, ends: np.ndarray, mode: str = "mean"):
    """Straightforward implementation: loop over windows, events and station series.

    ends: (K, n_events) window end epochs; a negative value skips that event.
    Returns (S (K, L) float64, n_included (K,) int).
    """
    ends = np.atleast_2d(ends)
    L = problem.window
    K, n_ev = ends.shape
    by_event = [np.flatnonzero(problem.event == e) for e in range(n_ev)]
    S = np.zeros((K, L))
    n_incl = np.zeros(K, dtype=np.int64)
    for s in range(K):
        for e in range(n_ev):
            end = ends[s, e]
            if end < 0:
                continue
            for k in by_event[e]:
                win = np.asarray(problem.U[problem.station[k], end - L:end, :], dtype=np.float64)
                if np.isnan(win).any():          # incomplete window: station excluded
                    continue
                S[s] += problem.weight[k] @ preprocess(win.T, mode)
                n_incl[s] += 1
    return S, n_incl


def reference_stacks_vectorized(problem: StackProblem, ends: np.ndarray, mode: str = "mean"):
    """A strong pure-NumPy baseline: per window and event, all stations at once.

    Still reads every station's window (no collapse across stations). It projects
    before preprocessing, which is equivalent because both steps are linear.
    """
    ends = np.atleast_2d(ends)
    L = problem.window
    K, n_ev = ends.shape
    by_event = [np.flatnonzero(problem.event == e) for e in range(n_ev)]
    rows_by_event = [problem.station[ks] for ks in by_event]
    S = np.zeros((K, L))
    n_incl = np.zeros(K, dtype=np.int64)
    for s in range(K):
        for e in range(n_ev):
            end = ends[s, e]
            if end < 0:
                continue
            win = np.asarray(problem.U[rows_by_event[e], end - L:end, :], dtype=np.float64)
            ok = ~np.isnan(win).any(axis=(1, 2))
            S[s] += np.einsum("klc,kc->l", win[ok], problem.weight[by_event[e][ok]])
            n_incl[s] += int(ok.sum())
    return preprocess(S, mode), n_incl


# --------------------------------------------------------------------------- compiled kernels
@njit(parallel=True, cache=True)
def _event_projections(U, ev_ptr, ev_series, series_station, weight, P):
    n_ev, T = P.shape
    for e in prange(n_ev):
        for idx in range(ev_ptr[e], ev_ptr[e + 1]):
            k = ev_series[idx]
            st = series_station[k]
            we = weight[k, 0]
            wn = weight[k, 1]
            for t in range(T):
                x = U[st, t, 0]
                y = U[st, t, 1]
                v = 0.0
                if x == x:
                    v += we * x
                if y == y:
                    v += wn * y
                P[e, t] += v


@njit(cache=True, inline="always")
def _has_gap(run_start, run_end, lo, hi, a, b):
    """True if any gap run [run_start, run_end) in lo..hi overlaps the window [a, b)."""
    i = lo
    j = hi
    while i < j:                      # first run whose end is after a
        m = (i + j) // 2
        if run_end[m] <= a:
            i = m + 1
        else:
            j = m
    return i < hi and run_start[i] < b


@njit(cache=True)
def _fill_segments(P_e, U, series_station, weight, seg_lo, seg_hi, seg_off,
                   mem_ptr, members, L, R):
    """R for each segment = P_e minus the zero-filled projections of its incomplete series."""
    for m in range(len(seg_lo)):
        off = seg_off[m]
        if off < 0:
            continue
        a0 = seg_lo[m] - L
        n = seg_hi[m] - seg_lo[m] + L - 1
        for t in range(n):
            R[off + t] = P_e[a0 + t]
        for q in range(mem_ptr[m], mem_ptr[m + 1]):
            k = members[q]
            st = series_station[k]
            we = weight[k, 0]
            wn = weight[k, 1]
            for t in range(n):
                x = U[st, a0 + t, 0]
                y = U[st, a0 + t, 1]
                v = 0.0
                if x == x:
                    v += we * x
                if y == y:
                    v += wn * y
                R[off + t] -= v


@njit(parallel=True, cache=True)
def _stack_windows(P, U, run_ptr, run_start, run_end, ev_ptr, ev_series, series_station, weight,
                   use_seg, seg_ptr, seg_lo, seg_off, seg_nbad, R, ends, L, out, n_incl):
    K, n_ev = ends.shape
    for s in prange(K):
        cnt = 0
        for e in range(n_ev):
            end = ends[s, e]
            if end < 0:
                continue
            a = end - L
            if use_seg[e]:
                # segment of window ends that contains `end`: one read, no corrections
                i = seg_ptr[e]
                j = seg_ptr[e + 1]
                while j - i > 1:
                    m = (i + j) // 2
                    if seg_lo[m] <= end:
                        i = m
                    else:
                        j = m
                cnt += ev_ptr[e + 1] - ev_ptr[e] - seg_nbad[i]
                off = seg_off[i]
                if off < 0:
                    for t in range(L):
                        out[s, t] += P[e, a + t]
                else:
                    base = off + end - seg_lo[i]
                    for t in range(L):
                        out[s, t] += R[base + t]
                continue
            for t in range(L):
                out[s, t] += P[e, a + t]
            for idx in range(ev_ptr[e], ev_ptr[e + 1]):
                k = ev_series[idx]
                st = series_station[k]
                if _has_gap(run_start, run_end, run_ptr[st], run_ptr[st + 1], a, end):
                    we = weight[k, 0]                 # remove this station's zero-filled window
                    wn = weight[k, 1]
                    for t in range(L):
                        x = U[st, a + t, 0]
                        y = U[st, a + t, 1]
                        v = 0.0
                        if x == x:
                            v += we * x
                        if y == y:
                            v += wn * y
                        out[s, t] -= v
                else:
                    cnt += 1
        n_incl[s] = cnt


def _gap_runs(U):
    """Sorted gap runs [start, end) per station (an epoch is a gap if east or north is NaN)."""
    starts, stops, ptr = [], [], [0]
    for st in range(U.shape[0]):
        bad = np.isnan(np.asarray(U[st])).any(axis=1).astype(np.int8)
        d = np.diff(bad, prepend=np.int8(0), append=np.int8(0))
        s0 = np.flatnonzero(d == 1)
        s1 = np.flatnonzero(d == -1)
        starts.append(s0)
        stops.append(s1)
        ptr.append(ptr[-1] + len(s0))
    cat = lambda xs: np.concatenate(xs).astype(np.int64) if xs else np.zeros(0, np.int64)
    return np.asarray(ptr, dtype=np.int64), cat(starts), cat(stops)


# --------------------------------------------------------------------------- fast engine
class FastStacker:
    """Precompute once, then evaluate any number of windows quickly and exactly."""

    def __init__(self, problem: StackProblem, segment_budget_gb: float = 2.0):
        """segment_budget_gb: memory allowed for gap-corrected segments (step 5 below).
        Events that do not fit fall back to subtracting incomplete stations per window,
        which gives identical results, only slower."""
        self.problem = problem
        p = problem
        U = p.U
        if not (isinstance(U, np.ndarray) and U.flags.c_contiguous):
            U = np.ascontiguousarray(U)
        self.U = U
        n_ev = p.n_events
        order = np.argsort(p.event, kind="stable")
        self.ev_series = order.astype(np.int64)
        self.ev_ptr = np.zeros(n_ev + 1, dtype=np.int64)
        np.cumsum(np.bincount(p.event, minlength=n_ev), out=self.ev_ptr[1:])
        self.run_ptr, self.run_start, self.run_end = _gap_runs(U)
        self.P = np.zeros((n_ev, p.n_epochs))
        _event_projections(U, self.ev_ptr, self.ev_series, p.station, p.weight, self.P)
        self._build_segments(int(segment_budget_gb * 1e9 / 8))

    def _build_segments(self, budget_floats: int):
        """5. Gap-corrected segments.

        For one event, the set of stations excluded for gaps only changes at gap edges,
        so the range of possible window ends splits into segments with a fixed excluded
        set. For each segment with exclusions we store P_e minus those stations once;
        a window is then a single contiguous read whatever its gaps.
        """
        p, L, T = self.problem, self.problem.window, self.problem.n_epochs
        n_ev = p.n_events
        use_seg = np.zeros(n_ev, dtype=np.uint8)
        seg_ptr = [0]
        lo_all, off_all, nbad_all, R_parts = [], [], [], []
        used = 0
        for e in range(n_ev):
            ks = self.ev_series[self.ev_ptr[e]:self.ev_ptr[e + 1]]
            iv_lo, iv_hi, iv_k = [], [], []
            for k in ks:                    # window ends whose window touches each gap run
                st = p.station[k]
                a, b = self.run_ptr[st], self.run_ptr[st + 1]
                lo = np.maximum(self.run_start[a:b] + 1, L)
                hi = np.minimum(self.run_end[a:b] + L, T + 1)
                keep = lo < hi
                iv_lo.append(lo[keep]); iv_hi.append(hi[keep])
                iv_k.append(np.full(int(keep.sum()), k, dtype=np.int64))
            iv_lo = np.concatenate(iv_lo) if iv_lo else np.zeros(0, np.int64)
            iv_hi = np.concatenate(iv_hi) if iv_hi else np.zeros(0, np.int64)
            iv_k = np.concatenate(iv_k) if iv_k else np.zeros(0, np.int64)
            bps = np.unique(np.concatenate([[L, T + 1], iv_lo, iv_hi]))
            seg_lo, seg_hi = bps[:-1], bps[1:]
            n_seg = len(seg_lo)
            m0 = np.searchsorted(bps, iv_lo)
            m1 = np.searchsorted(bps, iv_hi)
            cnt = m1 - m0
            seg_of = np.repeat(m0, cnt) + (np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt))
            key = np.unique(seg_of * (len(p.event) + 1) + np.repeat(iv_k, cnt))
            mem_seg = key // (len(p.event) + 1)
            members = (key % (len(p.event) + 1)).astype(np.int64)
            nbad = np.bincount(mem_seg, minlength=n_seg).astype(np.int64)
            mem_ptr = np.zeros(n_seg + 1, dtype=np.int64)
            np.cumsum(nbad, out=mem_ptr[1:])
            length = np.where(nbad > 0, seg_hi - seg_lo + L - 1, 0)
            need = int(length.sum())
            if used + need > budget_floats:
                seg_ptr.append(seg_ptr[-1])          # fallback path for this event
                continue
            use_seg[e] = 1
            seg_off_local = np.where(nbad > 0, np.cumsum(length) - length, -1)
            R_e = np.empty(need)
            _fill_segments(self.P[e], self.U, p.station, p.weight, seg_lo, seg_hi,
                           seg_off_local, mem_ptr, members, L, R_e)
            lo_all.append(seg_lo)
            off_all.append(np.where(seg_off_local >= 0, seg_off_local + used, -1))
            nbad_all.append(nbad)
            R_parts.append(R_e)
            used += need
            seg_ptr.append(seg_ptr[-1] + n_seg)
        cat = lambda xs, dt: np.concatenate(xs).astype(dt) if xs else np.zeros(0, dt)
        self.use_seg = use_seg
        self.seg_ptr = np.asarray(seg_ptr, dtype=np.int64)
        self.seg_lo = cat(lo_all, np.int64)
        self.seg_off = cat(off_all, np.int64)
        self.seg_nbad = cat(nbad_all, np.int64)
        self.R = cat(R_parts, np.float64)

    def stacks(self, ends: np.ndarray, mode: str = "mean"):
        """Same output as reference_stacks: (S (K, L), n_included (K,))."""
        ends = np.ascontiguousarray(np.atleast_2d(ends), dtype=np.int64)
        K = ends.shape[0]
        L = self.problem.window
        out = np.zeros((K, L))
        n_incl = np.zeros(K, dtype=np.int64)
        _stack_windows(self.P, self.U, self.run_ptr, self.run_start, self.run_end,
                       self.ev_ptr, self.ev_series, self.problem.station, self.problem.weight,
                       self.use_seg, self.seg_ptr, self.seg_lo, self.seg_off, self.seg_nbad,
                       self.R, ends, L, out, n_incl)
        return preprocess(out, mode), n_incl

    def random_test(self, ends: np.ndarray, mode: str = "mean", chunk: int = 8192,
                    r_threshold: float = 1.82, **stat_kw) -> dict:
        """Statistics for many random windows, computed in chunks (stacks are not kept).

        Returns per-window arrays (last, r, snr, mono, n_included) and `passed`, the
        paper's criterion: r > r_threshold and the last 23 moving-average values rise.
        """
        ends = np.atleast_2d(ends)
        parts = []
        for i in range(0, ends.shape[0], chunk):
            S, n = self.stacks(ends[i:i + chunk], mode)
            st = window_stats(S, **stat_kw)
            st["n_included"] = n
            parts.append(st)
        res = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
        res["passed"] = (res["r"] > r_threshold) & res["mono"]
        return res
