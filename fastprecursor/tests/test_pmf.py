"""Correctness tests for the projected matched filter.   Run:  python -m tests.test_pmf"""
import numpy as np

from fastprecursor.core import FastStacker, StackProblem
from fastprecursor.pmf import PMF, nuisance_basis, random_window_ends, solve_bd
from fastprecursor.synthetic import make_realistic


def direct(pmf, g, s, C, ends_row):
    """Straightforward per-window GLS: loop over events and stations, solve directly."""
    prob, L, p = pmf.problem, pmf.L, C.shape[2]
    Wd = 1.0 / np.stack([s, s], 1) ** 2
    num, dsum = np.zeros(L), 0.0
    for e in range(prob.n_events):
        end = ends_row[e]
        if end < 0:
            continue
        ks = np.flatnonzero(prob.event == e)
        win = {k: np.asarray(pmf.U[prob.station[k], end - L:end], dtype=np.float64) for k in ks}
        pres = [k for k in ks if not np.isnan(win[k]).any()]
        M = sum((C[k].T * Wd[k]) @ C[k] for k in pres) if pres else np.zeros((p, p))
        v = sum((C[k].T * Wd[k]) @ g[k] for k in pres) if pres else np.zeros(p)
        q = sum(g[k] @ (Wd[k] * g[k]) for k in pres) if pres else 0.0
        b, D = solve_bd(np.atleast_2d(M) if p else M, np.atleast_1d(v) if p else v, q, len(pres), p)
        if D <= 0:
            continue
        for k in pres:
            num += win[k] @ (Wd[k] * (g[k] - C[k] @ b))
        dsum += D
    return num, dsum


def direct_far(pmf, g, s, far, ends_row, min_far=3):
    """Far-field reference done the slow way: per window, subtract the inverse-variance mean
    of the complete reference series from every complete series, stack, scale by kappa."""
    prob, L = pmf.problem, pmf.L
    Wd = 1.0 / np.stack([s, s], 1) ** 2
    num, dsum = np.zeros(L), 0.0
    for e in range(prob.n_events):
        end = ends_row[e]
        if end < 0:
            continue
        ks = np.flatnonzero(prob.event == e)
        win = {k: np.asarray(pmf.U[prob.station[k], end - L:end], dtype=np.float64) for k in ks}
        pres = [k for k in ks if not np.isnan(win[k]).any()]
        fp = [k for k in pres if far[k]]
        if len(fp) < min_far:
            continue
        Wf = sum(Wd[k] for k in fp)
        c = sum(Wd[k] * win[k] for k in fp) / Wf
        V = sum(Wd[k] * g[k] for k in pres)
        Vfar = sum(Wd[k] * g[k] for k in fp)
        q = sum(g[k] @ (Wd[k] * g[k]) for k in pres)
        qp = q - (V * Vfar / Wf).sum()
        r = q - 2 * (V * Vfar / Wf).sum() + (V ** 2 / Wf).sum()
        if qp <= 1e-9 * q or r <= 0:
            continue
        for k in pres:
            num += (qp / r) * ((win[k] - c) @ (Wd[k] * g[k]))
        dsum += qp ** 2 / r
    return num, dsum


def _far_mask(prob, info):
    """Reference series for tests: the farther half of each event's stations."""
    d = np.hypot(info["xy"][:, 0], info["xy"][:, 1])
    far = np.zeros(len(d), dtype=bool)
    for e in range(prob.n_events):
        ks = np.flatnonzero(prob.event == e)
        far[ks] = d[ks] > np.median(d[ks])
    return far


def _problem(seed, gaps=0.4, dtype=np.float32, **kw):
    return make_realistic(n_events=5, n_series=60, n_days=20, seed=seed, gaps_per_day=gaps,
                          dtype=dtype, **kw)


def test_window_sampler():
    rng = np.random.default_rng(0)
    T, L, lb, af = 3000, 100, 50, 20
    fb = [np.array([500, 520, 2900]), np.array([], dtype=int), np.array([150])]
    ends = random_window_ends(T, 100_000, 3, L, rng, fb, lookback=lb, after=af)
    for e in range(3):
        allowed = {x for x in range(L, T + 1) if not any(x - L - lb <= q < x + af for q in fb[e])}
        assert set(np.unique(ends[:, e])) == allowed


def test_fast_equals_direct():
    prob, info = _problem(1)
    fb = [np.array([x]) for x in info["event_ends"]]
    for nuis in ("none", "uniform", "gradient"):
        C = nuisance_basis(len(prob.event), nuis, info["xy"])
        for ar_order, mode in ((0, "mean"), (1, "mean"), (2, "linear")):
            pmf = PMF(prob, info["g"], info["s"], xy=info["xy"], nuisance=nuis, ar_order=ar_order,
                      mode=mode, forbidden=fb, sidereal_days=3, n_ar_windows=200)
            ends = pmf.random_ends(25, np.random.default_rng(2))
            ends = np.vstack([info["event_ends"][None, :], ends])
            y, _, dsum = pmf.estimate(ends)
            z, d2 = pmf.raw_scores(ends)
            for i, row in enumerate(ends):
                num, ds = direct(pmf, info["g"], info["s"], C, row)
                assert np.isclose(ds, dsum[i], rtol=1e-9) and np.isclose(ds, d2[i], rtol=1e-9)
                if ds == 0:
                    continue
                yd = num / ds - (num / ds).mean()
                if mode == "linear":
                    tc = np.arange(pmf.L) - (pmf.L - 1) / 2
                    yd = yd - (yd @ tc) / (tc @ tc) * tc
                scale = np.abs(yd).max()
                assert np.abs(y[i] - yd).max() <= 1e-8 * scale, (nuis, ar_order, mode)
                zd = pmf.H @ num / np.sqrt(ds)            # direct template dot products
                assert np.allclose(z[i], zd, rtol=1e-7, atol=1e-9 * np.abs(zd).max()), (nuis, mode)


def test_far_fast_equals_direct():
    prob, info = _problem(1, gaps=0.1)
    far = _far_mask(prob, info)
    fb = [np.array([x]) for x in info["event_ends"]]
    for ar_order, mode, sid in ((0, "mean", 3), (1, "mean", 0), (2, "linear", 3)):
        pmf = PMF(prob, info["g"], info["s"], nuisance="far", far=far, ar_order=ar_order, mode=mode,
                  forbidden=fb, sidereal_days=sid, n_ar_windows=200)
        ends = pmf.random_ends(25, np.random.default_rng(2))
        ends = np.vstack([info["event_ends"][None, :], ends])
        y, _, dsum = pmf.estimate(ends)
        z, d2 = pmf.raw_scores(ends)
        n_used = 0
        for i, row in enumerate(ends):
            num, ds = direct_far(pmf, info["g"], info["s"], far, row)
            assert np.isclose(ds, dsum[i], rtol=1e-9) and np.isclose(ds, d2[i], rtol=1e-9)
            if ds == 0:
                continue
            n_used += 1
            yd = num / ds - (num / ds).mean()
            if mode == "linear":
                tc = np.arange(pmf.L) - (pmf.L - 1) / 2
                yd = yd - (yd @ tc) / (tc @ tc) * tc
            assert np.abs(y[i] - yd).max() <= 1e-8 * np.abs(yd).max(), (ar_order, mode)
            zd = pmf.H @ num / np.sqrt(ds)
            assert np.allclose(z[i], zd, rtol=1e-7, atol=1e-9 * np.abs(zd).max()), (ar_order, mode)
        assert n_used > 20


def test_far_variance_equals_D():
    """Under white station noise the scaled stack has variance D (as for GLS)."""
    prob, info = make_realistic(n_events=5, n_series=60, n_days=12, seed=12, gaps_per_day=0.0,
                                dtype=np.float64)
    far = _far_mask(prob, info)
    rng = np.random.default_rng(13)
    U = rng.standard_normal(prob.U.shape) * info["s"][:, None, None]
    pr = StackProblem(U=U, station=prob.station, event=prob.event, weight=prob.weight)
    pmf = PMF(pr, info["g"], info["s"], nuisance="far", far=far, ar=[], sidereal_days=0)
    for e in range(prob.n_events):
        D = pmf.Dend[e, 0]
        if D <= 0:
            continue
        x = pmf.Nfull[e]
        assert abs(x.var() / D - 1) < 0.06, (e, x.var() / D)


def test_blind_to_common_mode():
    prob, info = _problem(3, gaps=0.2, dtype=np.float64)
    fb = [np.array([x]) for x in info["event_ends"]]
    rng = np.random.default_rng(4)
    T = prob.n_epochs
    U_cm = prob.U.copy()
    U_gr = prob.U.copy()
    for e in range(prob.n_events):
        ks = np.flatnonzero(prob.event == e)
        c = np.cumsum(rng.standard_normal((T, 2)), axis=0) * 2e-3      # large network-wide noise
        U_cm[ks] += c
        x, y = info["xy"][ks, 0] / 500, info["xy"][ks, 1] / 500
        U_gr[ks] += c[None] * (1 + 0.8 * x - 0.5 * y)[:, None, None]  # with a spatial gradient
    ends = None
    far = _far_mask(prob, info)
    for nuis, Ux, should_match in (("uniform", U_cm, True), ("gradient", U_gr, True),
                                   ("far", U_cm, True), ("far", U_gr, False),
                                   ("uniform", U_gr, False), ("none", U_cm, False)):
        base = PMF(prob, info["g"], info["s"], xy=info["xy"], nuisance=nuis, ar=[0.3], forbidden=fb,
                   far=far)
        noisy = PMF(StackProblem(U=Ux, station=prob.station, event=prob.event, weight=prob.weight),
                    info["g"], info["s"], xy=info["xy"], nuisance=nuis, ar=[0.3], forbidden=fb,
                    far=far)
        if ends is None:
            ends = base.random_ends(200, np.random.default_rng(5))
        y0 = base.estimate(ends)[0]
        y1 = noisy.estimate(ends)[0]
        ok = np.isfinite(y0).all(1)
        diff = np.abs(y1[ok] - y0[ok]).max() / np.abs(y0[ok]).max()
        assert (diff < 1e-8) == should_match, (nuis, diff)


def test_unbiased_response():
    prob, info = make_realistic(n_events=5, n_series=60, n_days=30, seed=6, gaps_per_day=0.0,
                                dtype=np.float64)
    rng = np.random.default_rng(7)
    T, L = prob.n_epochs, prob.window
    U = np.repeat(rng.uniform(-0.5, 0.5, (len(prob.event), 1, 2)), T, axis=1)   # no noise
    tau = 15.6
    A = np.exp(-(np.arange(24)[::-1]) / tau)                                   # last 2 h
    # windows far enough apart that no injection reaches a later window's filter look-back
    ends = np.array([[8 * 288 + 37 * e + 2200 * j for e in range(prob.n_events)] for j in range(3)])
    for row in ends:
        for e, end in enumerate(row):
            ks = np.flatnonzero(prob.event == e)
            U[ks, end - 24:end, :] += A[None, :, None] * info["g"][ks][:, None, :] * 0.01
    pr = StackProblem(U=U, station=prob.station, event=prob.event, weight=prob.weight)
    far = _far_mask(prob, info)
    for nuis in ("none", "uniform", "gradient", "far"):
        pmf = PMF(pr, info["g"], info["s"], xy=info["xy"], nuisance=nuis, ar=[], sidereal_days=5,
                  far=far)
        y = pmf.estimate(ends)[0]
        truth = np.zeros(L)
        truth[-24:] = 0.01 * A
        truth -= truth.mean()
        assert np.abs(y - truth[None]).max() < 1e-9 * np.abs(truth).max(), nuis


def test_paper_stack_is_special_case():
    prob, info = _problem(8)
    pmf = PMF(prob, info["g"], info["s"], nuisance="none", sidereal_days=0, ar=[])
    v1 = FastStacker(prob)
    ends = pmf.random_ends(50, np.random.default_rng(9))
    y, _, dsum = pmf.estimate(ends)
    S, _ = v1.stacks(ends, "mean")
    num = y * dsum[:, None]
    assert np.abs(num - S).max() <= 1e-9 * np.abs(S).max()


def test_end_to_end_injection():
    prob, info = _problem(10, gaps=0.1)
    fb = [np.array([x]) for x in info["event_ends"]]
    pmf0 = PMF(prob, info["g"], info["s"], xy=info["xy"], nuisance="uniform", ar=[0.2], forbidden=fb)
    rng = np.random.default_rng(11)
    ends = pmf0.random_ends(1, rng)
    A = np.exp(-(np.arange(24)[::-1]) / 15.6)
    U = prob.U.astype(np.float64)
    a = 0.004
    for e, end in enumerate(ends[0]):
        ks = np.flatnonzero(prob.event == e)
        U[ks, end - 24:end, :] += a * A[None, :, None] * info["g"][ks][:, None, :]
    pmf1 = PMF(StackProblem(U=U, station=prob.station, event=prob.event, weight=prob.weight),
               info["g"], info["s"], xy=info["xy"], nuisance="uniform", ar=[0.2], forbidden=fb)
    z0, d0 = pmf0.raw_scores(ends)
    z1, d1 = pmf1.raw_scores(ends)
    shape = np.zeros(pmf0.L)
    shape[-24:] = A
    predicted = z0[0] + a * (pmf0.H @ shape) * np.sqrt(d0[0])     # sum_e D_e (h.A) / sqrt(sum D)
    assert np.isclose(d0[0], d1[0])
    assert np.allclose(z1[0], predicted, rtol=1e-5), (z1[0], predicted)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok  {name}")
    print("all tests passed")
