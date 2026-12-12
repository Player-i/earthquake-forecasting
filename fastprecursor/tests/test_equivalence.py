"""Check that the fast engine reproduces the reference implementation exactly.

Run:  python -m tests.test_equivalence      (from the project folder)
"""
import numpy as np

from fastprecursor.core import (MODES, FastStacker, draw_random_ends, preprocess,
                                reference_stacks, reference_stacks_vectorized, window_stats)
from fastprecursor.synthetic import make_problem


def _close(a, b, rtol=1e-9):
    scale = max(np.abs(a).max(), np.abs(b).max(), 1e-300)
    return np.abs(a - b).max() <= rtol * scale


def test_preprocess_is_linear():
    rng = np.random.default_rng(1)
    a, b = rng.standard_normal((2, 5, 576))
    for mode in MODES:
        assert np.allclose(preprocess(a + b, mode), preprocess(a, mode) + preprocess(b, mode))


def test_random_ends_avoid_earthquakes():
    rng = np.random.default_rng(2)
    quakes = np.array([1000, 5000, 9000])
    ends = draw_random_ends(12000, 2000, 7, 576, rng, forbidden=quakes, post_buffer=288)
    for q in quakes:
        assert not np.any((ends - 576 <= q) & (q < ends + 288))
    assert ends.min() >= 576 and ends.max() <= 12000


def test_fast_matches_reference():
    # small problem with many gaps, so the exclusion path is exercised hard
    prob, ev_ends = make_problem(n_events=6, n_series=60, n_epochs=6000, seed=3,
                                 gaps_per_day=0.6, precursor_mm=2.0)
    full = FastStacker(prob)                               # gap-corrected segments for all events
    engines = [full,
               FastStacker(prob, segment_budget_gb=0.0),   # per-window corrections for all events
               FastStacker(prob, segment_budget_gb=full.R.nbytes / 2e9)]  # a mix of both paths
    assert engines[0].use_seg.all() and not engines[1].use_seg.any()
    assert 0 < engines[2].use_seg.sum() < prob.n_events
    rng = np.random.default_rng(4)
    ends = draw_random_ends(prob.n_epochs, 40, prob.n_events, prob.window, rng,
                            forbidden=ev_ends)
    ends[3, 2] = -1                      # skipping an event must also match
    ends = np.vstack([ev_ends[None, :], ends])   # row 0 is the real-event stack
    sizes = np.bincount(prob.event, minlength=prob.n_events)
    considered = int(((ends >= 0) * sizes[None, :]).sum())
    for mode in MODES:
        S_ref, n_ref = reference_stacks(prob, ends, mode)
        S_vec, n_vec = reference_stacks_vectorized(prob, ends, mode)
        assert np.array_equal(n_ref, n_vec) and _close(S_ref, S_vec), mode
        st_ref = window_stats(S_ref)
        for fast in engines:
            S_fast, n_fast = fast.stacks(ends, mode)
            assert np.array_equal(n_ref, n_fast), mode
            assert _close(S_ref, S_fast), (mode, np.abs(S_ref - S_fast).max())
            st_fast = window_stats(S_fast)
            assert np.array_equal(st_ref["mono"], st_fast["mono"]), mode
            for key in ("last", "r", "snr"):
                assert np.allclose(st_ref[key], st_fast[key], rtol=1e-7, equal_nan=True), (mode, key)
    assert n_ref.sum() < considered, "test data should contain incomplete windows"


def test_random_test_wrapper():
    prob, ev_ends = make_problem(n_events=5, n_series=40, n_epochs=5000, seed=5)
    fast = FastStacker(prob)
    rng = np.random.default_rng(6)
    ends = draw_random_ends(prob.n_epochs, 300, prob.n_events, prob.window, rng, forbidden=ev_ends)
    res = fast.random_test(ends, mode="mean", chunk=64)
    S, _ = fast.stacks(ends, "mean")
    st = window_stats(S)
    assert np.allclose(res["r"], st["r"], equal_nan=True)
    assert np.array_equal(res["passed"], (st["r"] > 1.82) & st["mono"])


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok  {name}")
    print("all tests passed")
