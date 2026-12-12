"""Paper-scale benchmark: reference loop vs fast engine, on identical windows.

Default sizes match the paper: 90 events, 3,026 station series, 48 h windows at
5 min, 100,000 random windows. The reference is timed on --ref-samples windows and
scaled linearly to the full count (its cost per window is constant).

Run:  python -m bench.benchmark            (from the project folder)
"""
import argparse
import json
import time

import numpy as np

from fastprecursor.core import (FastStacker, draw_random_ends, reference_stacks,
                                reference_stacks_vectorized, window_stats)
from fastprecursor.synthetic import make_problem, EPOCHS_PER_DAY


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", type=int, default=90)
    ap.add_argument("--series", type=int, default=3026)
    ap.add_argument("--days", type=int, default=180)
    ap.add_argument("--samples", type=int, default=100_000)
    ap.add_argument("--ref-samples", type=int, default=200)
    ap.add_argument("--mode", default="mean")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="bench/results.json")
    a = ap.parse_args()

    t = time.perf_counter()
    prob, ev_ends = make_problem(n_events=a.events, n_series=a.series,
                                 n_epochs=a.days * EPOCHS_PER_DAY, seed=a.seed, precursor_mm=1.0)
    t_gen = time.perf_counter() - t
    rng = np.random.default_rng(a.seed + 1)
    ends = draw_random_ends(prob.n_epochs, a.samples, prob.n_events, prob.window, rng,
                            forbidden=ev_ends)
    print(f"synthetic data: {a.series} series, {a.events} events, {prob.n_epochs} epochs "
          f"({prob.U.nbytes / 1e9:.2f} GB), built in {t_gen:.1f} s")

    # ---- reference
    t = time.perf_counter()
    S_real_ref, n_real_ref = reference_stacks(prob, ev_ends[None, :], a.mode)
    t_ref_real = time.perf_counter() - t
    t = time.perf_counter()
    S_ref, n_ref = reference_stacks(prob, ends[: a.ref_samples], a.mode)
    t_ref = time.perf_counter() - t
    per_ref = t_ref / a.ref_samples
    t_ref_full = per_ref * a.samples
    t = time.perf_counter()
    S_vec, n_vec = reference_stacks_vectorized(prob, ends[: a.ref_samples], a.mode)
    per_vec = (time.perf_counter() - t) / a.ref_samples
    t_vec_full = per_vec * a.samples

    # ---- fast
    t = time.perf_counter()
    fast = FastStacker(prob)
    t_pre = time.perf_counter() - t
    t = time.perf_counter()
    fast.stacks(ends[:2], a.mode)                      # first call compiles (cached afterwards)
    t_jit = time.perf_counter() - t
    t = time.perf_counter()
    S_real_fast, n_real_fast = fast.stacks(ev_ends[None, :], a.mode)
    t_fast_real = time.perf_counter() - t
    t = time.perf_counter()
    res = fast.random_test(ends, a.mode)
    t_fast = time.perf_counter() - t

    # ---- check: same windows, same numbers
    S_chk, n_chk = fast.stacks(ends[: a.ref_samples], a.mode)
    scale = np.abs(S_ref).max()
    max_rel = float(np.abs(S_ref - S_chk).max() / scale)
    same_counts = bool(np.array_equal(n_ref, n_chk) and np.array_equal(n_real_ref, n_real_fast)
                       and np.array_equal(n_ref, n_vec))
    max_rel = max(max_rel, float(np.abs(S_ref - S_vec).max() / scale))
    real_rel = float(np.abs(S_real_ref - S_real_fast).max() / np.abs(S_real_ref).max())
    st_ref = window_stats(S_ref)
    st_chk = window_stats(S_chk)
    same_pass = bool(np.array_equal((st_ref["r"] > 1.82) & st_ref["mono"],
                                    (st_chk["r"] > 1.82) & st_chk["mono"]))
    real = window_stats(S_real_fast)
    incomplete = 1 - res["n_included"].sum() / (a.samples * a.series)

    speedup = t_ref_full / (t_pre + t_fast)
    speedup_vec = t_vec_full / (t_pre + t_fast)
    out = {
        "vectorized_numpy_seconds_per_window": per_vec,
        "vectorized_numpy_seconds_full_estimate": t_vec_full,
        "speedup_vs_vectorized_numpy": speedup_vec,
        "series": a.series, "events": a.events, "epochs": prob.n_epochs, "random_windows": a.samples,
        "mode": a.mode, "cpu_threads": __import__("numba").get_num_threads(),
        "reference_seconds_per_window": per_ref,
        "reference_seconds_full_estimate": t_ref_full,
        "reference_seconds_real_stack": t_ref_real,
        "fast_precompute_seconds": t_pre, "fast_compile_seconds_first_run": t_jit,
        "fast_seconds_full": t_fast, "fast_seconds_real_stack": t_fast_real,
        "speedup_full_random_test": speedup,
        "speedup_per_window": per_ref / (t_fast / a.samples),
        "check_max_relative_difference": max_rel, "check_real_stack_relative_difference": real_rel,
        "check_included_counts_identical": same_counts, "check_pass_flags_identical": same_pass,
        "fraction_station_windows_excluded_for_gaps": float(incomplete),
        "fast_extra_memory_gb": (fast.P.nbytes + fast.R.nbytes) / 1e9,
        "events_using_gap_segments": int(fast.use_seg.sum()),
        "synthetic_real_stack_r": float(real["r"][0]), "synthetic_real_stack_snr": float(real["snr"][0]),
        "random_windows_passing_paper_criterion": float(res["passed"].mean()),
    }
    with open(a.out, "w") as f:
        json.dump(out, f, indent=2)

    print(f"\nreference : {per_ref * 1e3:8.1f} ms per window  -> {t_ref_full / 60:7.1f} min for "
          f"{a.samples:,} windows (timed on {a.ref_samples})")
    print(f"numpy-vec : {per_vec * 1e3:8.1f} ms per window  -> {t_vec_full / 60:7.1f} min "
          f"(strong pure-NumPy baseline)")
    print(f"fast      : precompute {t_pre:5.1f} s + {t_fast:5.1f} s for all {a.samples:,} windows "
          f"(one-time compile {t_jit:.1f} s, extra memory {out['fast_extra_memory_gb']:.2f} GB)")
    print(f"speedup   : {speedup:,.0f}x vs loop reference, {speedup_vec:,.0f}x vs vectorized NumPy "
          f"(full random test incl. precompute)")
    print(f"check     : max relative difference {max_rel:.1e}, included counts identical: "
          f"{same_counts}, pass/fail flags identical: {same_pass}")
    print(f"data      : {incomplete:.1%} of station windows excluded for gaps; synthetic real-event "
          f"stack r = {out['synthetic_real_stack_r']:.2f}, snr = {out['synthetic_real_stack_snr']:.2f}")


if __name__ == "__main__":
    main()
