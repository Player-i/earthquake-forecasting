"""Paper-scale runtime: the paper's method vs the projected matched filter (PMF).

Task: the full significance test, i.e. the statistic for the real events plus 100,000
random null windows (what the paper ran), on 90 events, 3,026 station series, 180 days.
The paper's method is timed as a straightforward loop and as vectorized NumPy (on 200
windows, scaled linearly), and with this package's fast engine. PMF is timed end to end:
sidereal filter, GLS segments, noise fit, score tables, calibration, and the null windows.

Run:  python -m bench.speed_pmf            (from the project folder; ~3 min, ~4 GB RAM)
"""
import json
import time

import numpy as np

from fastprecursor.core import FastStacker, reference_stacks, reference_stacks_vectorized
from fastprecursor.pmf import PMF, REPEAT_S, DT, random_window_ends
from fastprecursor.synthetic import make_realistic


def main(n_null=100_000, n_ref=200, out="bench/speed_pmf_results.json"):
    t = time.perf_counter()
    prob, info = make_realistic(n_events=90, n_series=3026, n_days=180, seed=0)
    print(f"data built in {time.perf_counter() - t:.0f} s ({prob.U.nbytes / 1e9:.2f} GB)")
    fb = [np.array([x]) for x in info["event_ends"]]
    real = info["event_ends"][None, :]
    lookback = int(np.ceil(5 * REPEAT_S / DT)) + 2
    ends = random_window_ends(prob.n_epochs, n_null, prob.n_events, prob.window,
                              np.random.default_rng(1), fb, lookback=lookback)

    t = time.perf_counter()
    reference_stacks(prob, ends[:n_ref], "mean")
    loop = (time.perf_counter() - t) / n_ref * (n_null + 1)
    t = time.perf_counter()
    reference_stacks_vectorized(prob, ends[:n_ref], "mean")
    vec = (time.perf_counter() - t) / n_ref * (n_null + 1)

    t = time.perf_counter()
    v1 = FastStacker(prob)
    v1.stacks(real, "mean")
    v1.random_test(ends, "mean")
    fast_v1 = time.perf_counter() - t
    del v1

    t = time.perf_counter()
    pmf = PMF(prob, info["g"], info["s"], xy=info["xy"], nuisance="uniform", forbidden=fb)
    t_build = time.perf_counter() - t
    t = time.perf_counter()
    pmf.calibrate(200_000)
    t_cal = time.perf_counter() - t
    t = time.perf_counter()
    res = pmf.test(real, n_null=n_null)
    t_test = time.perf_counter() - t
    pmf_total = t_build + t_cal + t_test

    t = time.perf_counter()
    big = pmf.null(10_000_000, seed=7)
    t_10m = time.perf_counter() - t

    r = {
        "paper_loop_s": loop, "paper_vectorized_numpy_s": vec, "paper_fast_engine_s": fast_v1,
        "pmf_build_s": t_build, "pmf_calibration_s": t_cal, "pmf_test_s": t_test,
        "pmf_total_s": pmf_total,
        "speedup_vs_paper_loop": loop / pmf_total, "speedup_vs_paper_vectorized": vec / pmf_total,
        "speedup_vs_paper_fast_engine": fast_v1 / pmf_total,
        "pmf_10M_null_windows_s": t_10m, "pmf_us_per_null_window": t_10m / 1e7 * 1e6,
        "paper_vectorized_us_per_window": vec / (n_null + 1) * 1e6,
        "pmf_memory_gb": (pmf.U.nbytes + pmf.Z.nbytes + pmf.R.nbytes + pmf.Nfull.nbytes
                          + pmf.Dend.nbytes) / 1e9,
        "real_event_Z": float(res["Z"][0]), "real_event_p": float(res["p"][0]),
    }
    with open(out, "w") as f:
        json.dump(r, f, indent=1)
    print(f"significance test, {n_null:,} null windows:")
    print(f"  paper method, loop             {loop / 60:7.1f} min")
    print(f"  paper method, vectorized NumPy {vec / 60:7.1f} min")
    print(f"  paper method, fast engine      {fast_v1:7.1f} s")
    print(f"  PMF (new) end to end           {pmf_total:7.1f} s  (build {t_build:.1f}, calibration "
          f"{t_cal:.1f}, test {t_test:.1f})")
    print(f"  speedup: {r['speedup_vs_paper_loop']:.0f}x vs loop, "
          f"{r['speedup_vs_paper_vectorized']:.0f}x vs vectorized NumPy")
    print(f"PMF: 10 million null windows in {t_10m:.1f} s ({r['pmf_us_per_null_window']:.2f} us each, "
          f"vs {r['paper_vectorized_us_per_window']:.0f} us for the paper's method in NumPy)")


if __name__ == "__main__":
    main()
