"""Head-to-head on realistic synthetic data: the paper's stack vs the projected matched filter.

Both methods see the same data and the same random windows. Every threshold is the
(1 - alpha) quantile of that method's own null distribution, so both run at the same
false-alarm rate and the comparison is about power only.

Experiment 1  a true precursor: slip accelerating exponentially (tau = 1.3 h) up to the
              quake, on the true fault pattern, injected into every event's window
Experiment 2  a fake precursor: network-wide (common-mode) motion with the same time
              shape, pointed in the direction that projects most onto the paper's weights

Injected signals enter linearly, so each method's response is added to its noise-only
statistics (tests/test_pmf.py checks this against injecting into the raw data).

Run:  python -m bench.compare            (from the project folder)
"""
import argparse
import json
import time

import numpy as np

from fastprecursor.core import FastStacker, window_stats
from fastprecursor.pmf import PMF
from fastprecursor.synthetic import make_realistic


def present_sums(stacker, vals, L, T):
    """Sum of vals[k] over the series of each event whose window [end-L, end) has no gap
    (raw data, as in the paper's stack). vals: (n_series, d). Returns (n_ev, T-L+1, d)."""
    p = stacker.problem
    n_ev = p.n_events
    out = np.zeros((n_ev, T + 2, vals.shape[1]))
    full = np.zeros((n_ev, vals.shape[1]))
    for k in range(len(p.event)):
        e, st = p.event[k], p.station[k]
        full[e] += vals[k]
        a, b = stacker.run_ptr[st], stacker.run_ptr[st + 1]
        lo = np.maximum(stacker.run_start[a:b] + 1, L)
        hi = np.minimum(stacker.run_end[a:b] + L, T + 1)
        keep = lo < hi
        lo, hi = lo[keep], hi[keep]
        cur_lo, cur_hi = None, None                 # merge overlapping intervals of this series
        for x0, x1 in zip(lo, hi):
            if cur_hi is not None and x0 <= cur_hi:
                cur_hi = max(cur_hi, x1)
                continue
            if cur_hi is not None:
                out[e, cur_lo] -= vals[k]; out[e, cur_hi] += vals[k]
            cur_lo, cur_hi = x0, x1
        if cur_hi is not None:
            out[e, cur_lo] -= vals[k]; out[e, cur_hi] += vals[k]
    excl = np.cumsum(out, axis=1)
    res = full[:, None, :] + excl
    return res[:, L:T + 1]                          # index end - L


def lookup(arr, ends, L):
    """Sum over events of arr[e, end_e - L]."""
    idx = ends - L
    return sum(arr[e, idx[:, e]] for e in range(ends.shape[1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", type=int, default=60)
    ap.add_argument("--series", type=int, default=2000)
    ap.add_argument("--days", type=int, default=60)
    ap.add_argument("--trials", type=int, default=20_000)
    ap.add_argument("--null-paper", type=int, default=200_000)
    ap.add_argument("--null-pmf", type=int, default=1_000_000)
    ap.add_argument("--alpha", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cmn-mm", type=float, default=3.0, help="common-mode noise amplitude")
    ap.add_argument("--multipath-mm", type=float, default=3.0)
    ap.add_argument("--taus", default="0.25,0.5,1,1.5,2,3,4,6", help="tau grid (hours)")
    ap.add_argument("--out", default="bench/compare_results.json")
    a = ap.parse_args()
    t0 = time.perf_counter()

    prob, info = make_realistic(n_events=a.events, n_series=a.series, n_days=a.days, seed=a.seed,
                                cmn_mm=a.cmn_mm, multipath_mm=a.multipath_mm)
    L, T = prob.window, prob.n_epochs
    fb = [np.array([x]) for x in info["event_ends"]]
    g, s = info["g"], info["s"]
    print(f"data: {a.series} series, {a.events} events, {a.days} days, built "
          f"{time.perf_counter() - t0:.0f} s")

    # ---------------- methods
    paper = FastStacker(prob)
    taus = tuple(float(x) for x in a.taus.split(","))
    pmfs = {name: PMF(prob, g, s, xy=info["xy"], nuisance=nuis, forbidden=fb, taus_hours=taus)
            for name, nuis in (("PMF", "uniform"), ("PMF, no common-mode term", "none"))}
    main_pmf = pmfs["PMF"]
    for m in pmfs.values():
        m.calibrate(200_000, seed=a.seed + 1)

    rng = np.random.default_rng(a.seed + 2)
    trial = main_pmf.random_ends(a.trials, rng)                   # same windows for every method
    null_paper = main_pmf.random_ends(a.null_paper, rng)

    # ---------------- the paper's statistics: r (and its SNR), null and trial stacks
    nul = paper.random_test(null_paper, mode="mean")
    S_trial, _ = paper.stacks(trial, mode="mean")
    thr_r = np.quantile(nul["r"][np.isfinite(nul["r"])], 1 - a.alpha)
    thr_snr = np.quantile(nul["snr"][np.isfinite(nul["snr"])], 1 - a.alpha)
    crit_fpr = float(nul["passed"].mean())                         # r > 1.82 and rising 23 points

    w = prob.weight
    Q = present_sums(paper, (w * g).sum(1)[:, None], L, T)[..., 0]   # response to true slip
    # common-mode artifact direction: the one that projects most onto the paper's weights
    wsum = np.stack([w[prob.event == e].sum(0) for e in range(prob.n_events)])
    d_dir = wsum / np.linalg.norm(wsum, axis=1, keepdims=True)
    d_series = d_dir[prob.event]
    Vd = present_sums(paper, (w * d_series).sum(1)[:, None], L, T)[..., 0]
    Qsum = lookup(Q, trial, L)
    Vsum = lookup(Vd, trial, L)
    # the same artifact seen by the PMF variant without the common-mode term
    nocm = pmfs["PMF, no common-mode term"]
    Wg = g / s[:, None] ** 2
    Vd2 = present_sums(nocm, (Wg * d_series).sum(1)[:, None], L, T)[..., 0]
    Vsum2 = lookup(Vd2, trial, L)

    A = np.exp(-(L - 1 - np.arange(L)) / 15.6)                       # tau = 1.3 h, A(end) = 1
    PA = A - A.mean()

    # ---------------- PMF statistics
    pm = {}
    for name, m in pmfs.items():
        nullZ = m.null(a.null_pmf, seed=a.seed + 3)
        z, dsum = m.raw_scores(trial)
        pm[name] = {"thr": np.quantile(nullZ, 1 - a.alpha), "z": z, "dsum": dsum,
                    "resp": m.H @ A, "m": m}

    # amplitude: peak displacement of the most affected station, at the last epoch (mm)
    amps_mm = np.geomspace(0.05, 20, 61)
    out = {"taus_hours": list(taus), "cmn_mm": a.cmn_mm, "multipath_mm": a.multipath_mm, "alpha": a.alpha, "amplitude_mm": amps_mm.tolist(), "true_precursor": {},
           "common_mode_artifact": {}}

    def paper_rates(resp_sum, amp_m):
        S = S_trial + amp_m * resp_sum[:, None] * PA[None, :]
        st = window_stats(S)
        return (float(np.mean(st["r"] > thr_r)), float(np.mean(st["snr"] > thr_snr)),
                float(np.mean((st["r"] > 1.82) & st["mono"])))

    def pmf_rate(p, amp_m, numer_per_D=None):
        """Detection rate when the numerator gains amp * A(t) * X, with X = sum_e D_e for
        a true precursor (unbiased estimate) or the given per-window sum for an artifact."""
        m = p["m"]
        X = p["dsum"] if numer_per_D is None else numer_per_D
        with np.errstate(divide="ignore", invalid="ignore"):
            resp = amp_m * p["resp"][None, :] * (X / np.sqrt(p["dsum"]))[:, None]
        zs = (p["z"] + resp - m.mu) / m.sd
        zs[p["dsum"] <= 0] = -np.inf
        return float(np.mean(zs.max(1) > p["thr"]))

    for label, key in (("true_precursor", True), ("common_mode_artifact", False)):
        res = {"paper r": [], "paper SNR": [], "paper criterion (r>1.82, rising)": []}
        for name in pm:
            res[name] = []
        for amp in amps_mm * 1e-3:
            r1, r2, r3 = paper_rates(Qsum if key else Vsum, amp)
            res["paper r"].append(r1); res["paper SNR"].append(r2)
            res["paper criterion (r>1.82, rising)"].append(r3)
            for name, p in pm.items():
                if key:
                    res[name].append(pmf_rate(p, amp))
                elif name == "PMF":                     # exactly blind: the response is zero
                    res[name].append(pmf_rate(p, amp, np.zeros_like(p["dsum"])))
                else:
                    res[name].append(pmf_rate(p, amp, Vsum2))
        out[label] = res

    def amp_at(curve, level=0.5):
        """Amplitude where the detection rate first reaches `level` (log interpolation)."""
        c = np.asarray(curve)
        i = np.flatnonzero(c >= level)
        if not len(i):
            return float("inf")
        i = i[0]
        if i == 0:
            return float(amps_mm[0])
        f = (level - c[i - 1]) / (c[i] - c[i - 1])
        return float(np.exp(np.log(amps_mm[i - 1]) + f * np.log(amps_mm[i] / amps_mm[i - 1])))

    tp = out["true_precursor"]
    best_paper = min(amp_at(tp["paper r"]), amp_at(tp["paper SNR"]))
    out["amplitude_for_50pct_detection_mm"] = {k: amp_at(v) for k, v in tp.items()}
    out["sensitivity_gain_vs_best_paper_statistic"] = best_paper / amp_at(tp["PMF"])
    out["paper_criterion_false_alarm_rate"] = crit_fpr
    out["common_mode_false_alarm_at_1mm"] = {
        k: float(np.interp(1.0, amps_mm, v)) for k, v in out["common_mode_artifact"].items()}
    out["kept_sensitivity_after_common_mode_projection"] = {
        "thrust": float(main_pmf.kept_share_full[[m["thrust"] for m in info["mechanisms"]]].mean()),
        "strike_slip": float(main_pmf.kept_share_full[[not m["thrust"] for m in info["mechanisms"]]].mean())}
    out["prewhitening_ar"] = {k: p["m"].ar.tolist() for k, p in pm.items()}
    out["runtime_s"] = time.perf_counter() - t0
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)

    print(f"\nfalse-alarm rate alpha = {a.alpha}")
    print("amplitude for 50% detection of a true precursor (mm at the closest station):")
    for k, v in out["amplitude_for_50pct_detection_mm"].items():
        print(f"  {k:36s} {v:7.2f}")
    print(f"PMF needs {out['sensitivity_gain_vs_best_paper_statistic']:.1f}x less signal than the "
          f"paper's best statistic")
    print("false alarms from a 1 mm common-mode artifact:")
    for k, v in out["common_mode_false_alarm_at_1mm"].items():
        print(f"  {k:36s} {v:7.3f}")
    print(f"paper's criterion on pure noise: false-alarm rate {crit_fpr:.4f}")
    print(f"done in {out['runtime_s']:.0f} s")


if __name__ == "__main__":
    main()
