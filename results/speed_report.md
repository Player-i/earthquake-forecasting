# etasfast: speed report

etasfast rebuilds the three programs behind the earthquake forecasts (ETAS fitting, weekly forecasts and scores, and the catalogue simulator) in C, and checks every answer against the ETH Zurich `etas` package (4.1.0) that the study used. All times are on this machine (2 cores, AVX-512), one program at a time, nothing else running.

## Summary

| Program | Before | After | Speedup |
|---|---|---|---|
| Fit all 57 zones, package's stopping rule | 1,966.4 s | 13.9 s | **141x** |
| Largest zone alone (PA\OK#0, 5.5 million quake pairs) | 373 s | 2.86 s | **131x** |
| Fit all zones, tight (1000x stricter stopping rule) | 1,966.4 s | 18.4 s | 107x |
| Fit all zones, reference solver (step below 1e-10) | 1,966.4 s | 38.6 s | 51x |
| Weekly forecasts and scores, 57 zones, 2010 to 2026 | 169.6 s | 5.6 s | 30x |
| Whole study pipeline (fit + score) | 2,136.0 s | 19.5 s | **109x** |
| Simulator, 25 test weeks x 800 runs | 132 s | 0.30 s | 436x |

Per zone, fitting is 154x faster at the median (range 12x to 603x; the slowest gains are in tiny zones where reading the catalogue dominates).

## How

- **Fitting.** The package spends its time in Python array code over the quake pairs: about 1,900 passes over 5.5 million pairs for the largest zone. etasfast:
  - builds the same pairs once, ordered by source, and runs the expectation step in C on both cores with 512-bit vector math;
  - solves each maximization step in C with Newton steps (exact second derivatives) instead of about 43 L-BFGS-B objective calls;
  - gets the pair sums inside each step from a 10-term Taylor series around the step's start. That needs one pass over the pairs, fused with the expectation step, and the series is redone only when a step leaves the range where it is exact to 1e-16. A Newton step then costs a loop over quakes, not over millions of pairs.
- **Tight mode** follows the same EM path until the step is below 0.001, then uses Anderson acceleration.
- **Forecasts.** The weekly loops, the old-quake sums and the target densities run in C, vectorized. The zone models are built by the same code as before, with the same random draws, but with a prepared polygon and one vectorized call for each cascade matrix.
- **Simulator.** The same sampling rules as the package's `simulate_catalog_continuation`, in C.

## Are the answers the same?

### Fitting
The plan's first check (every parameter within 1e-4 of the package's stored fit) turned out to be impossible for any program, the package included. The package's own answer moves:
- by up to 6e-3 when its starting point is nudged by 1e-12;
- by up to 0.017 in 16 of 57 zones between two package runs on the same data, when the catalogue was saved to file and read back.

So the check became: etasfast's answer must be a fixed point of the package's own EM step, and at least as close to that fixed point as the package's stored answer. Results on all 57 zones:

| Check | Result |
|---|---|
| Expectation step, package vs etasfast from the same state, quake by quake | background probabilities agree to 2.6e-15; expected aftershocks per quake to 4.3e-13; background count to 2.7e-15 (relative); same missing values in 57 of 57 zones |
| One package EM step from etasfast's reference solution | moves it by at most 3.2e-07 (median 8.8e-08): a fixed point of the package's own step |
| One package EM step from the package's own stored answer | moves it by median 7.8e-04, up to 1.7e-02 |

Distance from the fixed point (sum of absolute differences over the 8 kernel parameters):

| Answer | Median | Within 1e-4 | Within 1e-3 |
|---|---|---|---|
| Package, stored | 8.0e-03 | 0 of 57 | 2 of 57 |
| etasfast, package's rule | 4.2e-03 | 1 of 57 | 4 of 57 |
| etasfast, tight | 2.9e-06 | 51 of 57 | 55 of 57 |

With the package's own stopping rule, etasfast ends closer to the fixed point than the package in 47 of 57 zones. Tight mode is closer in all 57.

Three zones need a note:
- **AT/AF#0.** The package's answer sits 2.2 away, all of it in log10_c. Four parameters there are at their bounds; with omega at -0.99 the time kernel is nearly flat in c, so the package's optimizer leaves c at -2.2 while the fixed point has it at the bound, 0. The other seven parameters agree to 4e-4.
- **AM/PS#0 and PS/PA#1.** The likelihood is nearly flat along one direction there. Any rule based on step size stops early, so tight mode lands 2.8e-2 and 7.8e-3 from the fixed point; the package's answers are just as far. The reference solver (`fit(..., tol=1e-10)`, 51x faster than the package) reaches it.

### Forecasts and scores
Every score row and every per-quake gain matches the stored scores to 3.9e-12 (relative), with identical row and target counts in all 57 zones. The headline strong-vs-basic gains for 2020 to 2026 come out the same: 1.636 per M6+ quake and 1.445 per M7+.

### Simulator
The C simulator uses the package's sampling rules, read from its source:
- the history's aftershocks in the week;
- background placement from the fitted background quakes;
- the time, distance and magnitude laws;
- aftershocks outside the region keep triggering, and the region filter comes at the end.

It was compared with the package on 25 weeks: the 5 target weeks checked before, plus 20 random zone-weeks. Each week got 800 package runs and 20,000 C runs, comparing means and spreads of the counts (in the region, background, triggered, and within 100 km of a focal quake).
- The z-scores of the mean differences have mean -0.33 and spread 1.22. The same test run C against C, with independent 800-run batches, gives -0.26 and 1.09, because counts are rare or heavy-tailed. The two sets of z-scores are statistically indistinguishable (two-sample KS p = 0.81).
- The two weeks with the largest gaps were rerun with 4,000 package runs. KE/PA#0 then agrees (2.593 vs 2.588, z +0.1). NH/AU#0 is 3% lower in the package (z -1.9). There C's extra mean comes from rare large cascades: runs with over 20 events carry 10.2% of C's triggered events, against 9.3% in the package's runs. The first generation from the history matches its exact expectation in both weeks.

## Files
- `etasfast/`, next to `fastprecursor/`:
  - C library (`csrc/etasfast.c`, `csrc/hot.c`) and `build.sh`;
  - Python wrapper (`etasfast/`: `fit`, `forecast`, `simulate`);
  - `bench/score_fast.py`, the fast scorer;
  - `tests/`, 6 checks against the package (all pass);
  - `README.md`, usage.
- `etasfast_zone_table.csv`: per zone, the pairs, all times and speedups, the distances to the fixed point, the package one-step tests, and the score checks.

## Limits
- **Scorer at 30x, not 100x.** Its remaining time is split across:
  - the Monte Carlo edge corrections' point-in-polygon tests: about 1 s, spent in the shapely library even with a prepared polygon;
  - the recent-quake incomplete-gamma loop and the target densities: about 2 s.

  Going further would mean tables or a rewrite of the polygon test, for a few seconds per full run. The pipeline as a whole is 109x.
- Left out, as planned: GPU versions, the GPS detectors (already fast) and the basic-ETAS fit.
