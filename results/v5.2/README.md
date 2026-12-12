# V5.2 results with matched reporting cells

**Keep V3 as the reference.** The fixed pool beat adaptive ETAS on all seven
California tasks with a median likelihood gain of **1.247× per event**. The
range was 1.142× to 1.470×. The target was 1.5× on every task. No point estimate
reached 1.5×. Salton Sea was closest, with an interval spanning 1.5×.

The spatial correction changes the headline. On SCEDC M2.0 the earlier
geometry result was 3.478× adaptive ETAS. Refitting the same geometry approach
under the corrected observation model gives 1.245×. On M2.5 the respective
estimates are 2.001× and 1.171×. Use the matched comparisons below for
model decisions. The [original V5.1 tables](../v5.1/README.md) are preserved.

## Fixed comparisons

The pool averages three forecast intensities with equal weights. Geometry
uses the V5.1 features. Recovery adds short-history filters. Context adds
interval, persistence and local concentration features. V3 is refitted on
the same reports and controls. The [full summary](summary.csv) includes both
regional and adaptive ETAS, all individual arms, and both block lengths.

| Task | Events | V3 / adaptive | Geometry / adaptive | Pool / adaptive (95% interval) | Pool / V3 | Pool / geometry (95% interval) |
|---|---:|---:|---:|---:|---:|---:|
| ComCat M2.5 | 21,889 | 1.214 | 1.276 | 1.281 (1.238–1.323) | 1.055 | 1.0036 (1.0009–1.0062) |
| SCEDC M2.0 | 13,062 | 1.212 | 1.245 | 1.247 (1.171–1.439) | 1.029 | 1.0015 (0.9990–1.0075) |
| SCEDC M2.5 | 5,464 | 1.150 | 1.171 | 1.169 (1.092–1.392) | 1.016 | 0.9981 (0.9927–1.0119) |
| SCEDC M3.0 | 2,063 | 1.081 | 1.139 | 1.142 (1.119–1.191) | 1.056 | 1.0021 (0.9994–1.0118) |
| White M0.6 | 24,080 | 1.180 | 1.242 | 1.243 (1.201–1.275) | 1.053 | 1.0010 (0.9959–1.0050) |
| San Jacinto M1.0 | 4,400 | 1.147 | 1.302 | 1.311 (1.237–1.392) | 1.143 | 1.0074 (1.0025–1.0099) |
| Salton Sea M1.0 | 4,104 | 1.341 | 1.465 | 1.470 (1.428–1.521) | 1.096 | 1.0029 (1.0007–1.0053) |

Intervals here are pointwise 95% paired bootstrap intervals from 2,000
resamples of 180-day groups. Some tasks have few such groups. All seven
pool estimates beat V3, with a median gain of 1.055×. The 180-day interval
includes parity on SCEDC M2.5. Against geometry the median gain was only
1.0021×. Six point estimates exceeded one. Only ComCat and San Jacinto
had intervals above one with **both** 30-day and 180-day blocks.
These intervals do not adjust for repeated testing or reuse of the windows.

## Did the ideas from other fields help?

Each [new feature family](../../forecast_v52/HYPOTHESES.md) beat geometry on
only two tasks. San Jacinto was the only task where both did. On six tasks the
average of the three constituent log scores was below geometry's score.
Combining the intensities before taking logs lifted the pool above geometry
on five of those six. This makes averaging an important competing explanation.

The columns below are additive log-score differences in **thousandths of a nat
per event** against geometry. The mean includes the geometry arm at zero.
The averaging benefit equals the pool score minus the mean constituent score.
Small differences reflect rounding.

| Task | Recovery | Context | Mean of three | Averaging benefit | Pool |
|---|---:|---:|---:|---:|---:|
| ComCat M2.5 | -8.57 | -2.78 | -3.78 | +7.41 | +3.63 |
| SCEDC M2.0 | -17.42 | +1.67 | -5.25 | +6.70 | +1.46 |
| SCEDC M2.5 | -27.79 | -6.79 | -11.53 | +9.65 | -1.88 |
| SCEDC M3.0 | -6.59 | -0.35 | -2.31 | +4.37 | +2.05 |
| White M0.6 | +0.20 | -7.48 | -2.42 | +3.43 | +1.01 |
| San Jacinto M1.0 | +5.02 | +4.36 | +3.13 | +4.21 | +7.34 |
| Salton Sea M1.0 | -0.27 | -2.21 | -0.83 | +3.77 | +2.94 |

The [exploratory breakdown](attribution.csv) includes count penalties even in
strata where no events occurred. Previously unoccupied cells contributed
positively to the improvement over V3 on all seven tasks. The extra recovery
features lost ground against geometry during the first minute after a regional
report on all three SCEDC thresholds. On M2.5, the first minute contributed
−0.0298 nats per test event to an overall −0.0278. The same feature family
helped during that first minute in San Jacinto and Salton Sea. This pattern
motivates a check of how each network records close arrivals.

## What survived the checks?

**Boundary ties.** We repeated San Jacinto with exact half-cell ties assigned
downward on each axis. That [moved 861 of 4,400 test reports](diagnostics/ties.csv).
The pooled gain over adaptive ETAS went from 1.3115× to 1.3107×. Its advantage
over geometry decreased from 0.74% to 0.42% (180-day interval 0.18% to 0.87%
for the reversed rule). This was a selected sensitivity check on one catalog.
Other grid origins, scales and measurement errors could give different results.

**Simulated catalogs.** All five learned variants lost to the generating ETAS
model in all [three negative controls](diagnostics/null.csv). The pool lost
0.0096, 0.0231 and 0.0355 nats per event. It still beat geometry on all three.
Averaging can reduce the cost of overfitting even when there is no extra
physical signal. The simulations retain continuous histories and bin the
queries. They check the learned correction and the sampled count term.

**Next test.** Use [synthetic signal injection](../../forecast_v52/HYPOTHESES.md#next-discriminating-experiment)
on offline station waveforms to measure which small events the detector misses
during bursts. Then compare detection-adjusted and unadjusted forecasts with
frozen issue times on later sequences. Keep the strongest spatial baseline
and include an equal-size ensemble of geometry models to isolate the effect
of averaging.

## What the spatial correction measures

The [V5.1 stress test](../v5.1/README.md#location-sensitivity-after-seeing-the-results)
found that most SCEDC earthquakes lay on a reporting grid, while none of its
sampled comparison points did. A flexible classifier could exploit that mismatch.
Here we ask how much probability each forecast assigned to the **reported cell**
at the time of an earthquake.

1. Invert the seeded offsets on duplicate coordinates in the pinned EarthquakeNPP
   release. Verify the recovered duplicate mask and regenerate the released
   coordinates. Restore before filtering to keep events near the boundary. This
   adds one test event each in San Jacinto and Salton Sea. Round times to
   milliseconds. All queries exclude the entire group at their timestamp.
   For later queries, break ties by magnitude, latitude and longitude.
2. Refit both ETAS references on the recovered reports through the end of
   validation. Use the fitted lower magnitude threshold for each kernel. Keep
   the original tree, blend, adaptive bandwidth and time-window choices. The
   differences from V5.1 combine preprocessing, refitting and scoring changes.
   They cannot be assigned to just one cause.
3. Use the same centers for target and control queries. Use 0.001° bins on
   SCEDC and ComCat, 0.0001° on White and both QTM tasks. The widths in latitude
   are about 111 m and 11 m. Histories retain the recovered reported locations.
   The uncertainty of an individual epicenter remains unknown.
4. Integrate each ETAS rate over the cell intersected with the task polygon,
   using spherical area. Keep all five reports in partially covered cells across
   the seven task ledgers. Normalize the uniform regional background to preserve
   its fitted count. A tree evaluates the multiplier at the common cell center,
   so the multiplier factors out of the cell integral.

For regional ETAS cell intensity B, multiplier G and total regional ETAS expectation
Λ, the fitted model's total log score is

    sum_events [log B(cell, time) + log G(cell, time)]
      − Λ − sum_controls L × (G(cell, time) − 1).

Here L is the expected regional count divided by the number of sampled controls.
Adaptive ETAS uses its own integrated cell intensities and regional expectation.
A gain is the exponential of a paired score difference divided by the event count.
The count term penalizes spreading high intensity across quiet places and times.

### Numerical checks and limits

* We checked 128 evenly spaced events for each task and reference. Increasing
  both integration orders by two changed log cell intensities by at most
  0.000475 nats on the final checked subsets. Adaptive ETAS on White and
  San Jacinto needed order 3 for triggering and 7 for the background. Other
  runs used orders 2 and 6. Larger errors are possible outside the sampled events.
* The inherited ETAS regional compensator uses finite radial and bearing samples.
  Triggered controls use local planar offsets. The Monte Carlo standard errors in
  [summary.csv](summary.csv) cover control sampling only. They exclude these
  approximations, quadrature, model estimation and catalog uncertainty.
* ETAS fitting still treats historical reports as point locations. Individual
  location uncertainty, reporting delays and retrospective revisions remain
  unresolved. These are historical windows with simulated immediate updates.
  The three SCEDC thresholds overlap. None of these results measures live
  earthquake prediction accuracy, a theoretical ceiling or a global M6+ gain.

## Reproduction

The [protocol](../../forecast_v52/PROTOCOL.md) was committed
[before scoring](https://github.com/Player-i/earthquake-forecasting/commit/db81a18a93fa47ca345c5e4f326e2ef3263556df).
The [diagnostic addendum](../../forecast_v52/DIAGNOSTICS.md) identifies the later
exploratory checks. All main comparisons use the same events and controls per task.
[blocks.csv](blocks.csv) gives 480 paired 30-day totals, including final partial
blocks. [manifest.json](manifest.json) records the 33 source input hashes, code,
settings, integration checks, threads, versions and output hashes.

Verify the saved scores and diagnostic partitions from the repository root with
NumPy and pandas. Run the source check on this version of the code.

```bash
python tools/verify_v52.py --sources
sha256sum -c results/v5.2/diagnostics/SHA256SUMS
```

For a fresh replay use the [benchmark checkout](../../README.md#reproducing),
the pinned requirements, Linux, Python 3.13 and GCC with OpenMP. Choose an unused
output path. Add `--tasks SCEDC_30` to the first Python command for a small run.

```bash
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
out="$QUAKE_WORKDIR/v52-replay"
python -m forecast_v52.run --output "$out"
python tools/verify_v52.py --folder "$out" --sources
mkdir "$out/diagnostics"
OMP_NUM_THREADS=1 python -m tools.check_v52_null --output "$out/diagnostics/null.csv"
OMP_NUM_THREADS=1 python -m tools.check_v52_ties --output "$out/diagnostics/ties.csv"
```

The original run staged fits, rows, cell integrals and predictions separately to
run tasks in parallel. The verifier recomputes all 105 gains and both sets of
intervals from the block ledger and checks that each attribution sums to the
right comparison. A separate single-thread, end-to-end SCEDC M3.0 replay
matched all 15 gain estimates within 1e−11. Floating-point reductions
can vary with scheduling and hardware.
