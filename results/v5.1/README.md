# V5.1 results on California earthquake catalogs

**Decision — keep v3 as the reference.** On the distributed catalogs the new features improved all seven
point estimates over v3. The median gain over adaptive ETAS rose from 1.192× to 1.311×. Two overlapping
SCEDC tasks reached 1.5× and 2×. The [protocol](../../forecast_v5/PROTOCOL.md) required 1.5× on every task.
Both large gains depend on how earthquake locations are recorded. See the separate sensitivity test below.

This experiment reuses historical test periods. It measures relative likelihood per event under immediate
catalog updates. It cannot establish a live forecast success rate, a global M6+ result or a theoretical limit.

## Fixed comparison

The ratios include the penalty for expected events. A value of 1 means equal scores. Parentheses show
pointwise 95% intervals from 2,000 paired resamples of 30-day blocks. Each resample divides the total
log score difference by its total event count before exponentiation.

| Task | Events | V3 / adaptive | V5.1 / adaptive | V5.1 / v3 |
|---|---:|---:|---:|---:|
| ComCat M2.5 | 21,889 | 1.192 | 1.252 (1.214–1.296) | 1.050 (1.037–1.066) |
| SCEDC M2.0 | 13,062 | 1.656 | 3.478 (3.164–4.165) | 2.101 (1.850–2.621) |
| SCEDC M2.5 | 5,464 | 1.349 | 2.001 (1.893–2.299) | 1.483 (1.420–1.645) |
| SCEDC M3.0 | 2,063 | 1.113 | 1.311 (1.245–1.363) | 1.179 (1.100–1.206) |
| White M0.6 | 24,080 | 1.167 | 1.213 (1.179–1.249) | 1.039 (1.031–1.047) |
| San Jacinto M1.0 | 4,399 | 1.171 | 1.227 (1.157–1.323) | 1.048 (1.034–1.064) |
| Salton Sea M1.0 | 4,103 | 1.350 | 1.405 (1.349–1.451) | 1.040 (1.022–1.062) |

The median paired gain over v3 was 1.050×. The median gain over the regional benchmark ETAS was 1.557×.
All seven paired intervals against v3 also stayed above one with 180-day groups. Short catalogs have very few
long groups. The intervals do not account for dataset reuse, multiple testing or coordinate artifacts.
The SCEDC M2.5 point estimate of 2.001× has an interval spanning 2×.

### What changed

The model adds 27 features covering the distances, shape and timing of nearby historical earthquakes,
plus recent regional activity. It uses v3's archived tree size and blend weights. We refit both models with
identical rows and score them on identical samples of the regional ETAS intensity. For the adaptive
reference we refit ETAS using the archived smoothing choices. All event-rate calculations exclude events
at the query timestamp, including four tied rows across the overlapping tasks. The original v3 tables
use an ordering convention for these ties, so a few figures differ slightly.

We fixed the [protocol](https://github.com/Player-i/earthquake-forecasting/commit/3fafd64306900432e8aaf958d596927faf8fef77)
and [implementation](https://github.com/Player-i/earthquake-forecasting/commit/73fbe53ad92b54be752e612d0d1ecd77e34290c4)
before calculating the paired scores. The initial run staged feature rows, model predictions and adaptive
fits separately for parallel execution. A second end-to-end run of the documented command on SCEDC M3.0
matched the summary within 1e-8. The code verifies all 33 benchmark input hashes. The [ledger](blocks.csv)
contains 480 rows. The [summary](summary.csv) includes paired comparisons, both interval lengths and
Monte Carlo standard errors in nats per event. The [manifest](manifest.json) records settings and hashes.

## Location sensitivity after seeing the results

SCEDC reports many locations on a 0.001° grid. Its [preprocessing](https://github.com/ss15859/EarthquakeNPP/blob/26d18048e1ca8ff2b02c7016b993de48ed0760f5/Datasets/SCEDC/README.md#L264-L315)
perturbs duplicate coordinates using the full catalog. Each task had 81.6% to 83.0% of test events on the grid
and [zero sampled controls on it](diagnostics/grid.csv). This mismatch can let a classifier distinguish
recorded events from continuous samples using details of location reporting.

We reconstructed the original grid and added independent uniform offsets of up to 0.0025° per axis to
every in-region row, with reflection at the region boundary. Later duplicates cannot affect these
offsets. We verified that the pre-2005 and pre-2014 offsets are unchanged when later rows are removed.
Each rerun kept the same test times and magnitudes and included two more historical records. We refit
all four models. Both rightmost columns compare models fitted on the perturbed coordinates.

| Task | Original v5.1 / adaptive | Perturbed v3 / adaptive | Perturbed v5.1 / adaptive | Perturbed v5.1 / v3 |
|---|---:|---:|---:|---:|
| SCEDC M2.0 | 3.478 | 1.227 | 1.248 (1.166–1.417) | 1.017 (1.007–1.040) |
| SCEDC M2.5 | 2.001 | 1.127 | 1.179 (1.112–1.346) | 1.046 (1.005–1.063) |
| SCEDC M3.0 | 1.311 | 1.104 | 1.147 (1.107–1.208) | 1.039 (1.005–1.050) |

With the new offsets none of the three tasks reached 1.5×. The paired gain over v3 ranged from
1.017× to 1.046×. The largest apparent improvement was the most sensitive to location reporting.

This is a stress test. The perturbation also blurs real fine-scale structure. It cannot determine the
exact contribution of discretization, earthquake physics or historical preprocessing. In the M3.0
comparison the longer-block interval against v3 includes one. Before claiming a physical improvement,
score both learned models and the reference on probabilities integrated over the same reporting cells,
then evaluate on later observations with documented availability times.

## Negative controls

In [three synthetic SCEDC M3.0 catalogs](diagnostics/null.csv), both learned corrections scored below
the generating ETAS model. V5.1 lost 0.016 to 0.042 nats per event. We used the true ETAS parameters,
the fixed settings from the real task and seeds 1003, 2003 and 3003. These simulations test the scoring
pipeline under the assumed model. They do not reproduce the SCEDC reporting grid.

## Reproduction

Run from the repository root. To reproduce the gains and intervals from the saved block scores with NumPy
and pandas, run the following command at the publication commit. Omit `--sources` on later code revisions.

```bash
python tools/verify_v51.py --sources
```

For a full fit use Linux, Python 3.13, GCC with OpenMP, the pinned requirements and the
[benchmark checkout](../../README.md#reproducing) under `QUAKE_WORKDIR`. Start from a clean checkout.
Choose a fresh output directory. Add `--tasks SCEDC_30` for a smaller end-to-end run.

```bash
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m forecast_v5.run --output "$QUAKE_WORKDIR/v51-replay"
python tools/verify_v51.py --folder "$QUAKE_WORKDIR/v51-replay" --sources
```

Run the separate diagnostics sequentially. The largest fit needs substantially more memory than M3.0.
Thread scheduling and CPU vectorization can change the last decimals.

```bash
out="$QUAKE_WORKDIR/v51-diagnostics"
mkdir "$out"
python -m tools.check_v51_null --output "$out/null.csv"
python -m tools.check_v51_grid --output "$out/grid.csv"
for size in 20 25 30
do
  python -m tools.check_v51_locations --task "SCEDC_$size" --output "$out/locations_$size.csv"
done
```

The [diagnostic files](diagnostics/) are separate from the fixed comparison. Check their hashes with
`sha256sum -c results/v5.1/diagnostics/SHA256SUMS` from the repository root. Keep new results in their
own directory so the original [publication](https://github.com/Player-i/earthquake-forecasting/tree/63226509df42a02b3ceda6a2115231a9efdeece6)
and each subsequent experiment remain reproducible.
