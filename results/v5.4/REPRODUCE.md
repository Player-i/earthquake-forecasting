# Reproducing V5.4

Run from the repository root with Linux, GCC and OpenMP. Use Python 3.13
and the pinned packages. The recorded experiments used Python 3.13.5.
All output directories below start empty and are outside version control.
Run the setup once.

```bash
python3.13 -m venv /tmp/quake-v54
source /tmp/quake-v54/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=3
base=$(mktemp -d)
python -m pytest -q forecast_v54
python -m forecast_v54.verify
```

The verifier checks the recorded source and output hashes, recomputes paired
scores and confidence intervals from the published ledgers and measures
drift against V5.2. It needs no catalog downloads. Run it on the published
revision. A later edit to a source file will invalidate its hash.

## EarthquakeNPP

Use the [same benchmark checkout](../../README.md#reproducing) as V5.2.
If it is already present, keep the existing QUAKE_WORKDIR and skip the
checkout below. The benchmark runner verifies all 33 input hashes before
training. The C libraries compile automatically.

```bash
export QUAKE_WORKDIR="$base"
bench="$QUAKE_WORKDIR/.cache/forecast_v4/npp_bench/repo"
git clone https://github.com/ss15859/EarthquakeNPP "$bench"
git -C "$bench" checkout --detach 26d18048e1ca8ff2b02c7016b993de48ed0760f5
python -m forecast_v54.benchmark --output "$base/benchmark"
python -m forecast_v54.plot --summary "$base/benchmark/summary.csv" --output "$base/gains.svg"
```

To check one task first, use a different output path and add
`--tasks SCEDC_30` to the benchmark command. The plot requires the full
seven-task summary.

The published computation staged the fits, query rows, quadrature and learners
in separate processes for parallel execution, caching intermediate arrays
locally. ETAS and query generation used three OpenMP threads. The learners
used one to four threads. Compiler, processor and reduction order can shift
floating-point results and tree splits. Compare the unrounded paired effects
and the `max_v52_delta_nats` per task, allowing for numerical drift. The CLI
runs the same formulas sequentially and does not require intermediate caches.

## SCEDC issue-time experiments

The first run can download 161 pinned files. The two follow-ups reuse the
2017 background and previous annual files. The three runs together use
266 unique files, each verified by SHA-256. For offline runs, put the files
named `<commit>-<year>.catalog` in the same cache. Results contain aggregate
scores, not raw catalog files.

```bash
python -m forecast_v54.replay --data "$base/archives" --output "$base/releases"
python -m forecast_v54.confirmation --data "$base/archives" --output "$base/confirmation"
python -m forecast_v54.count_only --data "$base/archives" --output "$base/count_only"
python -m forecast_v54.diagnostics --folder "$base" --output "$base/diagnostics"
```

Both follow-ups intentionally load the committed calibration and verify its
digest. This prevents a refit from changing the test model. The last command
uses outputs from both experiments and requires the complete benchmark.
[The release report](RELEASES.md) links the input manifests and daily records.

## Reading the files

* The benchmark ledger has one row per task and 30-day block, including
  the last partial block. Model columns are summed log scores in nats.
  `mc_se_nats` is Monte Carlo integration error per event. The paired block
  intervals reflect time variation, separate from this integration error.
* Daily ledgers contain one row per model, threshold, horizon and forecast
  day. The `sequence` field denotes the month of issue, even if a forecast
  crosses a month boundary. The full score equals the count term plus the
  conditional spatial term. Constants shared by the models cancel.
* In summaries, `gain` is the exponential of the total paired log-score
  difference divided by the number of recorded targets. Use the already
  aggregated totals. Averaging ratios across days would drop quiet periods.
* Diagnostics show a score decomposition and sensitivity to removing the
  most favorable 180-day group. This deletion was selected after observing
  the scores. It is a stress test, not a separate confirmation.
