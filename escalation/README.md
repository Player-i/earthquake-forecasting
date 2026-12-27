# Weekly sequence escalation model

The development archive contains 14,761 active sequences from 2000–16, their outcomes, all 18 blind proposals, predictions for 8,561 forward development cases and two frozen selection paths. There are no evaluation cases in this archive. The model estimates the probability of at least one M4+, M5+ or M6+ earthquake in the same disk over seven days. The flag below each threshold identifies the primary first-crossing population. These experimental historical models are unsuitable for emergency alerts or personal safety decisions.

Read [PROTOCOL.md](PROTOCOL.md) and [AGENT.md](AGENT.md) for the design and agent restrictions. The archive uses internal SHA-256 records. Those records allow comparisons against the original files. They do not provide a trusted external timestamp. Keep later outcomes out of any future search.

## Running a forecast

Run commands in the project root. The numerical runs used Python 3.13.5, NumPy 2.5.3, pandas 3.0.5, SciPy 1.18.1, scikit-learn 1.9.1 and PyArrow 22.0.0 on Linux. The audit needs only Python. Spatial ETAS and the synthetic tests additionally use GCC, OpenMP, libmvec and pytest. Always use the original development inputs for inference.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m escalation.audit
python -m escalation.predict escalation/example/seeds.csv escalation/example/history.csv example-output.csv
bash etasfast/build.sh
python -m pytest -q escalation
```

The example is synthetic. The forecast command accepts two CSVs with strict headers. For each eligible seed provide a unique ID, UTC origin as epoch milliseconds, raw magnitude at least 2.95 and depth in km. The other file lists every M≥2.95 event inside the disk after the seed through the 48-hour cutoff. The id there is the seed ID. Use integer ms elapsed since the seed, raw mag, and r equal to epicentral distance divided by radius. Radius in km is max(10, 10^(-2.44+0.59×mag)) with seed magnitude. Use the same depth range from −5 to 700 km throughout. Sort history in time order. Callers must apply the regional, coverage and overlap rules before using this interface. Supply only events and revisions available by issue time.

The result includes inclusive observation end, inclusive forecast start t0 at the next UTC hour, exclusive end t1, radius, eligibility flags below4 through below6, selected probabilities p4 through p6 and raw temporal ETAS forecasts. For instance, p5 with below5 true measures escalation relative to the reported history. With below5 false, p5 is a repeat-exceedance probability. An event in the small gap before t0 is outside verification. The three targets overlap. Do not add their probabilities. Existing outputs may be rerun unchanged. The software refuses to overwrite different contents.

## What was selected

The full-history path mixes raw conditional temporal ETAS with proposals 1–9. The counts path starts with the fixed Omori prior and retains proposals 1, 2, 3, 5, 7, 8 and 9. Both retained shared hazard and continuation models, a magnitude-tail estimator, activity corrections, reporting-completeness adjustments, beta calibration and a two-regime mixture. The history path additionally uses shallow trees and a negative-binomial model. The same weights are used for all thresholds within each path. Exact weights and the comparator calibration are in results/escalation/dev/selection.json. The original temporal ETAS retains 0.4395% weight. The full-history model therefore relies predominantly on the fitted proposals. Input probabilities in the agent contract always come from the fixed Omori prior. No USGS probability is used as a model feature.

Use rounds.csv for every candidate weight, path.csv for the selected validation forecasts, forward/ for proposal outputs, and development_scores.csv for the selection-period summaries. No hidden test was used to pick a path. The procedure limits overfitting but shared assumptions, many trials and validation reuse can still produce optimism. Agents ran separately with no inherited history or access to results by instruction. That does not make their errors statistically independent.

## Reproduction in a new copy

The source of the global events is the pinned [processed USGS catalog mirror](https://raw.githubusercontent.com/Abdelrahman-0-20/earthquake-prediction-model/5dc9cbb66ee5bb95195da019f6831bdf0bed7548/data/processed/earthquakes.parquet). Store it at $QUAKE_WORKDIR/world/catalog/catalog.parquet. The digest is pinned in panel.py. This is a revised catalog. Small earthquake coverage varies, and no as-of revision stream is available for the global comparison. In the evaluation archive the issue table and release manifest are pinned. Download the [V5.23 source zip](https://github.com/azaho/sci-archive1/releases/download/sci-06/06f1084f1a744733582e3a63a15947e064177f533a4b86e4f26b2d410d2df3b2.zip) and put its files/data under $QUAKE_WORKDIR/oaf/files/data. Its scored table contains both probabilities and verification fields. Only forecast columns are projected before the forecast lock.

Use a fresh working copy with an empty results/escalation/dev directory for the following stages. Keep the evaluation directory out of this copy. Save the original archive for comparison. Compiler and numerical library versions can affect exact floating point hashes.

```sh
python -m escalation.panel
python -m escalation.temporal
python -m escalation.forward
python -m escalation.climb plan
python -m escalation.climb select
python -m escalation.audit
```

For a complete assessment replay, use a separate copy and the evaluation archive. Initially place only results/oaf/issues.csv, results/oaf/manifest.csv and results/escalation/evaluation/previous_geometry.csv from that archive alongside the frozen development project. The geometry file lists only previously considered origins, time windows and disks across six prior panels. It supports seed exclusions and overlap checks. With the sources above installed, run these commands once, in order.

```sh
bash etasfast/build.sh
python -m escalation.evaluate forecast
python -m escalation.evaluate outcomes
python -m escalation.score
python -m escalation.audit
```

The score code uses the original binary forecast for every eligible row, including weeks with no target. Archive-only checks can be run without external sources by combining the two distributed archives in a separate directory and running python -m escalation.audit.
