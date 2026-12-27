# Weekly escalation, regional models and later updates

Read [the fixed design](PROTOCOL.md) and [the blind proposal contract](AGENT.md). This is a research model for local event probabilities. It is unsuitable for issuing alerts. No public forecasts, messages or scheduled actions are created.

## How to run

Use a fresh copy of the development package, from its root. The archive contains the original escalation development package as a dependency plus the renewed models. Use Python 3.13, NumPy 2.5.3, pandas 3.0.5, SciPy 1.18.1, scikit-learn 1.9.1 and PyArrow 22.0.0. For spatial benchmarking and synthetic tests also install pytest, GCC, OpenMP and libmvec. The standard-library audit works without fitting, network access or third-party dependencies.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m renewal.audit
python -m renewal.predict renewal/example/seeds.csv early.csv --history escalation/example/history.csv
python -m renewal.predict renewal/example/late.csv late.csv
bash etasfast/build.sh
python -m pytest -q renewal escalation
```

Use the supplied example headers and field order. Both examples are synthetic. Each early input line identifies a seed event with its unique id, ms_time as UTC epoch milliseconds, raw magnitude mag, depth in km and epicenter lat, lon in degrees. The early history supplies id, elapsed milliseconds ms since that seed, mag and r equal to the epicentral distance divided by the forecast disk radius. The disk radius in km is max(10,10^(-2.44+0.59×mag)) with seed magnitude. Include every event after the seed through 48 hours with raw magnitude at least 2.95 and depth from −5 to 700 km within the disk. The 7-day week starts at the first whole hour strictly after cutoff.

Later issues also require the issued radius, age at catalog cutoff and start time from seed in days, n3 through n7 as cumulative observed counts excluding the seed, lag in days since a matching earlier snapshot and inc3 through inc5 as increases since then. If no matching history is available set lag and all three increments to zero. Review cohorts.increments for exact filters. The region must be unchanged. Raw M≥3.95 seeds and 10–60 days of observed activity are the intended late research scope. Use lat,lon of the seed in both paths. For future use, the caller is responsible for checking catalog version, observation completeness, geographic eligibility, disjointness and snapshot chronology. Output below4 through below6 indicates first-crossing eligibility relative to reported history. The three probabilities are nested, so they cannot be added. All predicted weeks include the possibility of no event.

## Reproduction

For the original sources, digest records and data layout, see [escalation/README.md](../escalation/README.md). Use an isolated reproduction copy with an empty results/renewal/dev directory and the unchanged results/escalation/dev. Set QUAKE_WORKDIR so the pinned catalog is at $QUAKE_WORKDIR/world/catalog/catalog.parquet. Keep assessment data outside this working copy.

```sh
python -m renewal.data
python -m renewal.forward
python -m renewal.search plan
python -m renewal.search select
python -m renewal.audit
```

Development includes 14,761 early sequences and 71,703 later weeks from 18,440 seeds in 2000–16. Validation covered 8,561 and 43,151 weekly decisions respectively. Multiple weeks on one seed always remain in the same fold. Ledgers in results/renewal/dev record every forward proposal, weights, low-frequency cells excluded from optimization, fold diagnostics and SHA-256 hashes. An attempt to execute the third agent's incomplete file before its delivery caused a tuple error. That attempt produced no forecasts or scores. Its diagnostic in forward/r03_unfinished_draft.json is preserved for provenance, so a clean replay can have a different manifest checksum. The agent independently finished its assigned code without access to that diagnostic. No proposal was changed in response to scores.

For assessment-only reproduction in a separate directory, first add renewal/releases.csv, results/oaf/issues.csv, results/oaf/manifest.csv and the three geometry-only files older_issued.csv, earlier.csv and aliases.json under results/renewal/evaluation from the evaluation package. The geometry lists were projected from prior panels by renewal.metadata in the original project. Use the extracted USGS source under $QUAKE_WORKDIR/oaf/files/data. The archive's scored table contains weekly predictions and outcomes in the same physical file. Only forecast fields are projected during prediction. The global source is a single retrospective catalog, so cases and labels are derived in separate passes. With the dependency builds above complete, use the following order.

```sh
python -m renewal.evaluate forecast
python -m renewal.evaluate outcomes
python -m renewal.score
python -m renewal.audit
```

For a score-only check without outside data, extract both supplied archives together in a fresh directory and use python -m renewal.audit. The audit checks internal hashes, step selection, archived weekly probabilities, risk sets and scores. These archives are retrospective research records. No hash provides a third-party timestamp. Never fit on the released assessment outcomes.
