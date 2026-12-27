# First crossings in five regional earthquake catalogs

These research models issue weekly probabilities for M4+, M5+ and M6+ given the first 48 hours of a reported active sequence. They do not estimate damage, provide emergency alerts or identify exact earthquake times. Each target uses its network’s reported magnitude. Magnitude types, depth ranges and reporting completeness differ. Never use an outcome file for fitting or deciding which model to keep.

Read [the study design](PROTOCOL.md) and [the blind contract](AGENT.md). Regional input data are available through the source scripts below. The development download includes code, SHA-256 digests, parameters, the earlier global training package, and all forward development predictions. It omits the raw regional observations and four derived training tables. The complete training files are in the project workspace.

## Sources and split

| Source and provenance | Study rectangle and convention | Assessment end, exclusive UTC |
|---|---|---|
| [Japan Meteorological Agency](sources/japan/README.md) | 25–47°N, 123–150°E, natural earthquakes in final bulletins, primary magnitude | 2023-12-31 |
| [Taiwan Central Weather Administration, GDMS](sources/pacific/README.md) | 21–26°N, 119–123°E, ML and depth 0–70 km | 2026-01-01 |
| [National Observatory of Athens](sources/italy/README.md) | 33–42°N, 19–29°E, local magnitude | 2026-01-01 |
| [INGV, ISIDe](sources/italy/README.md) | 36–47°N, 6–19°E, mixed reported magnitudes, lower limit 3.0 | 2026-01-01 |
| [Servicio Sismológico Nacional, UNAM](sources/mx/README.md) | 12–33°N, 119–86°W, reported magnitude | 2025-09-01 |

The Japan Meteorological Agency’s [Seismological Bulletin of Japan](https://www.data.jma.go.jp/eqev/data/bulletin/hypo.html) was decoded by u1oishi-hallows/quake-timeline. Our project filtered and converted that derivative. Credit the ISIDe Working Group (2007), [Italian Seismological Instrumental and Parametric Database](https://doi.org/10.13127/ISIDE), the NOA Institute of Geodynamics, Taiwan CWA GDMS and SSN UNAM. The network providers retain rights in their observations. Sources are pinned public mirrors. See each source note for the transformation, terms and residual coverage issues. Several catalogs lack per-event type flags and live revision histories.

Use training targets from 2000 until 28 days before 2017. All evaluation seeds begin on or after January 1, 2017, with complete observation and forecast windows by the listed end. National network records can describe earthquakes also present in global catalog studies. The fully disjoint sensitivity uses prior study geometry only after the selections are frozen.

## Running locally

We used Python 3.13.5, NumPy 2.5.3, pandas 3.0.5, PyArrow 22.0.0, SciPy 1.18.1, scikit-learn 1.9.1, shapely, pytest, GCC, OpenMP and libmvec on Linux. Byte-level hashes may differ with other library, platform or compiler versions. Run from the root of a clean extracted development copy. Supply an empty scratch directory as QUAKE_WORKDIR. Downloading sources requires public network access. Each preparation script writes separate training and later partitions. Only the training partition is used for fitting.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export QUAKE_WORKDIR="$PWD/local-work"
mkdir -p "$QUAKE_WORKDIR"
cp -R regional/sources "$QUAKE_WORKDIR/regional"
for path in japan/acquire.py pacific/acquire_taiwan.py italy/acquire.py mx/prepare.py
do
  python "$QUAKE_WORKDIR/regional/$path"
done
bash etasfast/build.sh
python -m regional.panel
python -m regional.audit
python -m pytest -q regional escalation
python -m regional.predict regional/example/seeds.csv escalation/example/history.csv example-output.csv
```

The prediction example is synthetic. Use the exact headers in the two examples. The seed table includes id, ms_time in UTC epoch milliseconds, raw magnitude mag, depth in km, latitude lat, longitude lon and region using the exact capitalization of the five study regions. The history file supplies the seed id, time from seed ms in milliseconds, magnitude mag and normalized epicentral radius r. Provide M≥2.95 aftershocks in chronological order, within the first 48 hours and within radius max(10, 10^(-2.44+0.59×mag)) km based on the seed magnitude. At least one such event is required. Use observations available at cutoff and enforce the network and overlap restrictions for deployment inputs.

The below flags indicate which thresholds would be first crossings relative to what was seen. The p columns are nested forecasts of at least one event in each band. Do not sum them. The etas columns are the independent temporal ETAS fits for that region. The selected model refits its statistical components from training data, with the same locked mixture. It does not need any scored regional assessment files.

## Replicating the study

In a new development copy with empty results/regional/dev and the other dependencies intact, run regional.panel, regional.reference, regional.forward, regional.search plan, regional.search select and regional.audit with python -m in order. The inherited escalation parameters and weights are used without revising the earlier study. The temporal ETAS implementation uses the same 800,000-pair likelihood budget described in escalation/PROTOCOL.md. The spatial reference starts with the Southern California ETAS fit through 2013. Its local variant estimates the regional M4+ fraction and a shared within-band magnitude slope using each region’s development aftershocks and 100 equivalent observations from the prior mark distribution. No event from evaluation is used in the update.

For an assessment replay only, place results/regional/evaluation/overlap_geometry.csv from the evaluation archive alongside the development installation in an isolated new directory, after rebuilding the source tables. Run python -m regional.evaluate forecast, then python -m regional.evaluate outcomes, python -m regional.score, python -m regional.project and python -m regional.audit. The releases are historical. No hashes provide a trusted external timestamp. For score verification without any downloads use the standalone audit in the evaluation archive.
