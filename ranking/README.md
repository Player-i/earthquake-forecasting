# Within-network earthquake risk ranking

The [frozen design](PROTOCOL.md) describes the experiment. The [agent contract](AGENT.md), [development results](../results/ranking/dev/metrics.csv), [attempted steps](../results/ranking/dev/rounds.csv), [final weights](../results/ranking/dev/selection.json) and [Bayesian aftershock calculation](BAYES.md) are included. The model is for retrospective research. Do not use it as an operational warning system.

## Rebuild and verify

Use this development release by itself. It includes the earlier models and their chronological development forecasts. Follow [frontier/README.md](../frontier/README.md), including its links to older installation steps, to populate a fresh QUAKE_WORKDIR, build the previous development tables, install dependencies and obtain the two pinned OpenSHA resource files. Technical dependencies include Python 3.13.5, pandas 3.0.5, NumPy 2.5.3, SciPy 1.18.1, scikit-learn 1.9.1 and PyArrow 22.0.0, plus Linux, GCC, OpenMP, libmvec, shapely, pytest and the source-specific parsers. Acquisition requires network access. The packages omit raw regional recordings. No scored study data are required for inference.

The new networks are [western China, CENC](sources/china/README.md) and [the Philippines, PHIVOLCS](sources/philippines/README.md). Both are research mirrors. See the source notes for license limits, coordinates, filtering, timestamp precision, deduplication, provenance and magnitude definitions. Credit CENC, PHIVOLCS and the named mirror authors. The new model is applied only within the rectangles fixed in the protocol.

From the extracted project root, after rebuilding the earlier development data, run

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cp -R ranking/sources "$QUAKE_WORKDIR/ranking"
python "$QUAKE_WORKDIR/ranking/china/acquire.py"
python "$QUAKE_WORKDIR/ranking/philippines/acquire.py"
python -B -m ranking.data
python -B -m ranking.audit
python -B -m pytest -q -p no:cacheprovider ranking frontier adaptive regional escalation
python -B -m ranking.predict ranking/example/seeds.csv ranking/example/catalog.csv output.csv
```

The two raw catalog partitions have separate digests. The study uses pre-2017 network records to fit local ETAS parameters and choose proxy network weights. Neither of the new networks supplies labels for training or selecting the correction. Past events can enter the 730-day background for later issues without updating the model.

## Prediction inputs and outputs

Follow the exact headers in [seeds.csv](example/seeds.csv) and [catalog.csv](example/catalog.csv). The examples are synthetic. Supply a unique string seed ID, UTC origin time ms_time in integer milliseconds, magnitude mag, depth in km, coordinates lat and lon, and region WestChina or Philippines. Include the complete relevant regional catalog, from 730 days before each seed through 48 hours afterward. The catalog has region, UTC milliseconds t, lat, lon, depth and mag. Include M≥2.95 only and use the reported local magnitudes. Use the study rectangles and supply only data available at issue time. Before prediction, apply the documented completeness and overlap criteria. The CLI checks each window separately. Its smallest example tests formatting, not completeness.

Columns p4, p5 and p6 are nested weekly risk probabilities. The below flags indicate first-crossing eligibility through the observation cutoff. The etas columns are calibrated ETAS with the full history feature set, prior is the transferred ten-network model, and bayes is the fixed-completeness Bayesian Reasenberg–Jones calculation. These estimates are distinct from agency releases. Do not sum the three exceedance probabilities.

## Rerun the analysis

For a new selection reproduction retain all earlier experiments, start with empty results/ranking/dev and run ranking.data, ranking.search proposals, ranking.search plan, ranking.search select and ranking.audit using python -B -m for each. The original plan hashes cover the model and scoring code available at lock time. The prediction wrapper and historical comparison script were added separately afterward. A fresh plan can differ in source digests. Software and hardware differences can also change floating point hashes.

In a separate assessment installation, retain the original selection digests, rebuild development data and copy only results/ranking/evaluation/overlap_geometry.csv from the assessment release. Use python -B -m for ranking.evaluate forecast, ranking.evaluate replay, ranking.evaluate outcomes, ranking.score, ranking.project, ranking.rank and ranking.audit in order. The secondary historical script ranking.historical requires raw study files from all four experiments. It runs a single Bayesian reference on the existing issued histories with no model changes. Full raw records are not redistributed. The verification-only package can recompute the reported point estimates from anonymized forecasts without downloading any catalog. Keep it separate from all training.
