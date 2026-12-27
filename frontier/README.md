# Local seismicity and depth calibration

This research package builds on the [eight-network study](../adaptive/README.md). It includes both models, their chronological development predictions, selection records, protocols and source acquisition scripts. See [study rules](PROTOCOL.md), [blind proposal specification](AGENT.md), [fixed weights](../results/frontier/dev/selection.json), [all attempted steps](../results/frontier/dev/rounds.csv) and [training diagnostics](../results/frontier/dev/metrics.csv). The evaluation archive is unnecessary for prediction. Do not use this model for operational alerts.

The prior eight-network model and ETAS context correction were refitted using ten networks. The ETAS correction now also receives days with activity, occurrence counts in the immediate neighborhood of the seed, depths, alignment and the spread of the 48-hour cluster. The equal-weight forecast of these two comparators is the starting point for a six-proposal search. In the selection record, parent denotes that equal-weight starting point. In the evaluation tables it is called anchor. Two additions passed the development requirements, giving 37.5% to the initial average, 37.5% to an endemic and burst activity model and 25% to a magnitude-band model.

## Rebuild the development data

Follow [adaptive/README.md](../adaptive/README.md) with a new QUAKE_WORKDIR to install the environment, build the prior regional and adaptive tables and verify adaptive.audit. The archive includes all prior development dependencies apart from the raw regional catalogs and the large tables rebuilt from them. Download the two small OpenSHA resources per [adaptive/RJ.md](../adaptive/RJ.md) for the scientific comparison and tests. The learned model can forecast without them. Two additional regional archives are required. Use pinned source scripts and the same software versions for hash reproducibility.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cp -R frontier/sources "$QUAKE_WORKDIR/reserve"
python -m pip install --target "$QUAKE_WORKDIR/reserve/bmkg/.deps" zstandard==0.25.0 selectolax==0.4.6
python "$QUAKE_WORKDIR/reserve/bmkg/acquire.py"
python "$QUAKE_WORKDIR/reserve/sgc/acquire.py"
python -B -m frontier.data
python -B -m frontier.audit
python -B -m pytest -q -p no:cacheprovider frontier adaptive regional escalation
python -B -m frontier.predict frontier/example/seeds.csv frontier/example/catalog.csv forecast.csv
```

If using uv, replace python -m pip install with uv pip install --python "$(which python)". The BMKG script downloads a pinned parser and source archive and verifies them before running the parser. The additional sources are the [BMKG RepoGempa archive](sources/bmkg/README.md) and a [Santander subset attributed to Colombia’s SGC](sources/sgc/README.md). Credit BMKG and Agapitus Keyka Vigiliant, *Earthquakes in Indonesia*, v2, [DOI 10.34740/kaggle/ds/1934565](https://doi.org/10.34740/kaggle/ds/1934565), and the SGC and mirror maintainers. The BMKG compilation uses CC BY 4.0. Our transformations select region, depth, magnitude and completeness windows. The Santander mirror's terms and query footprint are unclear. The earlier network attribution and use restrictions continue to apply. The packages omit raw earthquake catalogs. Review applicable licenses before reuse.

## Forecast interface

Use the exact input headers in [the synthetic example](example/seeds.csv) and [example observations](example/catalog.csv). Supply a string seed identifier, UTC milliseconds in ms_time, reported mag, depth in km, lat, lon and region. Region must be Indonesia or Santander. Catalog columns are region, UTC time t in integer milliseconds, lat, lon, depth, mag. Supply all reported M≥2.95 events with depths from −5 through 700 km within the study rectangle covering 730 days before each seed through 48 hours afterward. The miniature examples demonstrate the format only. The forecast wrapper truncates observations to the appropriate times for each seed. Only use records actually available by the cutoff. The caller is responsible for cohort selection, coverage, timing and sequence separation.

The weekly probabilities p4, p5 and p6 are nested. Do not sum them. The below flags show eligibility for each first-crossing comparison at cutoff. The etas columns are the calibrated temporal ETAS reference with the same additional regional and depth summaries. The seed and magnitude scale belong to the local network. This estimator is separate from the USGS product.

## Reproduce selection or assessment

In a clean copy retaining all earlier development dependencies, use an empty results/frontier/dev and run with python -B -m in this order. Use frontier.data, frontier.forward, frontier.search proposals, frontier.search plan, frontier.search select and frontier.audit. The fixed network indicators were expanded while preserving the earlier recipe. The file scores are reported only as selection diagnostics. Code, forward probabilities and chosen weights are checked by local hash chains. Hardware, software and compiler differences may affect byte-level hashes.

For a historical replay in a separate assessment installation, retain the original development files, rebuild training data and add only results/frontier/evaluation/overlap_geometry.csv from evaluation. Run frontier.evaluate forecast, frontier.evaluate replay, frontier.evaluate outcomes, frontier.score, frontier.project and frontier.audit. The evaluation archive also supports auditing the stored results without downloading any catalogs.
