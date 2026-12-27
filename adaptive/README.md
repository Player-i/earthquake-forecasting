# Regional recalibration of weekly earthquake forecasts

This is the development release for the eight-network experiment. See [the protocol](PROTOCOL.md), [agent instructions](AGENT.md), [selection record](../results/adaptive/dev/selection.json), [all attempted steps](../results/adaptive/dev/rounds.csv) and [OpenSHA generic replay](RJ.md).

The recipe forecasts a weekly probability of at least one locally reported M4+, M5+ and M6+ event. It consumes an active sequence through 48 hours and preceding earthquake counts from the same network within 100 km, 300 km and the regional catalog. Seven agents proposed corrections. The pre-2017 search retained two. The previous regional blend refitted on eight networks supplies a quarter of the final probability. A partially pooled local correction supplies a quarter, and a model for changes in magnitude distributions and local rates supplies half. All estimates are experimental. Do not use them as emergency alerts.

## Sources and installation

Use the [earlier setup](../regional/README.md) from a clean copy of this release to obtain the original five networks and their four development tables. The older evaluation release is unnecessary. This package includes the earlier code and trained choices. Source records remain with original providers. New source notes and credit are in [Chile](sources/chile/README.md), [New Zealand](sources/nz/README.md) and [Turkey](sources/turkey/README.md). In particular, credit Boğaziçi Üniversitesi Kandilli Rasathanesi ve Deprem Araştırma Enstitüsü Bölgesel Deprem-Tsunami İzleme ve Değerlendirme Merkezi. The Turkish mirror was compared against a Kandilli extract, and the secondary source specifies noncommercial use. Credit GeoNet and Chris Rollins for the New Zealand source and CSN and mirror maintainers for Chile. Check source terms before redistribution or commercial use.

The tested environment is Linux, Python 3.13.5, pandas 3.0.5, NumPy 2.5.3, PyArrow 22.0.0, SciPy 1.18.1 and scikit-learn 1.9.1 with pytest, shapely, GCC, OpenMP and libmvec. All commands below run from the extracted root. Do this in a new directory. Separate the scored archive from this installation. The acquisition commands download raw source catalogs, check pinned hashes and write separate partitions. The training commands read development rows only and check source digests, including the existence and hashes of later partitions. No assessment labels, forecast files or scores are needed for prediction.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export QUAKE_WORKDIR="$PWD/local-work"
mkdir -p "$QUAKE_WORKDIR"
cp -R regional/sources "$QUAKE_WORKDIR/regional"
cp -R adaptive/sources "$QUAKE_WORKDIR/adaptive"
for path in japan/acquire.py pacific/acquire_taiwan.py italy/acquire.py mx/prepare.py
do
  python "$QUAKE_WORKDIR/regional/$path"
done
for src in chile nz turkey
do
  python "$QUAKE_WORKDIR/adaptive/$src/acquire.py"
done
bash etasfast/build.sh
python -B -m regional.panel
python -B -m adaptive.data
python -B -m adaptive.audit
python -B -m adaptive.predict adaptive/example/seeds.csv escalation/example/history.csv adaptive/example/background.csv output.csv
```

Download the two small OpenSHA tables as specified in [RJ.md](RJ.md) for the offline reference or its tests. They are unnecessary for learned-model inference. Run python -B -m pytest adaptive regional escalation to check the time boundary, nested probabilities, data handling and reference calculations.

## Forecast interface

Use the exact example headers. All times are integer milliseconds in UTC. A seed row provides id, ms_time, mag, depth in km, lat, lon and region (Chile, NewZealand or Turkey). Locations and reporting ranges must satisfy [the protocol](PROTOCOL.md). Use unique string identifiers. The history file supplies id, ms from seed, mag and normalized epicentral radius r. Supply every M≥2.95 aftershock in chronological order over (0,48h] within max(10,10^(-2.44+0.59×mag)) km. At least one is required. The background file has region, t, lat, lon, mag, with all M≥2.95 in each study rectangle over the previous 730 days. It must include only appropriately screened records available at issue time. Context excludes the seed time and later rows for each issue. Apply the same cohort and nonoverlap rules as the study when assembling examples. The bundled examples are synthetic and intentionally tiny.

The below flags indicate first-crossing eligibility, given the observed seed and aftershocks. The p columns are nested weekly probabilities, et is raw temporal ETAS, q is the previous recipe refitted on eight networks, and context is ETAS recalibrated with history and regional inputs. Do not add the probabilities. This forecast wrapper was created for use after the model freeze and checked against all assessment forecasts. It does not change any predictions.

## Reproducing model selection and verification

To repeat selection, use another clean copy retaining all regional dependencies and start with an empty results/adaptive/dev. After source preparation and rebuilding regional.panel, run these modules with python -B -m in order. The sequence is adaptive.data, adaptive.forward, adaptive.search proposals, adaptive.search plan, adaptive.search select, adaptive.audit. An offline source-code hash may differ after adding the inference wrapper. Floating point results can also depend on library and compiler versions. Do not change the recipe using any verification file.

For the separate, scored historical replay, use a fresh copy of development with its original hashes, the rebuilt training tables, OpenSHA resources and results/adaptive/evaluation/overlap_geometry.csv from the evaluation archive. Run adaptive.evaluate forecast, adaptive.evaluate replay, adaptive.evaluate outcomes, adaptive.score, adaptive.project and adaptive.audit in order. The evaluation archive additionally provides a Python-only verification of all paired losses using an anonymized projection. The local hash chain checks integrity. It provides no third-party timestamp.
