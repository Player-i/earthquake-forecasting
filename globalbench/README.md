# Global M4+ benchmark and research model

**Development and evaluation ship separately.** The development archive contains the training rows, 12 proposals, fixed model recipes and reference code. The two historical input tables support integrity checks without supplying USGS probabilities or outcome labels. Use this copy to generate research forecasts. The evaluation archive also contains the test cases, all released outcomes, reports and separate earlier studies. Its verification data have been scored. Never use them for further model selection.

See [the design](PROTOCOL.md), [the feature contract](AGENT.md), [the proposal order](ideas.txt) and [the ETAS equations](ETAS.md). The chronological benchmark is a historical replay with revised events. No program here publishes forecasts or makes a real-time hazard assessment.

## Development environment and model use

Run from the root of a new extracted copy. Python 3.13.5 on Linux, NumPy 2.5.3, pandas 3.0.5, SciPy 1.18.1, scikit-learn 1.9.1, PyArrow 22.0.0 and a single BLAS thread were used for the numerical run. The checks compare files exactly and can detect platform-level rounding changes.

```sh
export QUAKE_ROOT="$PWD" QUAKE_WORKDIR="$HOME/quake-work"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=2
python -m pip install -r requirements.txt pyarrow==22.0.0
sha256sum --quiet -c SHA256SUMS
python -m pytest -q globalbench
python -m globalbench.search select
python -m globalbench.predict mainshocks.csv history.csv probabilities.csv
```

[The primary forecast command](predict.py) regenerates only the retained components from the frozen development files. No test labels, forecast probabilities from another agency, external services or pickle files are needed. Its two input CSV files must have the following exact headers.

* `id,ms_time,mag,depth` contains one mainshock per row, origin time as UTC epoch milliseconds, raw magnitude ≥3.95 and depth in km.
* `id,ms,mag,r` contains all in-circle M≥2.95 earthquakes after that mainshock through the 48-hour cutoff. Here `id` is the associated mainshock ID, `ms` is **elapsed** milliseconds and `r` is epicentral distance divided by forecast radius. Sort within ID by time. At least one event is required. Each radius equals max(10,10^(-2.44+0.59 M)) km. Depth range is −5 to 700 km.

The command expects the caller to have already applied the activity, geographic scope, isolation, source quality and as-of checks in the protocol. It checks the supplied feature ranges and clocks and writes a new output file with epoch boundaries, raw temporal ETAS probability and primary M4+ probability. The test in test_benchmark.py checks prediction parity against all 1,427 held-out forecasts in the evaluation copy.

## Verification from supplied extracts

In the full evaluation archive, `python -S -m globalbench.audit` uses only the standard library. It replays mixing from recorded development predictions, verifies calendar and ID separation, and recomputes point estimates. The following commands also refit the ETAS curves, recompute proposals, rebuild predictions, resample and check the separate spatial sensitivity.

```sh
python -m globalbench.physics
python -m globalbench.search lock
python -m globalbench.search select
python -m globalbench.evaluate
python -m globalbench.spatial
python -m globalbench.evaluate --score 62c36a12768463ebb3a8bc51c6c828a084dd5c53b4d9d58667ab83560a7125e3
python -m globalbench.spatial 98cb3539fc9d163ba7d83422e28fe080472833faf63749eb8961f57acb1387a3
python -m globalbench.relative
python -m globalbench.audit
sha256sum --quiet -c SHA256SUMS
```

The spatial sensitivity uses the previous SCEDC fit and [transfer implementation](https://github.com/Player-i/earthquake-forecasting). It integrates historical parents over a circle using their observed radial positions. Isotropy makes the integrated mass independent of azimuth up to numerical quadrature. All later descendants use the existing central-parent retention approximation. The full report can be rendered by running `python results/globalbench/report.py` with ReportLab 4.4 and Liberation fonts installed.

## Rebuild source histories

These public sources supply event times and locations. Full catalogs are external to both packages. Run only in a separate evaluation copy, keeping the supplied files for byte checks. Each command assumes the previous environment setup. A direct live USGS query was unavailable from the research environment.

```sh
W="$QUAKE_WORKDIR/world"
mkdir -p "$W/catalog" "$W/geophysics"
curl -fLsS https://raw.githubusercontent.com/Abdelrahman-0-20/earthquake-prediction-model/5dc9cbb66ee5bb95195da019f6831bdf0bed7548/data/processed/earthquakes.parquet -o "$W/catalog/catalog.parquet"
for i in 2 3 4 5 6; do
  curl -fLsS "https://raw.githubusercontent.com/mrchzrbd/Earthquake-Prediction/59c2ec047480e01fb45dfa8a3a76b43576d8e6c1/Dataset/Eartquakes-1990-2023-$i.csv" -o "$W/catalog/part$i.csv"
done
curl -fLsS https://raw.githubusercontent.com/fraxen/tectonicplates/339b0c56563c118307b1f4542703047f5f698fae/original/PB2002_steps.dat.txt -o "$W/geophysics/PB2002_steps.dat.txt"
(cd "$W/catalog" && sha256sum --quiet -c "$QUAKE_ROOT/globalbench/sources.sha256")
python -m globalbench.catalog train "$W"
python -c 'from globalbench.features import geodata; from pathlib import Path; import sys; geodata("train",Path(sys.argv[1]))' "$W"
python -m globalbench.physics
python -m globalbench.search lock
python -m globalbench.search select
python -m globalbench.catalog test "$W"
python -m globalbench.evaluate --folder "$W"
python -m globalbench.spatial
python -m globalbench.evaluate --folder "$W" --score 62c36a12768463ebb3a8bc51c6c828a084dd5c53b4d9d58667ab83560a7125e3
python -m globalbench.spatial 98cb3539fc9d163ba7d83422e28fe080472833faf63749eb8961f57acb1387a3
python -m globalbench.relative
python -m globalbench.recount "$W"
python -m globalbench.audit
```

The keyed [USGS ComCat mirror](https://github.com/Abdelrahman-0-20/earthquake-prediction-model/tree/5dc9cbb66ee5bb95195da019f6831bdf0bed7548) controls triggers, all M≥2.5 events and targets. The [supplement](https://github.com/mrchzrbd/Earthquake-Prediction/tree/59c2ec047480e01fb45dfa8a3a76b43576d8e6c1/Dataset) contributes only earthquake rows with 0.95≤M<2.5. These rows lack original IDs. Remove exact repeats, then drop a supplemental event within two seconds and five km of a preceding or simultaneous catalog event. This conservative screen may both miss revisions and remove genuine close pairs. Raw earthquake counts and missing dates appear in the two screen files. Geographic proximity does not imply comparable detection.

The [PB2002 step table](https://github.com/fraxen/tectonicplates/tree/339b0c56563c118307b1f4542703047f5f698fae) derives from [Bird, 2003](https://doi.org/10.1029/2001GC000252). Credit Peter Bird, Hugo Ahlenius (Nordpil) and csterling, [Open Data Commons Attribution 1.0](https://opendatacommons.org/licenses/by/1-0/). The distributed version dates to 2014 and contains minor edits. We treat this as fixed geographic context. No dated GNSS, stress or focal-mechanism product was substituted. Nearest great-circle arc ties use the first row.

For the issued comparison, the previous studies provide the U.S. Geological Survey forecast versions, technical metadata and the 47 historical targets. The current research layer has no direct access to the complete operational histories. Keep the previously frozen prospective study and all associated reservations separate from this research candidate.
