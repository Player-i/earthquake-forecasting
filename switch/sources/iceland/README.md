# Icelandic Meteorological Office earthquake catalog

Run `python acquire.py` with NumPy, pandas and PyArrow. It downloads the frozen source if absent, checks its SHA-256 and writes `train.parquet` and `test.parquet` next to the script. Only development counts are printed.

## Source and coverage

The Icelandic Meteorological Office (Veðurstofa Íslands) publishes the SIL earthquake lists in its [weekly archive](http://hraun.vedur.is/ja/viku/). Brynjólfur Gauti Jónsson compiled the weekly files in the R package [jardskjalftar](https://github.com/bgautijonsson/jardskjalftar/tree/bcee2a80dc739be8a6f4ea6c05b80def58c85173). The upstream package declares GPL version 3 or later. See `UPSTREAM_LICENSE.md` for its license. The package is a third-party historical mirror.

* The [source data](https://raw.githubusercontent.com/bgautijonsson/jardskjalftar/bcee2a80dc739be8a6f4ea6c05b80def58c85173/data/jardskjalftar.rda) have SHA-256 `925662aa1d568f0c5ba4867990bddddd20ce4b154b72628a414057734a659f10`.
* The [build script](https://github.com/bgautijonsson/jardskjalftar/blob/bcee2a80dc739be8a6f4ea6c05b80def58c85173/data-raw/DATASET.R) requests weeks 1–53 for 1994–2023. The [reader](https://github.com/bgautijonsson/jardskjalftar/blob/bcee2a80dc739be8a6f4ea6c05b80def58c85173/R/download_jsk_data.R) builds GMT timestamps to whole seconds, reads depth from `dypi`, and stores longitude then latitude as WGS84 XY points. Failed weekly requests can return empty tables.
* The [data file commit](https://github.com/bgautijonsson/jardskjalftar/commit/75395a199aa7a228bd8e6e215f96c787706ccd9a) dates to November 15, 2023. The conversion therefore excludes 2023. Development runs from 2000-01-01 inclusive to 2017-01-01 exclusive. Evaluation runs from 2017-01-01 inclusive to 2023-01-01 exclusive. Boundaries use UTC.

## Conversion

The Python reader is specific to the verified R archive. It reads the R version 2 XDR numeric vectors and WGS84 points, checking the first event against the mirror's 1994 example. In R, the equivalent source columns are `as.numeric(jardskjalftar$time)`, `jardskjalftar$depth`, `jardskjalftar$ml` and `sf::st_coordinates(jardskjalftar)` in X, Y order.

Output columns are `id` (prefix `imo-sil:` and the one-based source row), `t` (UTC Unix milliseconds), `lat` and `lon` (degrees), `depth` (km), and `mag` (local magnitude ML). The source has two magnitude columns. Of the 287,671 development records with valid depth in the recommended area, 41 have the missing-value code −9.99 for `ml` and 3,242 for `m`. We use `ml` consistently, without substitution or conversion to moment magnitude. Its values match the published precision of 0.01 to within 1e−12. Restoring that precision before thresholding keeps values such as 2.9499999999999997 at the intended inclusive 2.95 boundary.

The files retain all valid locations, depths from −5 to 700 km inclusive and ML ≥ 2.95. The script drops repeated rows with identical time, coordinates, depth and ML, preserving distinct locations that share a time. Rows are sorted stably by UTC time and read back for verification.

## Development coverage

For local analysis, use 62° ≤ latitude < 68° and −26° ≤ longitude < −12° to include Iceland and adjacent offshore activity while excluding remote network reports. The development file has 2,208 qualifying events across the full footprint, including 1,823 in this area. Before magnitude filtering the area contains records in all 204 development months. Only May 2, 2010 has no reports. A missing report can reflect quiet conditions or missing data. These checks do not establish complete detection at ML 2.95. Coverage can vary offshore and during swarms. No evaluation event counts or performance measurements informed these choices.
