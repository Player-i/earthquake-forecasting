# Taiwan CWA GDMS earthquake catalog

The Taiwan Central Weather Administration (CWA) [Geophysical Database Management System](https://gdms.cwa.gov.tw/) is the source of the catalog. Direct access was unavailable here. Acquisition uses only native-format GDMS earthquake catalog exports and their [file index](https://github.com/jimmymochi/taiwan-seismicity-analysis/blob/d6fd490d98cbe60e35d5219c1cc06811c002d3d9/地震目錄/資料索引.md) from a third-party mirror maintained by jimmymochi. The mirror is pinned to commit `d6fd490d98cbe60e35d5219c1cc06811c002d3d9`. The study uses no derived feature tables, models, forecasts or scores from the mirror.

## Reproduction

Run `python acquire_taiwan.py --output taiwan` with Python 3.10+ and PyArrow. The script uses SHA-256 to check each downloaded or cached source, verifies unique combinations of time, epicenter, depth and magnitude, and checks the Parquet files after writing. The adjacent JSON manifests give exact URLs, hashes, row counts and PyArrow version. Parquet byte hashes can vary across writer versions.

| File | UTC start, inclusive | UTC end, exclusive | Records with ML ≥ 2.95 |
| --- | --- | --- | ---: |
| train.parquet | 2000-01-01 | 2017-01-01 | 26,774 |
| test.parquet | 2017-01-01 | 2026-01-01 | 21,643 |

Use `--split train` or `--split test` to write one partition. The 2016–2017 input contains records on both sides of the cutoff. Each partition filters by UTC year before selecting records by magnitude. IDs link directly back to the pinned input files.

| Field | Source and units |
| --- | --- |
| id | String in the form `cwa:GDMS_2016-2017:000001`. The final number is the one-based data record excluding the header. The source has no event identifier. |
| t | UTC origin time as signed 64-bit Unix milliseconds. GDMS reports centiseconds. The source index specifies UTC. |
| lat, lon | Decimal degrees north and east to four decimal places. |
| depth | Catalog depth in kilometers to two decimal places. |
| mag | Unconverted CWA local magnitude ML to two decimal places. |

## Scope and limitations

The source query window covers 21–26°N, 119–123°E and 0–70 km depth. The 13 exports include observations in all 312 months. The source index describes the 2011 file as a combination of two original downloads to include December 31. The 2024–2025 file was separated by year from a longer native download. The archived files lack original query totals and event-type flags. All entries are treated as earthquake solutions as cataloged by GDMS. The mirror cannot independently establish complete detection, rule out misclassified events, or reconstruct real-time reporting delays and revisions.

The mirror has no explicit license. The national data provider's redistribution terms could not be verified here. Credit CWA GDMS and the mirror. Distribute the acquisition script and provenance in place of copied data unless permission for redistribution is established.
