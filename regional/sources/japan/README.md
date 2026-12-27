# Japan final-bulletin extract

Source — [Japan Meteorological Agency, Seismological Bulletin of Japan, hypocenter data](https://www.data.jma.go.jp/eqev/data/bulletin/hypo.html).

**Processing statement.** [u1oishi-hallows/quake-timeline at 965ad8bf](https://github.com/u1oishi-hallows/quake-timeline/tree/965ad8bfc77b2ae583c8f02d7a7b519dbbe8da51) decoded JMA bulletin data to monthly CSVs. The earthquake-forecasting project selected natural earthquakes, converted times to UTC, assigned row identifiers and split the data into these two Parquet files. This is an independently processed derivative. The JMA server rejected direct access in this environment, so validation was against this pinned public mirror and its source code. No official bulletin archives were available for byte-level comparison.

## Coverage

| File | Start, inclusive, UTC | End, exclusive, UTC |
| --- | --- | --- |
| train.parquet | 2000-01-01 00:00 | 2017-01-01 00:00 |
| test.parquet | 2017-01-01 00:00 | 2023-12-31 15:00 |

The source coverage runs through December 2023 JST. January 2024 begins at 15:00 UTC on December 31, 2023. Exclude the last partial UTC day when complete days are required. The mirror switches to provisional daily reports in 2024, which lack event-type and determination flags. These extracts use only the final bulletin. Final solutions can incorporate revisions and later observations. The timestamps represent origin times and give no guarantee of real-time availability. This material supports retrospective research. No present-day telemetry or publication-delay reconstruction is included.

## Record selection and units

- Source flag C for the final bulletin. The mirror takes JMA-determined J records, excluding U and I hypocenters. The subset uses subsidiary code 1 for ordinary natural earthquakes and determination codes K, k, S, s, A or a. Artificial, eruption-related, low-frequency and unclassified events are excluded. The files retain low-precision determinations and fixed or assumed depths as published. JMA automatic determinations were introduced in April 2016. Catalog completeness can vary over time and by location.
- Magnitude 1 at least 2.95, equivalent to M3.0 or greater at the published 0.1 resolution. The mirror retains no magnitude-type field or second magnitude. Treat values as the primary JMA catalog magnitude. No conversion to moment magnitude or other scales was attempted.
- All locations in this regional catalog are retained. No spatial or depth mask is applied.
- The string id follows `jma:YYYY-MM:NNNNNN`, identifying a physical line in the pinned JST monthly CSV, starting with line 2 for its first event. The mirror provides no native event ID.
- Column t stores signed integer Unix epoch milliseconds after subtracting nine hours from JST. The [mirror parser](https://github.com/u1oishi-hallows/quake-timeline/blob/965ad8bfc77b2ae583c8f02d7a7b519dbbe8da51/scripts/jma.py) truncates the bulletin’s centisecond times to 0.1 s. Its [CSV writer](https://github.com/u1oishi-hallows/quake-timeline/blob/965ad8bfc77b2ae583c8f02d7a7b519dbbe8da51/scripts/store.py) rounds coordinates to four decimals. The extract retains the available precision. Columns lat and lon are degrees, depth is km and mag is the first published magnitude. All four are float64.

## Reproduction and validation

Run `python acquire.py` alongside `sources.json` with Python 3.13, NumPy, pandas 3.0.5 and PyArrow 22.0.0. Missing CSVs are fetched into `raw/`. The script verifies monthly SHA-256 digests, byte and row counts, field and bounds checks, unique identifiers and Parquet round trips. The output hashes and intervals are in `provenance.json`. The pinned manifest covers every JST day in 2000–2023 with final records. At acquisition, all 288 monthly blobs also matched the GitHub tree and a separate UTC conversion and value check passed for a row from each month. No exact duplicates on all five numeric fields were found.

## Terms

[JMA terms](https://www.jma.go.jp/jma/kishou/info/coment.html) refer to the [Japanese Public Data License 1.0](https://www.digital.go.jp/resources/open_data/public_data_license_v1.0) unless specific notices apply, according to [this transcription](https://github.com/uonoko1/jmacat/blob/c08d989ae1b5e761bb040b4c73bbd48377e83c82/README.md). Carry forward the source citation and identify who processed the data and how. Avoid any implication of JMA endorsement. Direct review of the agency terms was unavailable in this environment. The mirror has no repository-level license declaration. The workflow uses its public numeric data and supplies independent extraction code.
