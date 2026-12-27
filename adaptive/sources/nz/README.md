# New Zealand GeoNet catalog

Run `python acquire.py` with pandas 3 and PyArrow to download or verify the local CSV and rebuild both Parquet files beside the script. Add `--verify-training` to repeat the separate training-year comparison. The script stores downloaded CSVs as a cache. The SHA-256 values below are pinned in the script.

## Source and credit

Credit [GeoNet](https://www.geonet.org.nz/) for the original earthquake data and Chris Rollins for the [NZ integrated earthquake catalogue v2 working snapshot](https://github.com/earjcr1/NZ_icat2/commit/85ad7402a0efae01930cf9e495cec8a5117cc167), dated 24 September 2025. The commit describes a merge of GeoNet EID, MLNZ20 and NZ CMT data. This is a third-party research archive. Direct GeoNet Quake Search access was unavailable during acquisition.

- [Pinned source CSV](https://raw.githubusercontent.com/earjcr1/NZ_icat2/85ad7402a0efae01930cf9e495cec8a5117cc167/NZcat_EID_MLNZ20s_NZCMTs.csv) has SHA-256 `d646180db4673cc2572729b2df99dccee0bd3c127d543dde7377606d6cc7b901`.
- Field selection uses the original GeoNet fields `lat_GN`, `lon_GN`, `depth_GN`, `mag_GN`, source `id` and calendar components. The supplementary magnitude and moment tensor solutions are excluded. Only records explicitly marked `eventtype=earthquake` qualify. No declustering or magnitude conversion is applied.
- The archive has no explicit repository license. Consult [GeoNet's data policy](https://www.geonet.org.nz/policy) and the source archive for reuse and attribution terms.

## Coverage and output

Each interval is closed on the left and open on the right. The script verifies that each calendar year is present. This check does not establish continuous reporting.

| Output | UTC start | UTC stop |
| --- | --- | --- |
| train.parquet | 2000-01-01 00:00 | 2017-01-01 00:00 |
| test.parquet | 2017-01-01 00:00 | 2025-01-01 00:00 |

The analysis rectangle covers the main islands and nearby waters, with −48 ≤ latitude < −33 and 165 ≤ longitude < 180 in decimal degrees. This avoids the antimeridian and excludes more distant offshore events. Depth ranges from −5 to 700 km inclusive. Reported magnitude is at least 2.95. The training set contains 60,047 records.

Rows are sorted by origin time and identifier. The Arrow fields are `id` (large string, GeoNet identifier prefixed with `geonet:`), `t` (int64 UTC Unix milliseconds), followed by `lat`, `lon`, `depth` and `mag` (float64). The archive supplies whole seconds. Tied times should be treated as simultaneous.

## Independent check and limitations

A [separate GeoNet CSV export](https://raw.githubusercontent.com/D1amond-GIT/nz-earthquake-analysis/84a6b625963e222aa01e95872916847bbb82527d/data/earthquakes-2016-2010.csv) has SHA-256 `4b9e72849b3b7f19020b959d472ef9c479c433224f666ef88855436b53475383`. Before applying geographic, magnitude or depth cuts, 18,787 of its 18,788 earthquake IDs dated 2010–2016 matched the Rollins archive. All shared IDs agreed in reported magnitude and latitude, longitude modulo 360 and depth to within 1e−9, and origin time to within one second. This checks the interpretation of the archived fields. Both copies derive from GeoNet, so the comparison cannot establish completeness.

The data are retrospective and may contain revisions made after an event. The source magnitude labels change from predominantly ML through 2011 to predominantly M from 2012 onward. Detection, event classification and magnitude conventions can change apparent rates across years. The cutoff does not imply uniform completeness. The split process only checks schema, identifiers, valid fields and calendar-year coverage on assessment data.
