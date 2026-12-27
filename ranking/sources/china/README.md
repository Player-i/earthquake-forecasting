# China Earthquake Networks Center catalog

The [EarthquakeNPP-China repository](https://github.com/Weixi-tian/EarthquakeNPP-China/blob/84153c60ed1fd6f9ad0dbb9df32e11027c31a788/README.md#dataset) attributes this [raw Ms3.0 CSV](https://raw.githubusercontent.com/Weixi-tian/EarthquakeNPP-China/84153c60ed1fd6f9ad0dbb9df32e11027c31a788/Datasets/CENC/data/raw/20240509_china3ms.csv) to the China Earthquake Networks Center (CENC). This is a third-party mirror of the catalog. It includes events outside China and some below M3. The source has no per-event magnitude type or event classification, so the reported magnitudes are retained without conversion. Nontectonic events cannot be ruled out. No modeled catalog products were used.

Run `python acquire.py` with pandas and PyArrow. The script uses the verified local CSV or downloads it if absent. The Git revision is `84153c60ed1fd6f9ad0dbb9df32e11027c31a788`. The following SHA-256 digests apply to the raw file and the outputs built with pandas 3.0.5 and PyArrow 22.0.0.

| File | Rows | SHA-256 |
|---|---:|---|
| 20240509_china3ms.csv | 40,618 | `43e55c02ede629664c0c9394c55074078edbf4accd5c07e7dbd167ed4a27537e` |
| train.parquet | 5,541 | `f19d9fc7f05797a52b3688c03ab0569906e948cfae79e2c174900a5967281272` |
| test.parquet | 4,586 | `31b412aa8142ba3d758cfdc19de6dbe02d3154c203a40b4dbd4abbef146c51a0` |

## Scope and units

- The source covers 1970 through May 8, 2024. The processed catalog begins in 2009 because apparent unknown depths of −1 km are frequent in earlier years. Training covers 2009–2016 UTC. Testing covers 2017–2023 UTC, ending before the partial 2024 year. All months are represented.
- The CSV has no timezone suffix. We infer Beijing time (UTC+8) from the recorded Wenchuan origin of 14:28:04 on May 12, 2008. Subtracting eight hours gives 06:28:04 UTC. Field `t` is Unix time in milliseconds, with second precision. Field `id` pairs the prefix `cenc:` with the one-based CSV line number including the header.
- The files contain the broad region 73–135° E, 18–54° N. Fields `lon` and `lat` are decimal degrees. Retain `depth` from −5 through 700 km and `mag` ≥ 2.95, including magnitudes reported as 3.0. Retain zero depths as supplied. Depths are positive down.
- Five training pairs share the same origin second and magnitude and differ by at most 0.03° in either coordinate. Keep the last source row in each pair. The script verifies these conditions before dropping duplicates.
- A suggested western China study rectangle is **75–110° E, 23–45° N**. This inland window excludes Taiwan. Both rectangles include territory outside China, where reporting thresholds may be higher. The source does not establish M3 completeness across either rectangle.
