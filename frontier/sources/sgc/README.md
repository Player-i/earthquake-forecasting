# Colombian SGC catalog for Santander and nearby areas

Run `python acquire.py` in the project environment with pandas and pyarrow. The script downloads two CSV files when absent and verifies their SHA-256 digests against the pins in the script on every run.

The [source mirror](https://github.com/H1RodriguezQ/sismos-santander/tree/6ce3a9c766b04fab31108da97743e8523611fd0c/data/raw) attributes these regional data to the Servicio Geológico Colombiano (SGC). The original SGC web service was inaccessible from this workspace. The [mirror's specification](https://github.com/H1RodriguezQ/sismos-santander/blob/6ce3a9c766b04fab31108da97743e8523611fd0c/SPEC.md) describes the older file as a Santander bounding box and the later file as SeisComP records. Exact query bounds, catalog completeness, source agreement between periods and geographic consistency are unverified. Treat this as a regional supplement. The mirror does not state a reuse license.

| Raw export | Coverage in UTC | Original magnitude |
|---|---|---|
| sgc_1993_2018.csv | 1993-06-01 through 2018-02-28 | Mw if reported, otherwise Ml |
| sgc_2018_hoy.csv | 2018-03-01 through 2026-10-13 | mag |

The older precedence follows the [mirror's documented preprocessing](https://github.com/H1RodriguezQ/sismos-santander/blob/6ce3a9c766b04fab31108da97743e8523611fd0c/src/preprocessing/clean_sgc.py). Neither source receives a magnitude conversion. The file transition falls within the held-out period. Magnitudes may mix different scales. No event-type field is present in the exports. The script applies only UTC date limits, magnitude ≥ 2.95 and depth from −5 to 700 km inclusive. It keeps the full source footprint and does not apply any municipality, review status or spatial selection.

Output is ordered by UTC epoch milliseconds (`t`), then `id`, a stable tag made from the source filename stem and CSV record number counting the header as row 1. Coordinates are decimal degrees and depths are kilometers. The train and test Parquet schemas match the Mexican catalog.

| File | UTC years inclusive | Rows | SHA-256 of local build |
|---|---|---:|---|
| train.parquet | 2000–2016 | 8,539 | 9e8cab0df7a16c0ca9919792e86cbefdc05d8d8e706bd9afb4d82165de7accc8 |
| test.parquet | 2017–2025 | 2,709 | 80f69e1e19deeec87f8c6a7213e4399ecfd5258d37595d8f0f4a7938e4fb3273 |

The split ends before 2026 because the final source year is partial. Checks were confined to source provenance, coverage dates, parsing, identifiers, split construction and output schema. No sequences or test performance were evaluated.
