# Chile seismicity

Run `python acquire.py --verify-training` with pandas 2.0 or later and pyarrow. Without the flag only the primary file is needed. The script downloads missing inputs next to itself, checks the SHA-256 values in the code, and writes `train.parquet` and `test.parquet`. No credentials are needed.

## Source and cross-check

The data are a public mirror of reported earthquakes from the [Centro Sismológico Nacional, Universidad de Chile](https://www.sismologia.cl/sismicidad/catalogo/). The official site was inaccessible from this workspace. The input is a third-party snapshot, with no guarantee that it reflects current CSN revisions.

- [Primary CSV, leandruko/sismos-Chile, commit 80348b7](https://github.com/leandruko/sismos-Chile/blob/80348b75e33ca5bbb9ed24227df2bd88b01bc921/terremotos.csv). Its [README](https://github.com/leandruko/sismos-Chile/blob/80348b75e33ca5bbb9ed24227df2bd88b01bc921/README.md) cites [Nicolás González Muñoz, Earthquakes on Chile](https://www.kaggle.com/datasets/nicolasgonzalezmunoz/earthquakes-on-chile). The CSV spans 2000-01-02 through 2024-03-01 UTC. Its SHA-256 is `bda1101dd22b04606a4bbfc18ac59aa5249719d73c2e813db6bf6ba3bc31a661`.
- [Second copy, VictorGavilanR/analisis-sismos-chile, commit 5404466](https://github.com/VictorGavilanR/analisis-sismos-chile/blob/5404466c86140a30d8c681abcbf9581e039331b1/terremoto_chile_2000-2024.csv) has the same SHA-256.
- [Separate scrape with per-event CSN links](https://github.com/alleida23/Chile_Recent_Earthquakes/blob/3134b414bafb0981e5e85ed0b710d5c08344ac2e/Datasets/chile_earthquakes_last_X_days.csv) and [scraping notebook](https://github.com/alleida23/Chile_Recent_Earthquakes/blob/3134b414bafb0981e5e85ed0b710d5c08344ac2e/Chile_Earthquakes_2010_2023.ipynb). Training-only cross-check from 2010-01-02 to 2017-01-01 UTC exclusive yielded 31,063 matching records and zero unmatched records on either side after the same filters. Matching compares origin second, latitude, longitude, depth and magnitude. The second scrape is a verification source only.

## Definition

Training uses 2000-01-01 through 2016-12-31 UTC inclusive. The 54,120 retained training origins span 2000-01-02 05:03:13 through 2016-12-30 20:22:56 UTC. Assessment uses 2017-01-01 through 2023-12-31 UTC inclusive. The incomplete 2024 calendar year is excluded. The split is by reported UTC origin time. The assessment records are used only for data conversion, with no target or sequence analysis.

The applied region is latitude −56° to −17° and longitude −77° to −65° inclusive. This mainland margin box includes nearby offshore and cross-border activity and excludes distant reports in the source. Depth ranges from −5 to 700 km inclusive and magnitude is at least 2.95. The script decodes rows with an extra layer of CSV quoting, parses the numerical fields, and discards only exact duplicate time, location, depth and magnitude tuples within the filtered data. It adds no earthquakes.

The columns are `id` (large string, csn prefix and one-based CSV data record number, a snapshot key), `t` (int64 UTC milliseconds since Unix epoch, second precision), `lat` and `lon` (signed degrees), `depth` (km), and `mag` (reported magnitude). The last four fields are float64. The snapshot key is not an official CSN identifier.

## Limits

The source includes multiple magnitude scales, including Ml, Mc, Mb, Mw, Ms and Mww, with no homogenization. Its metadata describes significant or perceptible events. Detection and reporting may change over time. Training coverage is sparse early on, especially in 2000, and no raw training records appear on December 31 for 2001–2016. A blank day may reflect missing data. No corrections or gap filling were applied. There is no guarantee of completeness above the filter threshold, no event-type flag for independent screening, and no historical real-time version of each entry. Check upstream reuse terms before redistributing the catalog.
