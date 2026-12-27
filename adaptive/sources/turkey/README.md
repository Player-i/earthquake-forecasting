# Türkiye regional earthquake catalog

Run `python acquire.py --verify-training` with Python 3.10+, pandas 3.0 and pyarrow. The script downloads missing files into `raw/`, checks pinned SHA-256 digests, and writes `train.parquet` and `test.parquet` next to the script. Omit the flag to skip the second mirror. No assessment statistics are computed.

## Source and attribution

The primary public [mirror by fyozerdem](https://github.com/fyozerdem/tr-earthquake-data-cleaning-and-analysis/tree/e48773d47c5317a4758edb23fe189ba0aa8a8ca8) contains Turkish tab-separated catalog exports. We use the original `data1.txt` through `data5.txt` before any timezone change, spreadsheet transformation or feature construction. These five overlapping files span 1991-05-11 through 2025-08-31 by source date. The older sixth file is outside the requested window.

The exports match the format of the [Kandilli Observatory and Earthquake Research Institute (KOERI) archive](http://www.koeri.boun.edu.tr/sismo/zeqdb/). The primary mirror does not name the agency. We checked the attribution using a [separately published Kandilli extract](https://github.com/fatihilhan42/Turkey_Earthquake_Analysis_1915-2021_Python/tree/32839c90c86103611d0882c557fc19023e7d0f63) covering a higher magnitude range. Within the same training years and rectangle, all 6,575 qualifying reference rows matched the primary files on date, centisecond time, latitude and longitude. Of those, 6,570 also matched depth, xM and type. We retained the primary values for every row. This check supports provenance but cannot establish that this export is identical to the current official catalog.

The reference publisher credits **Boğaziçi Üniversitesi Kandilli Rasathanesi ve Deprem Araştırma Enstitüsü Bölgesel Deprem-Tsunami İzleme ve Değerlendirme Merkezi** and states noncommercial use with attribution. Check terms with the rights holder before redistributing data or making commercial use.

## Selection and units

- The suggested and applied region is 35–42° N and 26–45° E, inclusive, consistent with the boundaries of the training export. This includes offshore and neighboring areas.
- Training covers 2000-01-01 through 2016-12-31 UTC, with 31,820 rows. Assessment covers 2017-01-01 through 2024-12-31 UTC. The cutoff excludes the partial 2025 calendar year. Both windows use inclusive calendar dates.
- Use earthquake code `Tip = Ke`, reported `xM >= 2.95` and depth −5 to 700 km inclusive. Deduplicate exact matches in source date, time, coordinates, depth, xM and type to handle file overlap. Distinct remaining records must have unique source IDs. No declustering, scale conversion, simulated records or imputation.
- Interpret original date and time as UTC. The 2011-10-23 Van mainshock is recorded at 10:41:21.01, consistent with UTC. The files do not contain a timezone field.
- The sorted schema has string `id` formed from the source event code prefixed by `koeri:`, integer `t` in Unix milliseconds, and double-precision `lat` and `lon` in degrees, `depth` in km and `mag` equal to reported xM. The source uses several magnitude scales. xM should not be interpreted as a homogeneous moment magnitude.
- These archived records may contain retrospective revisions. Detection and magnitude completeness can change in space and time. Source dates do not establish continuous service, completeness or real-time availability.
