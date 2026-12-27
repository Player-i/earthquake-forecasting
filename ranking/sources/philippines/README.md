# Philippines earthquake bulletin catalog

These files contain the Philippine Institute of Volcanology and Seismology (DOST-PHIVOLCS) network's reported magnitudes for 2015–2025 UTC. The source is a third-party archive of [PHIVOLCS earthquake bulletins](https://earthquake.phivolcs.dost.gov.ph/). The two Parquet files use the same schema as the Mexico catalog.

| File | Included UTC years | Rows |
| --- | --- | ---: |
| `train.parquet` | 2015–2016 | 2,298 |
| `test.parquet` | 2017–2025 | 27,926 |

## Reproduction

Run the following in this directory. The script reads the retained source files, downloading any missing files from the pinned revision. It verifies both SHA-256 digests before processing. Tested with pandas 3.0.5 and PyArrow 22.0.0.

```bash
source /workspace/quake-work/activate
python acquire.py
```

The [mirror by Francis Jenner Bernales](https://github.com/ftbernales/phivolcs-bulletins/tree/4f3c682282d21bb340a9c6041451d860cc6a658d) is pinned to commit `4f3c682282d21bb340a9c6041451d860cc6a658d` of 25 February 2026. Its [combination script](https://github.com/ftbernales/phivolcs-bulletins/blob/4f3c682282d21bb340a9c6041451d860cc6a658d/phivolcs_bulletin_combine.py) writes `csv/combined.csv` before applying the separate M4.5 cutoff and magnitude-type assumptions. The local copy preserves the original bytes of that combined CSV. The mirror's MIT license is included in `raw/LICENSE`.

| Source in mirror | Local file | SHA-256 |
| --- | --- | --- |
| [csv/combined.csv](https://raw.githubusercontent.com/ftbernales/phivolcs-bulletins/4f3c682282d21bb340a9c6041451d860cc6a658d/csv/combined.csv) | `raw/combined.csv` | `5433ed762f9cb5d596d5196dea3e37994348ddaf87db06ebdae3a331bc1e7189` |
| [LICENSE](https://raw.githubusercontent.com/ftbernales/phivolcs-bulletins/4f3c682282d21bb340a9c6041451d860cc6a658d/LICENSE) | `raw/LICENSE` | `327b10372d660307b3445d1dc82b4c6935ed355061c968dfc63736ef7ea2a4dc` |

## Conversion

The mirror contains January 2015 through January 2026 in Philippine local time. The [scraper](https://github.com/ftbernales/phivolcs-bulletins/blob/4f3c682282d21bb340a9c6041451d860cc6a658d/phivolcs_bulletin.py) converts local origin times to UTC. We use the supplied UTC timestamps, retain 2015-01-01 inclusive through 2026-01-01 exclusive and split at 2017-01-01 00:00 UTC. Of 126,874 source rows in this interval, 30,239 have M ≥ 2.95. Seven lack depth. After requiring valid coordinates and depth between −5 and 700 km inclusive, we collapse eight repeats with identical data in all fields except the mirror's row index. Distinct events with identical times are retained. No spatial window, event-type filter or magnitude conversion is applied.

| Column | Type | Meaning |
| --- | --- | --- |
| `id` | string | `phivolcs:` followed by the mirror's unique first-column index in the pinned file. This identifier is specific to this snapshot. |
| `t` | int64 | Unix milliseconds in UTC, sorted ascending |
| `lat`, `lon` | float64 | Signed decimal degrees, north and east positive |
| `depth` | float64 | Depth in km |
| `mag` | float64 | Magnitude as published in the bulletin table |

## Coverage and limitations

- A practical geographic window is 4–22° N, 115–130° E. It excludes distant events and a likely longitude transcription error of 162.62° E, which is preserved in the file. Detection near and beyond the network edges may vary.
- Every UTC month of 2015–2025 has records. The file `inventory.csv` gives daily source and retained counts. There are 26 days with no source records, all before 2 March 2018. A zero count alone cannot distinguish missing reports from quiet days. Use 2015–2016 as the available early history and 2017–2025 as the designated later period. For uninterrupted daily presence of raw reports, the full calendar years 2019–2025 qualify. This mirror provides no earlier full UTC years.
- Coverage changes substantially over time. Daily presence does not establish completeness at M3. The mirror combines monthly reports and event details. Some origin times have only minute precision. Historical revisions and original publication times are unavailable. The rows have not been individually verified against the live PHIVOLCS site.
- Reported scales include Ms, Mw, ML and unspecified types. In 2015, 1,043 of 1,045 retained rows have unspecified scales. All event types are retained, including volcanic events. The source CSV preserves the scale, type and location fields for audit via `id`.
