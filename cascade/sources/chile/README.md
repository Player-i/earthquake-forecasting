# Chile · CSN · 2024

This release extends the Chile region by one calendar year. Credit the
[Centro Sismológico Nacional, Universidad de Chile](https://www.sismologia.cl/),
the [Nicolás González Muñoz dataset](https://www.kaggle.com/datasets/nicolasgonzalezmunoz/earthquakes-on-chile)
linked by the [training mirror](https://github.com/leandruko/sismos-Chile/tree/80348b75e33ca5bbb9ed24227df2bd88b01bc921),
and [aalvarezq's CSN archive](https://github.com/aalvarezq/Sismos-en-Chile/tree/885a1932503126594fd77a72a7f320f3ff974ec0).
Neither mirror supplies an explicit license for its CSV. The script and
checksums allow local reconstruction without redistributing these data.

Run `python acquire.py` with pandas 3.0.5 and pyarrow 22.0.0 installed.
Both sources are pinned by commit and SHA-256. The training file uses the
original Chile CSV and processing rules. Historical context and assessment
use the raw `data/sismos.csv` file. The [collection notebook](https://github.com/aalvarezq/Sismos-en-Chile/blob/885a1932503126594fd77a72a7f320f3ff974ec0/src/explorer.ipynb)
requests the daily CSN catalog from 1 January 2016 through 27 March 2025.
We use only complete calendar years through December 2024. We use the UTC
column and original numerical magnitude without the notebook's subsequent
magnitude conversion. The script verifies that all 4,348 training events in
the 2016 overlap match exactly on UTC time, latitude, longitude, depth and
magnitude after filtering and deduplication.

| Role | UTC interval | Output SHA-256 |
|---|---|---|
| Training | 2000–2016 | `389f335acc0877c26035d94c7ac00f5930331a67433a0c3609f4d5a228d23404` |
| Historical context only | 2017–2023 | `4b69a71128986da58168b7bd0dedbebbe21257984727e3fd9282c2e2b11971dd` |
| Assessment | 2024 | `177e2af6fb0be92dd7dcc7c9f546f6f2f7eb0a8e7919903b47e407e9afc70d48` |

The data files keep the original Chile box, latitude [−56, −17] and
longitude [−77, −65]. The box overlaps Argentina, so account for that
overlap in the assessment. Depth in km is restricted to [−5, 700] and
magnitude to ≥2.95. IDs prefix the row number in each file. Times are UTC
Unix milliseconds. Exact duplicates on time, coordinates, depth and
magnitude are removed.

The 2000–2016 training file contains 54,120 events including 1,741 of M≥5.
The newer archive was assembled from daily web pages and could omit days
if a request failed. The overlap check establishes agreement in 2016 alone.
No assumption of completeness, stable reporting threshold, uniform
magnitude scale, or availability at origin time is warranted. The region
and catalog have been studied before, so the new 2024 calendar period
is a temporal extension of a previously examined geographic setting.
