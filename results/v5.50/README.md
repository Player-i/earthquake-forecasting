# V5.50 · Release verification blocked before assessment

[Protocol](../../forecast_v550/PROTOCOL.md) · [Metadata screen](screen.csv)

Twenty nonoverlapping Ridgecrest months from 2020–2024 had paired
M3/M4 bins. The 2019 issues lacked M4. Requests for superseded ComCat
metadata for ci38457511 and its USGS alias us70004bn0 returned HTTP
502. Public index times and official hashes could not be authenticated
for any of the 20 windows. Direct downloads recovered 16 pairs and 4
technical files whose companion forecast.json URLs returned HTTP 403.
Local digests cannot establish publication time. Update timestamps
alone are insufficient. No labels or scores were computed for this test.

## Reproduce the checkpoint

Use [V5.23 archive setup](../v5.23/README.md#reproduce) through setting
data, Python 3.12, NumPy 2, SciPy, pandas, pytest and curl.

~~~bash
work=$(mktemp -d)
python -m forecast_v550.cohort "$data" > "$work/screen.csv"
cmp "$work/screen.csv" results/v5.50/screen.csv
python -m forecast_v523.fetch "$work/screen.csv" "$work/meta" "$work/idx50.csv"
python -m forecast_v523.download "$work/screen.csv" "$work/raw" "$work/digest50.csv"
python -m pytest -q forecast_v550
python -m forecast_v550.check "$data" "$work"
~~~

The final command stopped with missing historical product metadata.
Retry in a fresh external directory or supply authentic superseded
event detail as work/meta/ci38457511.json before the fetch step.
If verification succeeds, preserve verified50.csv and commit the
scorer before opening the labels. Earlier ledgers remain unchanged.
