# Earlier independent USGS records and operational ETAS input availability

## Availability audit (no scores)

The official [USGS archive](https://earthquake.usgs.gov/data/oaf/)
returned only two mainshocks with OAF products in eight separate
calendar-year discovery queries covering 2016–2023. Ridgecrest (2019)
and southwest Puerto Rico (2020) were the only events. Every discovery
response had the expected count of unique event IDs. The query is
`https://earthquake.usgs.gov/fdsnws/event/1/query?format=geojson&producttype=oaf&starttime=YYYY-01-01&endtime=NEXTYYYY-01-01`.
The Ridgecrest superseded product detail remains unavailable.

Puerto Rico superseded detail was retrievable. Of its pre-December 2024
forecast-data rows in the pinned archive with original circular geometry
and issue before target, ten releases carried matching M3 and M5 bins
at each of the 1-day, 7-day and 30-day horizons. All ten were reindexed
in January 2021, long after their January 2020 forecast starts. This
does not establish they were unavailable in 2020. It prevents
verification of contemporaneous availability from this archive.
None had a matching M4 bin. Forecasts were inline and lacked a
separate authenticated forecast.json. No M3/M5 substitute was scored.
Official USGS dated press releases only establish selected rounded
probabilities, insufficient for matching the complete evaluation inputs.

All 642 archived operational ETAS versions from ten mainshocks matched
official metadata by source, product code and update time.
Zero published forecast_data.json technical payloads. 524 versions
included forecast.json and the remaining 118 had an inline payload.
An official direct forecast was selected from each available non-embargoed
mainshock using first qualifying update with at least five minutes of
public index lead; eight such forecast files passed the official hash
check. Their model parameter names expose region type, center and
radius, but none contains a reported depth range, observation cutoff
or technical catalog. A ninth event had no eligible direct forecast
and the tenth lies outside the permitted target dates.

[USGS product documentation](https://ghsc.code-pages.usgs.gov/hazdev/pdl/userguide/products/known-types/oaf.html)
identifies forecast_data.json as the technical input/parameter payload.
[ComCat product documentation](https://earthquake.usgs.gov/data/comcat/products.php)
defines update time as when a version was created, insufficient to
replace verified publication time. A different data source could
supply contemporaneous availability or precise ETAS conditioning history.
The current metadata cannot support the equally informed comparison.

## Reproduce

Use the pinned V5.23 files, Python 3.12, pandas and curl.
The report reads only archive metadata columns. Raw metadata and direct
forecast files stay in an external cache. The JSON ledger records
outcome-free counts, identifiers, timestamps, source hashes, and file
schema key names, without actual forecast or observation values.

~~~bash
work=$(mktemp -d)
python -m forecast_v552.older "$data" "$work" > "$work/older_audit.json"
python -m pytest -q forecast_v552/test_older.py
~~~

Compare structural results to [the frozen audit](older_audit.json).
Fresh server responses may have changed generation timestamps and raw
hashes. Investigate changed metadata availability before scoring.
