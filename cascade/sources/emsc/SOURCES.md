# EMSC extension for January 2023 through May 2026

Use `python acquire.py` with Python 3.13.5, pandas 3.0.5 and PyArrow 22.0.0 to rebuild `emsc_202301_202605.parquet`. It stores UTC origin times in integer milliseconds and preserves the provider’s native ID. The script reads and caches public assets, verifying all inputs by SHA-256 each run.

[EMSC/CSEM](https://www.emsc-csem.org) provides the underlying catalog. The [feed’s source registry](https://github.com/TheShelterApp/earthquakes-feed/blob/42873a1330f3ae0de05ec2ba7cb19e5674eb7ee5/providers/registry.json) credits EMSC/CSEM and lists [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). TheShelterApp archived and normalized the reports. We selected EMSC reports, normalized their columns, filtered records and removed duplicates.

## Pinned inputs and calendar checks

The [data snapshot](https://github.com/TheShelterApp/earthquakes-feed/tree/8ec7908f6906621861699e89f40b46371aa15cfa/knowledge/index) contains four indices whose SHA-256 values are embedded in the script. The history and archive indices pin each release URL and its SHA-256.

* From 2023-01-01 through 2023-07-05 UTC, seven EMSC history files cover six whole months plus the first five days of July. Each header and manifest must agree, with no query magnitude floor and a row count equal to the source count.
* From 2023-07-06 through 2026-05-31 UTC, 35 monthly feed archives contain daily partitions. The first July partition starts exactly at the end of the history range. Every in-scope UTC day must be present, with EMSC provenance. June 2026 is read only to catch reports with a May origin grouped into an adjacent June partition. No June origin enters the output.
* The EMSC backfill cursor must reach 2023-07-06 with no failures or saturated days. No EMSC remediation day is in scope. The [source documentation](https://github.com/TheShelterApp/earthquakes-feed/blob/42873a1330f3ae0de05ec2ba7cb19e5674eb7ee5/APIs.md#history-and-backfill) identifies a coverage issue from June 28 into July 2026, outside this window.

## Processing and limits

For archived daily partitions, extract every EMSC provenance row, including retained copies in superseded records. Use that row’s native ID, origin, latitude, longitude, depth, magnitude and event type. Ignore feed-level combined parameters, preferred-source flags and other providers. Apply the same event type, missing-value, depth and magnitude filters as the earlier history acquisition. Sort by time and ID, collapse exact duplicates in time, latitude, longitude, depth and magnitude, and require unique IDs and complete fields. The script checks all 1,247 UTC dates are represented globally. This coverage check makes no claim about reporting completeness in a particular region.

These are retrospective catalog versions. Raw history and backfill reflect provider solutions at different retrieval times. The backfill feed applies its own ingestion checks before preserving source provenance. Its daily partitions lack independent EMSC count totals, so archive integrity and calendar coverage cannot prove that all originally reported events are present. Provider origin times do not establish when a report first became available.

The reference Parquet SHA-256 is `3ae433463a618c74b8e8c1ebadba38816ce6b04b0eacd18e36e610bb21eaa38a` with the dependency versions above.
