# V5.110 — newly exposed USGS OAF archive-discovery discrepancy

Frozen protocol `e577cb9fd6842b0e91b18aaa62c40309d9dbe29f`; implementation `13e4416582a25cd3c14082b8285dd279435fb056`. All six precommitted aggregate-only USGS FDSN count requests returned HTTP 200 on 2026-12-29. No event-level endpoint, raw catalogs, historical forecasts, forecast probabilities, or verification labels were accessed.

| Current API origin-date filter | Ordinary OAF event count | Include deleted products/events | Deleted events only | Inclusive minus ordinary |
|---|---:|---:|---:|---:|
| Jan 1–Oct 31 2024 | 0 | 131 | 0 | +131 |
| Oct 1–Oct 31 2024 | 0 | 19 | 0 | +19 |

The ordinary count of zero is consistent with the older V5.61 direct query's January–November 2024 discovery (zero event IDs). [USGS FDSN documentation](https://earthquake.usgs.gov/fdsnws/event/1/wsdl) distinguishes inclusion of deleted **products and events** from selecting only deleted **events**. The non-additive difference is compatible with changes to product association, not evidence that 131 events were deleted or that 131 distinct forecasts were issued/withdrawn. These are present-day API filtered aggregate event counts, not immutable release-time counts; responses are sequential, not an atomic snapshot. No event ID, original historical OAF product, update or index time, geometry, probability, or target count has been authenticated. An October origin event is not necessarily an October issue.

Eight focused synthetic V5.110 tests pass, seven independently rerun before adding an eighth to record ambiguous transport failures. Combined V5.104–110 focused regression 76/76 passed. Reproduction (same fixed endpoint/parameters, server response may change): `python -m forecast_v5110.probe ABSOLUTE_NEW_METADATA_RECEIPT` returns aggregate counts only. No evaluation score or claim of relative forecasting gain.

**Next:** screen the newly discoverable event associations with a separately frozen, authorized metadata-only input workflow; cross-reference prior event aliases, old archive reservations and original UPDATE/DELETE product histories. Only exact original issue/index clocks with at least five minutes of positive lead and correct original M3/M4 reporting population in a demonstrably non-overlapping target calendar can become a later model comparison. The 131/19 count difference alone cannot establish any such eligible forecasts.
