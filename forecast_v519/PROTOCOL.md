# V5.19 · Daily refresh under documented archive outages

This is a separate sensitivity study. [V5.17](../forecast_v517/PROTOCOL.md)
remains blocked by the [April 19 label gap](../forecast_v517/PREFLIGHT.md).
V5.18 found exact agreement of +28-day and annual daily target counts
in 2024 and 2025. That finding motivates retaining the +28-day cutoff.
It cannot validate individual late or missing 2026 releases.

## Single departure from the primary V5.17 archive rule

Allow up to 96 hours of age for the latest verification tree strictly
before each original deadline. This matches the existing input age cap.
Never use a post-deadline file or move a target window. Include all
46 weeks in the main estimate and exclude any week with an input or
verification tree older than 36 hours for the paired sensitivity.
Measure frozen input age at the Sunday issue, daily input age at midnight,
and label age at Sunday +35 days. Drop the same weeks on both sides.
Report ages and exclusions. If a required release exceeds 96 hours,
or a file is incomplete, stop and retain the blocker.

Preserve all other [V5.17 rules](../forecast_v517/PROTOCOL.md) including
the January 17, 2027 00 UTC scoring gate, separate December 6–19
descriptive extension, pre-2026 fit, 38-week reproduction gate, seeds,
observation cells, calibration, assessment, 13 matched contrasts, paired
uncertainty and joint decision rule on both panels. No interim results.
V5.13 remains independent. This study reuses examined weeks and makes
no prospective or worldwide ranking claim.

## Checkpoint

After the final deadline, verify first-parent ancestry through the
pinned December 16 SCEDC commit. Run the calendar selection below.
The output is commit metadata only. Before any scoring, verify trees,
target-year blobs, catalog completeness and IDs, then commit all
digests and exclusion flags. This calendar does not implement scoring.

```bash
python -m pytest -q forecast_v519
python -m forecast_v519.calendar_lock /path/to/SCEDC-catalogs > /tmp/v519-calendar.csv
```
