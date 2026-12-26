# V5.13 · How much skill depends on release freshness?

This is a predeclared historical replay on future dates. It creates no
live forecasts. Run only after the target releases exist. No changes to
models, thresholds or dates based on interim results.

## Panel and deadlines

Use 13 consecutive Sunday issues, December 20, 2026 through March 14,
2027, at 00:00 UTC. Use the seven-day half-open windows ending by
March 21. Keep quiet issues. Retain the pinned inputs through 2025,
ETAS fits, learned fit, prior and January 1, 2026 feedback epoch from
[V5.12](../forecast_v512/PROTOCOL.md).

Compare two historical information sets for each issue. Use the latest
SCEDC repository commit strictly before issue, and the latest strictly
before issue minus 24 hours. Reconstruct each catalog tree as of that
commit using the last available revision of each year since 2026.
A prior-year file need not have been edited recently. Require a current
year catalog release within 36 hours before each respective cutoff.
Use UTC committer times and verify ancestry. Keep identical snapshots
when both rules select the same release. Reject future origins and use
only history strictly before each current release. Rebuild complete
30-day feedback blocks through each release using its own history.
Continue blocks across New Year. Never backfill a missing issue.
If a pair is unavailable, record the reason and omit both arms from
descriptive results. Require all 13 pairs for a confirmatory comparison.

Score targets from the last SCEDC repository tree strictly preceding
each window end plus 28 days. Use both origin years for the window
straddling January 1. Check event IDs across years, reject target IDs
in either history and stop on ambiguous duplicates. Pin all tree IDs,
file digests, timestamps and exclusions before scoring. The final
label deadline is April 18, 2027 at 00:00 UTC. No interim winner.

## Comparisons

The primary contrast is V5.10 with the later cutoff versus V5.10 with
the earlier cutoff. This measures the combined effect of availability,
revisions and feedback timing. Retain the V5.12 region, M≥3.0 rounding,
clipped reporting cells, aging rates, no within-week updates, integrated
Poisson likelihood and both independent calibration streams. Use common
assessment seeds 931043 through 931055 with the inherited integration
budget. For an assessment precision check repeat with 1031043 through
1031055. Keep the original run primary.

Repeat the delay contrast for identical 0.95 and 1.00 count variants and
refitted adaptive ETAS. Within each cutoff evaluate the V5.11 ablations
and the best fixed ETAS rival among the original eight. Report count
and conditional time/location contributions separately, per-issue
integrals, missing prior-week reports and the actual cutoff age.

Report exp(total paired nats / reports), 2,000 paired circular moving
block resamples of two consecutive weeks with NumPy seed 1 (draw seven
starts, concatenate pairs modulo 13, truncate to 13), and omit each
issue in turn. Reselect the best aggregate ETAS arm per sample. Count
zero-report draws and exclude them only from per-report summaries.
Require a primary 2.5th percentile above one and gains above one in both
repeat checks to support a freshness advantage. Otherwise record
uncertainty or a loss. One region and thirteen weeks cannot establish
global superiority.

## Checkpoint

Run `python -m forecast_v513.panel` to print the fixed issue, earlier
cutoff, end, label deadline and two assessment seeds in that order.
Run `python -m pytest -q forecast_v513` to check the calendar, strict
cutoff selection, age limits and circular block indices. These utilities
require no catalogs. The paired replay awaits the archived releases.
