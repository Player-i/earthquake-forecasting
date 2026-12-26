# V5.15 · Earlier-year replication of the paired publication test

Apply the [V5.14 design](../forecast_v514/PROTOCOL.md) unchanged to a
disjoint target period. Use all 15 Sunday issues at 00:00 UTC from
September 15 to December 22, 2024. Start after the September 11
EarthquakeNPP release, stop before windows crossing New Year. These
reports overlap prior nonweekly research. This is a historical transfer
test using the same software. Do not pool with 2025 to decide success.

The [manifest](manifest.csv) pins the full sample. Use the last 2024
catalog strictly before issue and the last strictly before issue minus
24 hours, each no more than 36 hours old at its respective cutoff.
Stop on missing, truncated or ineligible files. Never substitute, drop
or impute an issue. Reference only the January 31, 2025 revision for
the labels and preceding-week audit. Require all pairs including
empty weeks. Retain the V5.14 observation, cell integration, frozen
aging rates, matched controls and target ID checks.

Reuse only the pre-2014 fitted models and the September 2024 vintage
pre-2020 history. Rebuild the historical state and fresh ETAS fits
with pinned annual snapshots for 2020–23 only. Do not use the 2024
annual reference to fit or update. Use 48 full historical blocks
plus the remaining 21 days before restarting on January 1, 2024.
Use the same 200 prior, clipping and independent feedback streams
5100 and 6100 with offset 49. Use assessment seeds 942000+i and
1042000+i, with i=0…14 shared between release cutoffs.

Repeat the 13 V5.14 contrasts, including both count ablations, best
of eight ETAS variants and the interaction with refitted adaptive
ETAS. Primary is later versus earlier V5.10 gain per report.
Use 2,000 paired circular bootstrap draws (seed 1, eight starts of
two consecutive weeks modulo 15, truncate to 15) with best fixed
ETAS reselected per draw, count any zero-report draws and omit each
month in turn. The lower 95% limit must exceed one and both independent
checks must exceed one for evidence of a freshness benefit. Treat
uncertainty as descriptive given four months and shared sequences.
