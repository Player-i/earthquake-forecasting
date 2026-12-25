# V5.20 · Does the frozen count correction survive New Year?

V5.11–12 lost to the fixed 0.95 scale. V5.18 found no rescue from later
verification. Test the same correction on **all ten missing weekly issues**
between V5.15 and V5.14 and between V5.14 and V5.11. These weeks overlap
other historical work, so this is a retrospective stress test of carrying
the old fit across January. No inspection of V5.13 or V5.17/19 outcomes.

## Before scoring

Use five Sundays starting 2024-12-29 and five starting 2025-12-28,
00 UTC, seven half-open days each, no within-week refresh. Follow the
[V5.13 release rule](../forecast_v513/PROTOCOL.md) with the pinned
[manifest](manifest.csv). Early and late use the latest SCEDC tree
strictly before Saturday and Sunday midnight respectively. Verify at
week end +28 days, using the last tree strictly before that cutoff.
Require ages at most 36h, include both year files after New Year,
verify hashes and complete files, reject duplicate or reused target IDs
and future origins. Stop on missing pairs. Keep quiet weeks.

Carry the [V5.15](../forecast_v515/PROTOCOL.md) fit into January 2025
and [V5.14](../forecast_v514/PROTOCOL.md) fit into January 2026.
Reuse the 2024 EarthquakeNPP vintage and the annual inputs only through
2023 and 2024 respectively. Confirm the archived fit boundaries, training
hashes and prior feedback before scoring. Continue 30-day feedback from
January 1 of the opening year across New Year with the same seeds
5100/6100 and offsets 49/61. No new annual fit, reset or tuning.

Use V5.14 forecast and score functions, clipped 0.001° cells, Southern
California rounded M≥3 local earthquakes, natural logs, days, frozen
history and full integrated penalty. Use 128 controls per regional
expected event (minimum one), assessment seed 946000+i and independent
check 1046000+i, i=0…9 chronological and shared across arms.

## Decision and diagnostics

Primary is pooled late V5.10 vs identical learned intensity scaled 0.95.
Report exp(sum paired integrated log likelihood differences / total reports),
by winter and combined. Require pooled lower 95% bound above one, positive
differences in both winters and positive pooled differences for the second
calibration and separate assessment against their own fixed controls.
Otherwise record failure to replicate. Short windows make intervals descriptive.

Also compare late with unscaled, refitted adaptive online ETAS and the best
of eight ETAS arms (reselect in each draw), early vs its own 0.95 and
late vs early for V5.10 and refitted adaptive online ETAS. Enumerate all
125 triples of circular two-week starts per winter, truncate each to five
weeks, use the Cartesian product for pooled paired intervals. Use linear
2.5/97.5 percentiles, record zero-report draws omitted from ratios and
leave-one-week-out ranges. Check primary arithmetic independently.
