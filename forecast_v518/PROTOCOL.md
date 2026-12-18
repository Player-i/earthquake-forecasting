# V5.18 · Does label maturity change the count-correction verdict?

The V5.17 deadline audit exposed an archive gap. Keep both V5.13 and
V5.17 sealed. Use the 62 V5.16 weeks of 2024 and 2025 for an independent
reconstruction of a narrow contrast using new historical verification
deadlines. This reuses forecasts and events. No tuning or novel holdout.

## Fixed sample and hypotheses

Use the 47 weeks starting 2025-02-02 and 15 starting 2024-09-15,
Sunday 00 UTC. Primary is daily refresh V5.10 against fixed 0.95
with labels at week end +28 days. Report 2025 and 2024 separately.
Require paired 95% lower limits above one and both separate numerical
checks above one in each year and on 2025 excluding the truncated
February 16 week to support transfer. Compare also to unscaled, repeat
with Sunday history held fixed, and audit week end +1 day and the
original January 31 annual references. Include all quiet days. Report
whether the sign changes with maturity, ID turnover and count changes.

Use SCEDC/SCEDC-catalogs first-parent ancestry at
5dc6087fe67470bcac3464d3f605d580c6abaf77. For both shorter deadlines
use the latest tree strictly before cutoff, no more than 36h old.
Use the target-year file even in January. Verify Git blobs and pin
metadata before scoring. Stop on bad labels, duplicate target IDs across
windows in a stream, or target IDs visible to either policy before its
daily target. Match V5.16 release hashes and retain its sole complete-prefix
exception for history. Reproduce local earthquakes in the original
Southern California rectangle, original magnitude rounding to M≥3,
millisecond timestamps, half-open UTC days and 0.001° reporting cells.
Require annual counts to reproduce all daily target totals.

## Identified contrast

For each day the two arms share the full time and cell intensity up to
a scalar. Thus every integrated cell term cancels in the ratio, even
when labels shift. With s the recorded scale, c the control and Q the
unscaled regional integral, compute n log(s/c) − (s−c)Q. Recover Q
from archived exposure divided by s. Repeat using the second calibration
stream and independently sampled assessment integral at primary s.
These are the original separate streams. No label enters a forecast or
its feedback. This identity cannot recover absolute scores or compare
different spatial models on revised labels.

Sum contrasts by Sunday week and report exp(total difference / reports).
Use 2,000 paired circular two-week bootstrap draws per panel, NumPy
default_rng(1), ceil(N/2) starts per draw, truncate to N, adjacent retained
weeks after exclusion, percentile 2.5 and 97.5 limits. Count and exclude
zero-event draws from ratios. Cross-check against direct Poisson log
scores and the published annual contrasts. Report paired shifts in
total log score difference between verification deadlines on the same
draws. Use total nats for these shifts because report denominators can
differ. No ranking or operational claim.
