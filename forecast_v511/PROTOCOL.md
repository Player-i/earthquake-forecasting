# V5.11 · Does the unchanged V5.10 count adjustment survive delayed reports?

Frozen on the independent replication branch after seeing its aggregate
seven-day comparison with ETAS, before calculating these count ablations.
The [earlier issue experiment](../challenge_issue/PROTOCOL.md) compared the
entire learned model against eight ETAS controls. Its loss does not determine
the effect of changing only the count. This is a secondary retrospective
test on existing predictions. No parameter fitting or new candidate choices.

Use all 38 Sunday 00:00 UTC M3.0 issues in the PR #9 issue experiment at
db9ba59c25806bbb2664cda37cd257fb4cc54a2a. Check its manifest and deadlines.
Keep February 1 through October 25, 2026, excluding the missing April 19
snapshot. No replacement weeks. The history for each seven-day forecast is
the actual SCEDC snapshot strictly before that issue, at most 36 hours old.
Only closed 30-day intervals through that snapshot enter the update. Keep
the historical state, 200 prior, clipping, 5100 and 6100 streams, 128
assessment controls per expected regional event and separate assessment
seed 931000 + issue index. Retain the original rounding, clipped 0.001°
cells, aging features, regional integral and quiet weeks. December 12
targets enter evaluation only. No within-week updates.

For an issue with n reports, the unscaled learned log intensity sum R is
the regional reward plus the log multiplier sum. The common expected count
M is the stored V5.10 assessment exposure divided by its scale. Verify this
independently with the second calibration path, check both scale histories,
and reproduce both stored scores. The integrated score at scale k is
R + n log(k) − k M. No changes to the conditional time or location density.

Primary contrast is unchanged V5.10 versus the same V5.4 intensity times
0.95. Also compare to 1.00, repeat with the second calibration stream,
and show the best fixed ETAS rival out of the original eight. Report
exp(total difference / total reports), integrated expected counts,
paired Monte Carlo assessment error for the scale-only contrasts, and
95% paired percentile intervals from 2,000 issue-month resamples with
NumPy seed 1. Reselect the best full-period ETAS arm per draw. Omit
each issue month in turn as a sensitivity. Report evidence for survival
only if the primary lower limit exceeds 1, the secondary stream improves
on 0.95, and both beat 1.00. Report a loss or uncertainty otherwise.
Do not extrapolate one threshold or a seven-day forecast to a global rank.
