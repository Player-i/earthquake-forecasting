# V5.25 · Can a fixed blend improve on USGS aftershock probabilities?

## Rationale

The registered V5.23 and V5.24 50/50 probability blends had point gains
above one for recorded M3+ in all three historical panels, including
1.064 and 1.050 in 2026. The primary count model lost at M4+ in both
2026 panels. The blend is now selected on examined outcomes. Only new
sequences may support a claim. Do not treat the binary forecast as a
measure of physical detection or earthquake early warning. The original
50× goal remains separately reported with the perfect-information ceiling.

## Lock before seeing any outcomes

This is a future-dated offline replay only. No new schedule, forecasts,
notifications, monitoring, or interim scoring. Include all first
qualifying 48-hour US OAF versions with seven-day forecast start between
2026-12-18 00 UTC inclusive and 2027-04-01 00 UTC exclusive. Query
ComCat OAF source events over the same dates padded by seven days.
Retain only the earliest US UPDATE within 47–49 hours of each catalog
origin, never substitute a later version. Follow V5.24 exact 48-hour
nominal lag and observations, both hashes, strict update and index
before start, exact circle, depth, UTC week and target thresholds.
Exclude aliases of already studied sequences. Account for missing and
ineligible versions explicitly. Require no overlap with sealed analysis
work before retrieving labels. Wait for 28 days after the last possible
window end (May 6, 2027 UTC). Freeze as-issued manifest, label hashes,
exclusions and independent probability checks in Git before scoring.
If blocked record the reason and preserve the panel unchanged.

Primary forecast is 0.5 times the issued probability plus 0.5 times
the frozen [V5.23](../forecast_v523/PROTOCOL.md) Gamma-Poisson probability.
No refits or outcome calibration. This is a USGS-based postprocessor.
For recorded M3+ report geometric log gain against USGS and the
unblended count model, Brier change, expected and observed hits.
Require paired lower 95% bound >1 against USGS for superiority and
≥50 for the requested margin. Always report the attainable ceiling.
Retain the original, unadjusted USGS probabilities for comparison.
Use V5.23 safeguards, 10,000 paired draws, seed 523, whole connected
sequence groups and leave-one-group-out ranges. Include prior-only,
constant rate and count-only comparisons, M4+ specificity check and
the two M3 completeness strata. Report any harm at M4+ separately.
Preserve null results. Do not pool with historical scores.
