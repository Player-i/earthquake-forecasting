# V5.49 · Does the two-horizon mixture transfer to weekly forecasts?

V5.48 failed its test against V5.47. Retain the exact V5.47 rule and
shorten the horizon to seven days, so that the background component
uses 14 days of released history. The full history still informs the
declining component. Keep the fixed priors, M4 fraction and posterior
averaging. No fitting on the assessment weeks.

## Locked comparison

Day 49, one original week per mainshock eligible from V5.23. The metadata
screen selects 121 releases in update order with no intersecting earlier
assessment cells. Exclude December 2025 and histories crossing it and
end by October 1, 2026. Screen SHA-256
d480be0885017a84f0c61e4c61ca450050497de6877f505064702f7e13e593c9.
Use V5.31 release validation, both original file hashes, observation
checks, unique mainshock aliases and no substitutions. Primary (all)
requires public index time at least 300 seconds before the start. Also
report the broader pre-start set as a single sensitivity analysis.

Predict from each technical catalog through the issue cutoff. Independently
integrate the candidate, forced and V5.29 probabilities before loading
verification labels. Use V5.36's weekly recount in the original geographic
and depth cells with 2.95 and 3.95 cutoffs and archived count cross-checks.
Stop on mismatches. Require the complete seven-day exposure and 28-day
maturity margin. The USGS comparison uses published probabilities
unchanged. Other controls include V5.29, V5.36, V5.38, V5.41, V5.43,
V5.45, V5.46, V5.48 and the V5.29/USGS half blend.

Use V5.47 scoring and success criteria against USGS and V5.29. Score all
three maximum classes jointly per decision, including quiet weeks.
Report binary components, Brier scores, paired whole-group 95% intervals,
leave-one-out ranges and active/quiet log contributions. Use 10,000
draws with seed 529. Require both lower 98.3333% endpoints above one,
active gains nonnegative, M4 gains at least one and at least one M4 hit.
Require USGS lower endpoint of 2.37 for the stretch goal. No promotion.
These are previously unscored weeks on familiar sequences and some later
release histories have already been examined. No independent or live claim.
