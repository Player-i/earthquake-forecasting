# USGS weekly replay and search

Use the pinned V5.23 releases and V5.30 three-class score. Each mainshock
contributes one weekly decision, using the original time interval, footprint,
depth limits and thresholds. Use all 85 December 2024 through November 2025
decisions for development. Exclude December 2025. Assess January through
September 2026 (67) once after the search. Also show exact 48-hour and
at least five minutes of public lead (index time) sensitivities. The project
has previously reported aggregate scores here. This is a retrospective
transfer study. No reserved future evaluation is used.

The benchmark is the published USGS probability, untouched. Forecasts
may use only what was available by issue. Keep retrospective ComCat
verification separate. The SCEDC ETAS fit, V3 and 30-round corrections
are frozen at the 2014 training boundary. We use their M3-history versions
because the released nested counts start at M3. Approximate unobserved
individual aftershocks by averaging over histories conditional on issued
counts. Report this limitation. The uncorrected and corrected branches use
identical samples. Include the V5.29 count control. Keep any forecast using
issued USGS probabilities separate from standalone models.

Gain is exp(mean paired difference of natural log scores), one decision
per forecast. The primary 30% goal is 1.30x USGS on the full three-way
weekly score. Also check 1.30x on the active-sequence joint and binary M4+
scores explicitly. Active means n3 >= 1 at forecast issue. Report binary M4+
on the entire cohort too. Breakdowns conditional on the realized outcome
are diagnostic only. Never use them to select a forecast.

After the baseline replay on development, start the search at the learned
30-round transfer. Use a different agent to formulate each proposal.
Require that issued probabilities never enter the standalone search, that
the final search model retains a learned component, and that all probability
pairs are coherent. Search by the equally weighted mean of the joint and
binary M4 log scores on all and on already active sequences. The four
terms are individually proper for their designated populations. Allow a
step if this average improves by at least 0.0001 nat with no drop greater
than 0.005 nat in the full joint or active binary M4 score. Try mixtures
with the incumbent at weights 0.25, 0.5, 0.75 and 1. Use fixed,
physically motivated proposals, no case-specific overrides. Log all rounds.
Stop development when the three stated gains are reached or after five
consecutive unsuccessful proposals (diminishing information on this small
panel). Lock the selected model and all assessment predictions before
scoring the assessment panel. Further confirmation requires new outcomes.
Report missed targets, Brier scores and paired group uncertainty.

## Diagnostic checks added before assessment

Rerun the fixed selected formula with learned inputs replaced by
uncorrected ETAS or by V5.29 to isolate the learned contribution. Also
remove earlier releases in a separate run. Their nominal issue clocks are
recorded but their original public index times are unavailable. Check the
sensitivity to a finer time grid with independent spatial and history draws.
Report the previously specified V5.30 blend separately since it consumes
USGS probabilities. None of these changes the search objective or winner.
