# V5.44 · Historical transfer of the V5.43 gate

Keep the separate V5.43 release list and its outcomes sealed. Use the
unchanged published V5.43 forecast function for an older seven-day
decision beginning at nominal age 35 days. The input is the exact
technical history at the selected release, never a subsequent update.
Use all 123 candidates in the ordered metadata screen with SHA-256
8cba7ad6c55d1d9cce792143580d64b2b94f7a0897f4fa0bc20e33217cdaf105.
Verify the gate independently by Gauss–Jacobi quadrature with absolute
tolerance 1e-9. Compare against V5.29 without background, V5.38 with
background, ungated V5.41, V5.36 and the half-USGS blend.

These target weeks were not scored as weekly decisions in earlier
panels. Events from them can already be represented in a later issue's
history on the same sequence. Treat this as a diagnostic transfer only.
The age, horizon and mainshocks differ from the nine V5.43 decisions.
No selection using individual outcomes. No training outside each
pre-cutoff history. Do not promote a weekly model on this test.

## Three separate experiments

Reserve windows in order from the pinned V5.23 archive with no temporal
and spatial intersection with earlier scored decisions. After day 35
reserve the original USGS one-month products at day 70 and day 112.
Do not pool these panels. Exclude cross-December 2025 histories,
target windows reaching into October 2026, and sealed cases. Reused
mainshocks prevent a claim of independent sequence replication. Freeze
each successor separately before scoring. One update per mainshock per
panel, no substitutions. Report missing or late versions. Check both
USGS file hashes, input counts, catalog cutoff, nominal creation, update
and index strictly before start, exact reported circle and depth bounds.
Require 28 days of label maturity and agreement between pinned archive
and direct recount. Lock releases in Git before any score.

Use V5.30 normalization for the three maximum classes, including quiet
windows, and raw 2.95 and 3.95 thresholds. Half-open time intervals,
mainshock aliases excluded. Use integrated predictive probabilities,
geometric mean per-decision ratios, Brier, active and quiet log terms,
M3 and M4 marginal scores, leave-one-group-out range, and perfect-score
ceiling. Resample whole connected time-and-circle groups with replacement
10,000 times, seed 529. Report pointwise 95% and 98.3333% intervals
adjusted across three primary attempts. For a promising result require
both adjusted lower bounds above one against issued USGS and fixed
V5.29 on the same target, nonnegative active contributions and no M4
point loss against either, and at least one M4 hit. A 2.37× claim
requires the adjusted lower bound to reach 2.37 against USGS.
No claims of real-time delivery, operational safety or independence.
