# V5.14 · Does one day of additional publication history improve seven-day forecasts?

Freeze this separate historical comparison before forecast scoring. The
[V5.13 study](../forecast_v513/PROTOCOL.md) remains sealed with its own dates,
deadlines and decision rule. The [V5.12 losses](../results/v5.12/README.md)
motivate this test. This is a new set of weekly issue pairs, with
overlap in previous daily and continuous research. Treat model design as
retrospective. No hyperparameter changes, within-week updates or new parents.

## Information sets

Use every Sunday 00:00 UTC from 2025-02-02 through 2025-12-21 inclusive,
47 adjacent seven-day windows in Southern California. Four January issues
precede the annual training release. December 28 would require 2026 targets.
The [metadata](manifest.csv) include all 52 dates for audit. Compare
the latest SCEDC 2025 catalog strictly before issue to the latest strictly
before issue minus 24 hours. Each must be within 36 hours of its respective
cutoff and no earlier than the 2024 annual release. Commit time approximates
availability. Check both histories before scoring. Require all 47 pairs.
Do not drop quiet weeks, inactive updates or identical histories.

Use the September 11, 2024 EarthquakeNPP source f2f69e17cbc979ddde2e6c0f06c1349ca2e401e9
for pre-2020 inputs, including its original unjittered SCEDC catalog,
configuration and polygon. Use the pinned V5.4 January releases for
2020–24 only. Rebuild the regional and adaptive ETAS bases and six-member
learner on pre-2014 inputs using the frozen feature and fit choices.
Refit the two additional ETAS models through December 31, 2024.
Rebuild historical feedback from 2020 to January 1, 2025 (60 full
30-day blocks and a final 27 days). Restart the block clock January 1
with that state. Fresh ETAS fits start at unity. Add only complete 30-day
blocks closed by each snapshot, using that snapshot. Retain prior 200,
clipping 0.6–1.5 and independent calibration streams 5100 and 6100
with offset 61 for 2025.

The January 31, 2026 revision is for targets and revision audits only.
Use the original local-earthquake filters, millisecond rounding, rounded
M≥3, 32–37° N and 122–114° W, half-open weeks and shared clipped 0.001°
reporting cells. Reject reused IDs between target and available history.
Integrate the full regional rate plus sampled correction with 128 controls
per expected event (minimum one) and assessment seeds 941000+i on both
sides, zero-based i among the 47 pairs. Repeat assessment with 1041000+i
holding calibration fixed. Keep the primary run for ranking.

## Analysis

Primary is later versus earlier V5.10 integrated Poisson likelihood.
Report exp(total paired log score difference / reports), counts,
expected counts and the split between count and conditional time/cell
scores. Require a lower 95% bound above one, plus gains above one
with the second calibration and separate assessment, to support a
freshness advantage. Otherwise report loss or uncertainty.
Repeat the freshness contrast for 0.95, unscaled and raw refitted
adaptive ETAS. Report the change in V5.10's log-score advantage over
that ETAS arm between cutoffs. Within each cutoff show V5.10 against
both count controls and the best single entry of the eight original
ETAS variants. Reselect that competitor within each resample.

Use 2,000 paired circular moving-block draws, seed 1 with NumPy
default_rng, 24 independent starts in 0–46 per draw, append each
successor modulo 47 and truncate to 47 weeks. Take percentile limits
at 2.5 and 97.5, omit each issue month in turn and report the range.
Exclude zero-report resamples only from per-report summaries and
count them. Audit missing M3 IDs in the preceding seven days.
The contrast jointly changes entry, revisions and feedback timing.
It cannot measure unreported shocks directly or establish operational
performance. Preserve failed results.
