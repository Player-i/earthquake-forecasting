# M4+ search and external verification

The original candidate is the frozen SCEDC transfer after the 29-round
active search, results/m4/lock.json, SHA-256
9dbd4bbb910e47d00bc93dc5899e348359689e0b1fd077ef89e7532474821ba5.
Verify the existing forecasts before using them. Preserve all old results.

## Eligibility

A decision is one issued USGS aftershock forecast per mainshock. Use the
earliest qualifying US release with catalog and creation ages consistent
with the old 1–7 day rule, update and verified public index strictly
before the target, complete week, circle and depth limits. Stay with the
original M3+ count of at least one at the issue cutoff. The outcome is
one or more earthquakes with magnitude at least 3.95 within the issued
volume and half-open week, excluding the mainshock and aliases. Require
a complete ComCat extract at least 28 days after week end. No late
substitutions, target-conditioned selection, alias reuse or overlapping
training cells. Keep reserved panels and December 2025 excluded.

The 152 historical issues are development only. The 26 late launches were
previously inspected, use a different issue age and stay excluded. Keep
the two active autumn 48-hour issues in their own retrospective check
if mature raw responses become available. The primary verification
requires additional distinct active mainshocks. Register every newly
eligible issue before scoring. Do not accept missing responses as zeros.
No new labels may be used for learning, diagnosis of changes to make,
selection of steps or the stopping rule. A development result cannot
certify a gain on new data. No forecasts are published.

## Development

Use exactly the 47 old active weeks with 8 M4+ weeks. No substitutions.
The sole objective is mean natural log score for the binary M4+ outcome,
including all negative weeks. Use the same clipping to [1e-6,1-1e-6]
for both forecasts. Gain is exp(mean(candidate log score minus issued
USGS log score)). Report percentages relative to 1. The first gain of at
least 1.30 freezes development. An independent comparison also needs
its own 1.30 score and uncertainty assessment. No changes to the metric,
the denominator, or data split to reach this threshold.

Each round uses a separate agent with no access to labels or USGS
probabilities. Proposals are issue-local continuous log odds adjustments
using existing issue features and the incumbent M4+ probability. Exclude
IDs, absolute time, location-specific overrides and lookup tables. The
search clips each proposed increment to ±3 and tries weights 0.25, 0.5,
0.75 and 1 in order. Take the best binary score improvement of at least
0.0005 nat per week with no period losing more than 0.01 nat, retaining
the incumbent otherwise. The smaller-event conditional stays fixed.
Inactive forecasts stay unchanged. Log proposals and scores in order.
Review stagnation for a different family of hypotheses, never tune on
the other data. Report results of all decisions, including rejections.

For context give Brier scores, expected counts, contributions from
M4+ weeks and other weeks, deletion and bootstrap sensitivity. Re-run
step selection excluding one development week at a time and separately
on earlier development alone. Both exercises reuse proposals and a
starting model informed by the complete development panel. Neither
qualifies as independent verification.
