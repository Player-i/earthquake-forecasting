# V5.22 · Transfer the count-matched weekly test without retuning

[V5.21](../results/v5.21/README.md) recovered a small fraction of the
weekly loss but failed against refitted adaptive online ETAS. Freeze
that same comparison on the 13 untouched [V5.13](../forecast_v513/PROTOCOL.md)
weeks. This is a secondary analysis of that future replay. It does not
modify its estimand, selection rules, calendar, forecast inputs or seeds.

## Hard dependencies before analysis

Wait until April 18, 2027 00 UTC and completion of the original V5.13
report. Require a committed V5.13 README and weekly ledger for all
13 pairs, pinned release manifest, successful original reproduction and
unchanged history at both cutoffs. Verify commit, ledger, target and
manifest hashes before use. Stop if the original is blocked or incomplete.
No advance scoring or substitution. The offline checkpoint below checks
date and original report presence only. It never generates predictions.

## Frozen test

Use only those immutable forecast rows and the original target and
integral samples. Apply [V5.21](../forecast_v521/PROTOCOL.md) unchanged
to late and early separately. A uses 931043+i, B uses 1031043+i.
Primary is late E/A times learned intensity vs refitted adaptive online
ETAS with held-out B penalty. Require lower paired 95% bound above
one and reversed A/B gain above one. Include all seven V5.21 comparisons
for each cutoff and confirm scalar cancellation for repeat calibration.
Independently recompute all 14 points from event rewards and exposures.
Use V5.13 paired circular resamples (2,000 draws, seed 1), count empty
draws, omit each week in turn, report nats, expected counts and geometric
gain per report. If no reports, report only nats and no decision.
Do not pool with earlier panels. The short horizon and shared histories
limit interpretation even with a fresh period.

~~~bash
python -m pytest -q forecast_v522
python -m forecast_v522.checkpoint
~~~
