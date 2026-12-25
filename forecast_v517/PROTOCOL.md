# V5.17 · Does the update effect transfer under a fixed label deadline?

V5.16 could not establish a replicated daily benefit. In 2025 even
the sign varied with the assessment sample. Preserve that experiment.
Transfer the daily vs Sunday comparison to the V5.12 historical fit,
on 46 Sunday weeks beginning February 1 through December 13, 2026.
These 322 days end just before V5.13. December 6–19 adds two weeks
beyond V5.12, only part of which is future at registration. Report
their paired scores separately as a descriptive extension, including
total nats if no reports. Earlier issues overlap prior evaluations.
Do not tune, issue live forecasts or open the V5.13 calendar.

## Archive lock

No scoring until January 17, 2027 00 UTC. At that point verify the
SCEDC first-parent chain through the final deadline. Use the tree
strictly before each Sunday plus 35 days to score that week's seven
half-open UTC days, so every week gets the same revision allowance.
Use its 2026 file even in January. Reject references older than 36h.
Freeze release times, tree IDs, blobs and hashes before calculating scores.
Keep the V5.12 pre-2026 state fixed. For daily and Sunday histories
take the latest preceding 2026 snapshot at each respective 00 UTC issue.
Allow at most 96 hours for history alone, because metadata show delays
over 36 hours on April 11, 18 and 19. Retain the last available release
without filling gaps. Repeat without all weeks containing any release
over 36 hours old. Treat a missing, truncated or invalid catalog as a
blocked run. Require no future origins or target IDs in available history.
The deadline calendar in calendar_lock.py requires a verified chain.

## Scoring

Rebuild the V5.12 training inputs and ETAS fits. Require the earlier
38-week reproduction gate. Retain the V5.12 calibration streams, offset
74 and Jan 1 feedback epoch. Apply V5.16 daily integration, Southern
California rounded M≥3 criteria and clipped 0.001° cells. Use primary
and check assessment seeds 945000+i and 1045000+i with i zero-based
over all days. To reduce integration noise use max(2, round(512 Q))
controls for each daily regional expectation Q, shared seed by arm.
Score integrated likelihood with quiet days and no interim selection.

Repeat the 13 V5.16 contrasts, count ablations, weekly exposure split,
month deletions and paired circular two-week bootstrap with 2000 draws
and seed 1 on both panels. Resample retained weeks in order after
exclusion. Reselect best fixed ETAS of eight on each draw. Require
daily / frozen V5.10 lower 95% bound above one plus point gains above
one on both repeat calibration and check assessment, on both panels.
Require interaction lower bounds above one on both for disproportionate
benefit vs raw refitted adaptive ETAS. Neither constitutes global ranking.
