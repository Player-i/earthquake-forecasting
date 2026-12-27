# V5.34 · Change only the target threshold in Southern California

Hold V5.27 input histories and forecast functions fixed. Compare the
original quorum_lag ensemble and the same delayed-parent ETAS for
reported M≥3.5 and M≥4.0 using raw thresholds 3.45 and 3.95. Include
the M3 reproduction and the large-parent-only ablation. M3 reports
remain immediate, even when smaller than the target. M2 to raw <2.95
still have the simulated one-day delay. This isolates a change in target.

Use common independent magnitude thinning. Estimate each exceedance
fraction among 2014–19 M3 targets only, multiply each model's M3
regional compensator and each event-cell rate by that same fraction.
Retain quiet blocks. No assessment refits. Use V5.27 blocks, 0.001°
cell integration, splits, comparisons and paired intervals. Primary
Jan–Nov 2026, secondary 2020–25. Call the effect consistent at a new
threshold only if the two-block lower bound beats one on both periods.
Show sensitivity to six-block draws and each of four archived integration
streams. No simultaneous significance or independence across thresholds.
Do not extrapolate to rare large earthquakes outside the observed cases.

Require exact M3 replay from the December 12 private research snapshot.
SHA256 for ten/pool/queries.csv.gz is
ceea5a8b80fe2f3b84e4480c9b7fa3a9b8f53ef0628f9e9fd4fe60cafeec6a97
and for ten/pool/extended.csv.gz is
c08b9df364242c3f6bb30b0dc4bf78b504a85536e1dbf32a10605f2d95de8b77.
Use only the original quorum_lag column. Check target counts, time,
snapped locations and ordering. Report numerical tolerances. No
catalogs, fitted weights, caches or per-event predictions in Git.
