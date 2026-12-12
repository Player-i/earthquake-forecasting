# V5.5 · Does short-term adaptation improve the six-model forecast?

Frozen before scoring. These seven EarthquakeNPP tasks have been examined
many times. They measure retrospective performance only. Retain the V5.4
fits, reporting cells, 30-day blocks and common control draws. Use every
task. Do not choose a sign or a parameter separately for each region.

1. Pool the six V5.4 component intensities. Start with equal weights. For
   each distinct target time average component log multipliers over the tied
   events, then center across components. Initialize a reference with the
   first vector. For each subsequent vector clip its deviation from the
   reference to ±log(2). Move the reference by (1−2^(−1/128)) times that
   innovation. Before adding the innovation, discount previous evidence by
   2^(−elapsed days−1/16). At query time discount by elapsed days since the
   last update. Use a 50/50 mixture of uniform weights and softmax of one
   quarter of this evidence clipped to ±2. Updates exclude the query time.
   These innovations lack an exposure term. Transient overprediction may
   still be rewarded. Evaluation controls are never training data.
2. Test continuation of migration on the last 192 earlier regional reports.
   Keep those within 10 km and use two adjacent time bins of width h for
   h = 30 minutes and 6 hours. Balance counts, requiring at least three in
   each. The projection, uncertainty, dead zone between centroids and
   attenuation are fixed in motion.py. Sum the two signed log corrections
   z, each bounded by 0.15. Compare V5.4 × exp(z), V5.4 × exp(−z) and V5.4.
   Beating reversal alone is insufficient.
3. Primary V5.5 is the adaptive pool × exp(z/2). Report pool alone,
   both motion arms and the combination against V5.4. Also compare to
   adaptive ETAS. Report paired nats/event, exp(nats/event), integration
   error and paired time-block bootstrap intervals, per task. Check that
   forward and reverse differences sum to the negative exposure penalty.

Use the V5.4 score plus the sum of log multiplier ratios on targets minus
the integrated multiplier difference using the same regional controls.
Replay V5.2 this way as a regression check. Record support of z and the
best possible empirical gain of a hypothetical ±0.30 log change restricted
to this support. This bound applies only to this correction on this panel.

Keep V5.4 as the reference. Require gains on all seven tasks and a lower
95% paired interval above one on at least five to flag a candidate for
independent replication. Repeated exploration and overlapping catalogs
preclude confirmatory claims. Run the [waveform experiment](WEAK.md)
separately. Detector performance never enters these forecast scores.
