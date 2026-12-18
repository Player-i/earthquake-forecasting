# Seven-day Southern California M3.0 issue-time stress test

Frozen after seeing the earlier continuous scores, examining the reports
and auditing the preceding-week input revisions at the three thresholds.
No scores from the new seven-day forecasts have been calculated. This is
a separate retrospective task, not a prospective test or a replication
of the daily forecasts.

* Use all 38 Sunday 00:00 UTC issues in forecast_v54/confirmation.csv,
  February 1 through October 25 2026, with April 19 absent. Freeze each
  history at the listed SCEDC commit, strictly before issue. Use all
  eligible reports in that year's snapshot, the same 2020–25 annual
  snapshots (available by January 31 2026) and pre-2020 history. Use
  the December 12 reference snapshot solely to score the half-open
  seven-day period starting at issue. Apply the common V5.10 M3.0
  magnitude, cell, time and rectangle rules. Keep empty periods.
* Forecast a deterministic Poisson intensity from the history available
  at issue. Both the learned features and the ETAS kernels age with
  forecast time. There are no within-week catalog updates, no simulated
  future parents and no feedback from the reference. This is a transfer
  of the V5.10 rate to a different task. Its historical development
  included observations from this period. A catalog's commit time is a
  proxy for availability.
* Refit the original V5.10, regional and adaptive ETAS on pre-2014 inputs.
  Include fresh regional and adaptive ETAS fits through 2025 as in
  challenge_rolling. Report each ETAS raw and with count scaling.
  Continue the original models' 2020–25 count and exposure histories.
  The fresh ETAS fits start at unity in January 2026. At each issue,
  reconstruct updates from complete 30-day blocks since January 1 closed
  by the snapshot time using only that snapshot. Hold each scale fixed
  over the forecast week. Keep the original 200 prior, clipping and
  independent V5.10 feedback samples (5100+i, 6100+i, ordinal 74 on
  January 1). Use the primary stream for ranking.
* Integrate the regional-ETAS correction with 128 controls per expected
  report, rounded with minimum one, seed 931000 + zero-based issue number.
  Include the full regional exposure. Use the same clipped 0.001-degree
  cells for all models. Report exp(total paired nats per report) against
  all eight ETAS entries and the strongest fixed competitor, with 2,000
  paired issue-month resamples, seed 1, reselecting the best fixed
  competitor per draw. Include the second stream and a leave-one-month-out
  check. Intervals are descriptive. Report failures or losses.
* Separately match IDs from the seven days immediately before each issue
  against revised records at M2.0, M2.5 and M3.0. Quantify missing,
  unmatched and changed reports. Thresholds and history windows share
  data with other analyses. No worldwide or real-time ranking follows.
