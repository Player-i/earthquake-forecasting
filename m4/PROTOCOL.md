# Active sequences and M4+ risk

The earlier SCEDC 30-round model is the starting point (climbed3 and
climbed4 from the frozen OAF transfer). No use of the earlier USGS
search selection. Both previously reported periods, 85 and 67 decisions,
are now development only. Use one weekly launch per mainshock. Select
active sequences with one or more reported M3+ aftershocks at issue,
regardless of subsequent activity. December 2025 stays excluded.

The target is 1.30 times issued USGS on the established three-category
weekly probability score for active cases, with no binary M4+ loss.
Report binary M4+ separately against the same 1.30 threshold. The gain
is exp(mean of log probability differences) with V5.30 flooring. Only
forecast probabilities of recorded events in the same time, circle and
depth window count. USGS probabilities are used only for comparison.
Scores conditional on future events are diagnostic.

Fit a dedicated M4+ logistic offset relative to the learned transfer,
with regularized effects of mainshock size, reporting completeness and
the mix of aftershock magnitudes. Keep the conditional chance of a
smaller event given no M4+ fixed at this first step. This changes the
marginal probability of any M3+ coherently. Only earlier active training
decisions whose week ended at least 28 days before the new catalog
cutoff inform the optimizer. The old outcomes were previously examined
and come from a revised archive. This is a forward calculation on
development data, not a prospective test.

After that baseline, each new agent writes one row-local change.
Apply changes in order, using the current prediction. Use a fixed grid
of 0.25, 0.5, 0.75 and 1 for the probability weight on the proposal.
Weight active joint and M4+ log scores equally. Require a mean increase
of 0.0005 nat, no pooled loss exceeding 0.002 nat in either metric, and
no single-period loss over 0.01 nat in either. Leave inactive predictions
unchanged. Retain the learned component. Record the full proposals
and all decisions. Freeze once the development joint target and M4+
guard are met, or after six consecutive rounds fail these criteria.
Do not tune on later verification. A fresh claim requires new, mature
active sequences with the same issue rule and no overlap. Do not use
the project's reserved targets.

Separately, run a single stress check on the disjoint V5.31 mainshocks
after freezing. These launches are 9–140 days after the mainshock and
were studied elsewhere. Never pool with the standard 1–7 day cohort
or claim a fresh replication. Use only development labels strictly
eligible at each issue clock. Save forecasts only for the eleven
available V5.24 autumn releases. The archive lacks mature verification
for both active ones. Neither external panel can influence selection.
