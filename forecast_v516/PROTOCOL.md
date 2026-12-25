# V5.16 · Daily updates against Sunday forecasts

Freeze before computing daily scores. V5.13 remains sealed. V5.14 and V5.15
found inconsistent gains from a 24-hour change in weekly deadlines. Test
whether refreshing the history every day improves the same model on the
same targets. This is a retrospective policy experiment on examined
periods, with new within-week releases. No tuning, pooling or model selection.

* Primary 2025-02-02 through 2025-12-27 inclusive, 47 Sunday weeks.
  Replicate separately 2024-09-15 through 2024-12-28, 15 weeks. Include
  all 434 days. Use V5.14 and V5.15 fits, historical state, original offsets,
  region, rounded M≥3, annual revision labels and clipped 0.001° reporting
  cells respectively. Reuse only training bundles matching their recorded
  state. No updated parameters. Reuse Git history of SCEDC/SCEDC-catalogs
  at each annual label commit, latest first-parent commit strictly before
  00 UTC each day, at most 36 hours old. Keep repeated releases. Verify
  Git blobs and pin digests. Commit time proxies availability.
* Retain the V5.14 complete-prefix exception for the February 21 truncated
  file, now affecting February 22. Repeat without the February 16 week.
  Fail closed on other partial records, missing inputs or future origins.
  Reject label IDs already in that arm's inputs. Use annual revisions
  only to score, never for within-year feedback.
* Every day compare a fresh issue with Sunday's history and scales held
  fixed, letting all kernels age. Use identical half-open one-day targets
  and controls procedure. Recompute calibration only with complete 30-day
  blocks visible at issue as in V5.14, two separate streams. Integrate
  regional ETAS plus sampled learned residual with max(2, round(128 Q))
  controls for regional daily expectation Q. Common seeds 943000+i
  (2025), 944000+i (2024), zero-based day index, repeat assessment
  with +100000. Sunday arms must coincide. Confirm weekly event counts
  and raw ETAS scores against prior late ledgers up to numerical error.
* Primary gain is exp(sum of daily integrated V5.10 log likelihood
  differences / total reports). Apply the 13 V5.14 contrasts with early
  meaning frozen and late meaning daily. Compute fixed 0.95 and unscaled
  ablations before aggregation. Sum daily scores and expected counts to
  weeks, including scaled ETAS exposures. Split into weekly count and
  remaining time/cell terms as descriptive diagnostics only. Repeat
  V5.14 paired 2-week circular bootstrap (2000 draws, seed 1, reselect
  best of eight ETAS per draw), issue-month deletions and report the
  interaction with raw refitted adaptive ETAS. For a replicated benefit
  require primary lower 95% limit above one and both independent point
  checks above one on all three panels. Require interaction lower limits
  above one throughout to claim a differential benefit. This evaluates
  sequential forecasts with extra information, not longer lead predictability.
