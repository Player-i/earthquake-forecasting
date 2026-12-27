# V5.21 · Does learned timing and location help at a common forecast count?

[V5.20](../results/v5.20/README.md) found that the weekly count correction
again underpredicted the active winter. Separate the forecast count from
the remaining learned intensity by giving the learned model the refitted
adaptive online ETAS expected count, calculated before each issue.
No new fit, tuning, observed target counts or selection among rivals.

## Fixed population

Use all 72 consecutive Southern California M≥3 Sunday weeks starting
2024-09-15 through 2026-01-25, including quiet weeks. Concatenate these
immutable weekly ledgers in date order (SHA-256).

~~~
v5.15  2e8cbb5770b0c455dace7a2297abf84843c57000423b70528406bc51722b84dd
v5.14  c4c50d1beae06d5c129f5bd48f517006a8585c374b4f94a4b64df9771e36ab52
v5.20  e641e539aade875d640798b3ce4ccec795590ea0e7c186e4edb31e1b72bde46b
~~~

Use late history as primary and early (24h older cutoff) as a sensitivity.
Retain the original clipped cells and verification targets. Audit +28 days
versus annual for V5.14–15 on IDs, week, cell and millisecond. If any
differ, report the original mixed deadlines explicitly. V5.20 uses +28.
Repeat excluding the February 16, 2025 week for archive sensitivity.
This is an internal test on examined outcomes, independent of the sealed
V5.13 and V5.17/19 comparisons.

## Rate matching and held-out integration

For each issue let E be refitted adaptive online ETAS expected reports,
A and B the V5.10 primary and check exposure estimates from independent
target-free queries. Neither uses the history calibration samples.
Multiply the entire learned intensity by c = E/A. Evaluate on B with
L_check + n log c − (c−1) B. Use the archived refitted adaptive online
score as comparator. Retain the full penalty on quiet weeks. Do not
set the assessment penalty to E. Check the alternative calibration
stream gives identical normalized scores after rescaling both integrals.
Repeat reversing A and B to diagnose normalization noise. No clipping.

Report primary and reversal versus ETAS and versus the original learned
rate evaluated on the same assessment sample. Include original V5.10,
fixed 0.95 and unscaled versus ETAS on B. Report exp(total paired
difference / reports), exposures, 95% paired percentile limits using
10,000 circular two-week block draws (NumPy default_rng seed 521,
ceil(N/2) starts, truncate to N), omit zero-report ratios and count them.
Delete each issue month in turn. Also give the primary with four-week
blocks. Require a primary lower bound above one and reversal gain above
one to support an advantage over ETAS. Report each source separately
as a diagnostic. The two Monte Carlo estimates are noisy, so this tests
an implementable rate adjustment, not an oracle normalization.
