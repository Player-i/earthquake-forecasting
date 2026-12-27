# Chronological check of the spatial response

This follow-up was chosen **after** the 2023–25 comparison. The combined
correction missed its primary criterion there. Spatial response by itself
looked more promising over a week. The original comparison stands as scored.

Before scoring any 2026 windows, freeze the following design. Use the same
training releases, kernels, coefficients, widths and response distribution.
No refits on 2023 or later. Verify the calibration against the original file.
Forecast every Sunday from February 1 through October 25, 2026 at 00 UTC
using the same 36-hour rule. April 19 lacks a fresh snapshot. This leaves
38 issues with 266 disjoint forecast days. Use the December 12 UTC snapshot
of the 2026 archive (a76218b6a65c40e682ef8eeee6795613cc9358a6) for the
reference labels. Maturity varies and some reports can change again.

Primary check is learned spatial response alone versus unmodified for M≥3
over seven days. Success requires positive full gains after also removing the
busiest issue month, and above fixed blur over the full period. Retain the
same paired whole-month bootstrap, highlighting that nine months are few
independent units. Give the other original arms, cutoffs and horizons as
secondary diagnostics. This is an out-of-time retrospective check, not a
prospective forecast. Keep the benchmark reference unchanged.
