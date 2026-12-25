# V5.47 · Does background inferred only from recent activity transfer?

V5.46 recovered active probability but paid more on quiet windows. Revert
its mark correction and test whether the constant-rate term should learn
only from the last two forecast lengths. Keep V5.29's mark fraction.
No fitting to scored outcomes. All posterior updates use only the
attached technical history available before issuance.

## Prediction and ablations

The declining component A/(t+0.05) acts throughout. With prior
probability one half, add a constant B during (d−2L,d] and the
forecast window of length L. Here d is the cutoff age in days.
Use independent Gamma priors (shape, rate) of (0.25,2) and (0.1,35).
Earlier reports must be assigned to A. Sum over assignments of recent
reports using their exact event-time likelihood. Integrate the rates
over the complete original target. The observation gap adds neither
counts nor exposure. Mix the two forecasts using posterior model odds.
Compare with forced inclusion (always_local), V5.29 alone, full-history
V5.38, V5.41 and V5.43, V5.45 slope, V5.46 split and the half-USGS blend.

## Independent window screen and repeated sequences

Use the ordered 147-product screen in cohort.py with SHA-256
8d093377c2e4888c0b147425181edaec2684abd7354fd1d17733c38a5401a040.
Reserve the monthly releases at days 154, 196, 238, 280 and 322 in one
study. These ages are spaced six weeks apart and the first begins after
the day-112 month. Require disjointness from the previous target windows,
including all V5.44–46 reservations. Exclude embargo-crossing histories,
use no October 2026 or later outcomes, and no sealed episodes.
Use the V5.44 clock, coverage, product, geometry, magnitude, maturity
and assessment checks. Lock both original files per product by hash
before scoring. Do not replace missing products or tune to age strata.

Primary ratio weights each decision equally. Join repeated mainshocks
and overlapping space-time circles transitively before resampling all
their decisions together. Report an equal-mainshock point estimate as
a sensitivity check. Use paired 95% intervals with 10,000 group draws,
seed 529, V5.30 category normalization, integrated forecast probabilities,
binary threshold and Brier scores, active/quiet log differences and
leave-one-group-out ranges. This is one exploratory follow-up, separate
from the first three attempts. Require the same conservative 98.3333%
bounds above one versus both USGS and V5.29, nonnegative active log
gains and M4 ratios at least one against both with at least one M4 hit.
Require USGS lower bound at least 2.37 for that goal. No automatic
promotion. These familiar sequences do not establish external replication.
