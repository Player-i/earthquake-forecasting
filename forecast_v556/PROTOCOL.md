# V5.56: integrate shifts in aftershock productivity

The V5.47 background can raise late rates; V5.55 failed to improve it.
Test a different mechanism. The declining Omori component A/(t+.05)
has a rate multiplier c in the last two forecast horizons and continues
that multiplier into the target. Use fixed c=.25,1,4 with prior
probabilities .25,.5,.25 and exactly integrate the Gamma(.25,2)
productivity posterior, including the rate-dependent exposure. Same M4
share as V5.29. Count each report once. No observation in the release gap.
Candidate is equal probability blend of unchanged V5.47 and posterior
average of these three productivity states. Regime-only mixture, fixed
prior mixture, fixed down and up arms are explicit ablations. The c=1
arm equals V5.29. Independent numerical integration tests all weights
and probabilities. No fitted values or changes after outcome access.

Use the 66 older untouched day63 weeks already reserved in V5.53
screen.csv, selected by V5.53 cohort, restricted to start <2026-01-01
and exact original pre-December-2025 assessment. The separate V5.53
2026 calibration candidate never scored these 66 weeks. No calibration
or training on this sample. Screen SHA-256
b47a4f972ade9f6b17d69b635a7c11c8064fca9a925f7000793453a64141b707.
These are familiar mainshocks and historical periods; do not assert
that our research decisions occurred before issuance. Exact file,
clock, observation and geometry checks and 300 second deadline of
V5.51 apply, with all pre-start releases as sensitivity. Prior target
reservations and sealed periods stay excluded. Freeze manifest before
any target scoring.

Use the same V5.51 weekly maximum-class probability, binary M3/M4,
Brier, paired group uncertainty (10,000 resamples, seed 529), adjusted
98.3333% endpoints, active/quiet and equal-group sensitivities.
Compare against original USGS and V5.29/V5.47 primarily. Both reference
model and USGS adjusted intervals must lie above one, with nonnegative
active contributions, M4 ratio >=1 and at least one M4 hit. Record
1.3 point target and stronger adjusted lower endpoint separately. Prior
results remain immutable. No deployment, promotion or live forecasts.
