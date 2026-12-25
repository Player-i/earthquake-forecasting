# V5.57: independent remaining historical monthly window transfer

Prespecified primary predictor is **unchanged V5.47**. It is the model
with strongest previously reported monthly transfer, not a newly fitted
model. It has two-horizon recent background and original V5.29 magnitude
thinning. Compare with actual issued USGS Reasenberg–Jones monthly
probabilities and duration-matched V5.29 (nested). Also report the fixed
V5.56 productivity-regime mixture as a secondary diagnostic, not a model
eligible for primary promotion. Prespecified V5.47 component, persistent,
ungated, gate, half-USGS and V5.56 regime/down/up/prior-only arms are
ablations. No calibration, fit, hyperparameter search or selection on
this assessment.

Reserve the 12 remaining disjoint original 30-day issue windows before
data retrieval or scoring, using metadata only. Files reserved by
V5.51, V5.53 (including both V5.56 and its entire older reservation),
V5.54, and earlier research are excluded, as are embargoes including
December 2025 and the sealed 2026 SoCal periods. The direct autumn
windows and Ridgecrest reservation are outside the retained dates.
Exact pinned metadata screen SHA-256:
48078f9a45c0b354a516d7b58532ca758b0a194e7baa070878a45192de7c378c.
No 2026 windows survive; these are 12 pre-December-2025 decisions from
12 historical mainshocks. Previous windows on familiar sequences may
have been scored. This is a small additional holdout-window test, not
an independent external replication or evidence of geographic or
modern-period transfer. Do not fill exclusions or change the screen.

Follow V5.51 file/hash, indexing-clock, observation, original geometry
(circle and depth), history cutoff, product window, and catalog recount
checks. Require five minutes between official index time and forecast
start in primary; use all pre-start indexed products as sensitivity.
Require at least 60 days of issue-time history. Freeze verified manifest
before scoring; no incomplete data, substitutions or future inputs.
Independently verify V5.47 and V5.29 integrated predictions by the
V5.47 Gauss-Jacobi calculation. Use original reporting cells and
threshold count conventions for M3 and M4 (2.95 and 3.95), and 28-day
maturity margin. Recompute outcomes from the pinned extracts and
require agreement with archive.

Primary metric is the exponentiated paired mean log-probability
difference of three mutually exclusive maximum magnitude categories
(below M3, M3 to below M4, M4+), not event intensity likelihood, using
the existing 1e-6 floor and normalization. Report binary M3/M4, Brier,
active/quiet contributions, attainable score ceiling, and leave-one-
group-out range. Equal-window primary weighting and equal-mainshock
sensitivity. Group repeated sequences and touching space/time circles
transitively; paired 10,000-group bootstrap (seed 529), 95% and adjusted
98.3333% intervals. Require lower adjusted endpoints >1 versus both
USGS and V5.29, nonnegative active log differences, binary M4 gains
>=1 against both, and at least one M4 hit as V5.47 transfer criteria.
Report USGS point gain >=1.3 and stricter lower-bound >=1.3 separately.
Tiny-sample or all-quiet results cannot establish robust improvement,
regardless of their numeric multiplier. No change to previous ledgers,
candidate weights, deployment, production or scheduled warnings.

Run: `python -m forecast_v557.cohort DATA SCREEN_OUT`, retrieve original
products and their verified index metadata as `WORK/idx57.csv` and
`WORK/raw/`, then `python -m forecast_v557.study DATA WORK lock`;
commit manifest and protocol before `write`, then `verify`. All product
files/caches/catalogs remain local, and only aggregate scores plus
metadata/hashes are committed.
