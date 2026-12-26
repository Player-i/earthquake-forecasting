# V5.23 · Direct offline comparison with published USGS aftershock forecasts

The goal is a 50× geometric probability gain per forecast decision.
Do not change the denominator if it proves impossible. For binary
outcomes the perfect-score ceiling is exp(mean USGS negative log score).
This is a new count model for recorded earthquakes. The historical
continuous ensemble, weekly V5.10 and sealed studies are unchanged.

## As-issued experiment

Freeze [discovery](cohort.py) on the November 2026 public archive
[06f1084f](https://sciscape.io/p/06f1084f1a744733582e3a63a15947e064177f533a4b86e4f26b2d410d2df3b2).
Prior work on this archive reports excess predicted aftershocks below
catalog completeness. This motivates a model based on actually reported
counts. This is exploratory, not a blind holdout. No outcome fitting.
The deterministic 162-version candidate list has SHA-256
7013134e2a97f4a14622afe6219afb8814e84c20da1c91a1599de04d9c9852f5.

Take one version per event, earliest by update among circular USGS OAF
products in the archive with technical data, catalog cutoff no later
than nominal creation, nominal lag 1–7 days and update strictly before
the seven-day target. Require ComCat superseded UPDATE match on code,
source and milliseconds. Require actual file creation, product update
and index all before start, verify both product SHA-256 hashes and
original counts, region, magnitude and timing. Log failures without
replacing a selected version. Lock eligible products before scoring.

Primary panel starts 2026-01-01 through 2026-09-30 UTC. Independent
earlier date check 2024-12-01 through 2025-11-30. December 2025 is
an embargo. Only use as-issued catalog statistics for prediction.
Evaluate any M3+ earthquake (M4+ secondary) in the precise USGS
circle and depth range over [start, end), raw catalog magnitude at
least threshold minus 0.05, excluding mainshock IDs. Verify against
the November ComCat extracts at least 28 days after window end.
Require coverage, cross-check archived counts, and disclose differences.
Include empty sequences. No changes to published probabilities except
common numerical bounds [1e-6, 1-1e-6] for scoring.

## Frozen challenger

Assume a Poisson intensity K/(t+0.05) at elapsed days t, with Gamma
prior on K of shape 0.25 times 10^(3−threshold) and rate 2. These are
fixed weak prior choices. Let n be the archived number at that threshold
from mainshock through catalog cutoff d. Integrated history A is
log((d+0.05)/0.05). Future exposure B is log((s+7+0.05)/(s+0.05))
where s is forecast start in days since mainshock. The predictive
probability of one or more is 1−((2+A)/(2+A+B))^(shape+n).
The gap between d and s is unobserved, not quiet. No population
calibration or use of USGS forecast probability in this challenger.
Ablate history (n=A=0), decay (constant rate, A=d and B=7),
and report an equal probability average with USGS separately.

## Inference

Pair binary natural log and Brier scores, expected hits and observed
hits. Bootstrap entire sequences grouped by connected circles overlapping
in time and space, 10,000 draws of groups with replacement (NumPy
default_rng 523, percentile 2.5 and 97.5). Show leave-one-group-out
range, and M3 results split by published Mcat above vs at/below 3.
Require primary lower bound >1 and earlier point >1 for directionally
replicated superiority, both lower bounds ≥50 for the target. Report
all losses. Independent implementation must check primary points.
Use no aggregate product of likelihoods as a multiplier. Evidence on
recorded reports need not transfer to underlying seismicity or alerts.
