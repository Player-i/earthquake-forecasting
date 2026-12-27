# Bayesian Reasenberg–Jones comparison

This offline benchmark applies the Bayesian combination in
[OpenSHA OAF, commit 287978f](https://github.com/opensha/opensha-oaf/tree/287978f775f757f43da83e3bc6b7e4b621189c74/src/main/java/org/opensha/oaf/rj)
to the study's early observations. It estimates the probability of at least
one M4+, M5+ or M6+ event in the seven days beginning at the study forecast
start. It uses the generic regional prior and updates only the productivity
parameter for each seed. No study outcomes are used.

## Inputs and interpretation

Call `ranking.bayes.predict(f, h)` with one row per seed in `f` and the same
48-hour M3+ reports used by the study's ETAS model in `h`. Use a distinct
`id` for each seed and the same key for its reports. Observations must
already be restricted to the seed disk. The function counts reports from
`h` directly. Each seed absent from `h` contributes a zero count. This is
evidence of low productivity, so the forecast can differ substantially
from the generic forecast even for a quiet sequence.

The study uses the constant-completeness option with nominal Mc = 3.0
throughout days 0–2. The seed itself is excluded and observations exactly
at 48 hours are included. The short interval between 48 hours and the
forecast start contributes neither observations nor fitting exposure.
Study magnitudes ≥2.95 enter the M3 bin, including high-precision values
below 3.0. This matches passing the study's binned observations to the
Java method. Passing raw, unrounded observations to Java would exclude
values below 3.0. The rate integrals use nominal magnitudes 3, 4, 5 and 6.

These are retrospective comparison probabilities. USGS did not issue them.
The study imposes its own seeds, catalogs, regions, magnitude bins and
clock. It does not reconstruct the operational choice of model, catalog
revision history, fitting window, completeness thresholds, centroid,
search radius or analyst adjustments. In particular, missing early
reports after large earthquakes can depress the productivity estimate.
Unrelated events inside a disk can inflate it. RJ has no explicit spatial
density or separate background term here. The calculation assigns the
entire sequence forecast to the study disk. The inherited region lookup
rejects a bounding box around California's special override polygons.

## Calculation

1. Use the [generic replay](../adaptive/RJ.md) for the STREC lookup and
   pinned parameters. The generic Gaussian prior for productivity a uses
   all 401 points from −4.50 through −0.50 in steps of 0.01. Its variance
   is σ₀² + σ₁² / 10^max(M,6) for seed magnitude M.
   `ForecastParameters.fetch_seq_spec_params` constructs
   `SeqSpecRJ_Parameters` from the generic parameters, giving the same
   grid and fixed regional b, p and c.
2. For threshold m, let Λ(a,m,u,v) be the integral of
   `10^(a + b(M − m)) (t + c)^(−p)` over days u to v.
   With n qualifying early reports, the log likelihood in
   `RJ_AftershockModel_SequenceSpecific.apc_build` reduces to
   `n a log(10) − Λ(a,3,0,2)` plus terms constant across a. The event
   times affect those constants, so the count alone suffices for this
   update. Individual magnitudes above the cutoff and distances within
   the disk do not affect the update.
3. `RJ_AftershockModel_Bayesian.setup_model` multiplies the two
   `getPDF_a()` densities on the common grid. The Python implementation
   combines them in log space. Each input uses its full grid. Only after
   combining do we apply the `apcFinish` support rule for prediction,
   removing up to 0.0001 of mass from the smallest weights, keeping ties
   together and renormalizing.
4. For each m in 4, 5 and 6 and start s from `f.start`, average
   `1 − exp(−Λ(a,m,s,s+7))` over the retained posterior. This follows
   `RJ_AftershockModel.getProbOneOrMoreEvents` before JSON rounding.

## Verification

Follow [the offline resource instructions](../adaptive/RJ.md) for the two
checksum-verified files. From the repository root run

```bash
python -m pytest -q adaptive/test_rj.py ranking/test_bayes.py
```

The reference test uses the generic replay's five synthetic locations
(STREC codes 11, 13, 4, 13 and 11), with 0, 27, 5, 412 and 2 reports.
For each positive n, report j has magnitude 3.0 and time
`floor(172800000 j / n)` ms after the seed for j = 1 through n.
A Java 21 harness ran the pinned generic, sequence-specific, Bayesian,
normalization and forecast methods with parameters from the pinned JSON.
It supplied minimal rupture and constant-completeness objects, used the
analytic branch of `AftershockStatsCalc.getPageExpectedNumEvents` and
substituted direct histogram lookup after verifying exact grid alignment.
This checks the numerical calculation independently of the production
service. The test compares all 15 unrounded probabilities to the Java
outputs. Additional synthetic checks cover count sufficiency, timing,
region exclusions and the study's binning convention.
