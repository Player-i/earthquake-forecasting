# Generic Reasenberg–Jones replay

This offline benchmark reproduces the **generic model** in [OpenSHA OAF at
287978f](https://github.com/opensha/opensha-oaf/tree/287978f775f757f43da83e3bc6b7e4b621189c74).
It estimates the chance of at least one aftershock at each magnitude threshold
in the next seven days. It uses no study labels, local fitting, early counts,
sequence-specific update or analyst intervention. Each row supplies its own
seed magnitude, coordinates and elapsed time to the study forecast start.

This is a retrospective model comparison. The probabilities are **not issued
USGS forecasts**. The study fixes its own seeds, eligibility, geographic
windows, catalogs and clock. Generic RJ describes a sequence and has no
explicit radial density. We apply its probabilities directly without
rescaling to the study radius, simulating operational search regions or
centroid adjustments, or adding a background rate. The study can count
unrelated earthquakes within those windows. We use nominal thresholds
4.0, 5.0 and 6.0 as in the forecast bins. The study's half-bin tolerance for
observed magnitudes can admit high-precision reports just below these values.
We retain model precision before the four-significant-digit JSON rounding
in `USGS_AftershockForecast`.

## Offline resources and tests

Set `QUAKE_WORKDIR` to the working data directory. If the two resources are
absent, fetch them once from the pinned public commit. From the repository root
run

```bash
base=https://raw.githubusercontent.com/opensha/opensha-oaf/287978f775f757f43da83e3bc6b7e4b621189c74/src/main/resources/org/opensha/oaf/rj
dir="${QUAKE_WORKDIR:?}/adaptive/agency"
mkdir -p "$dir"
for name in TectonicRegimeTable.dat GenericRJ_ParametersFetch.json
do
    curl --fail --location "$base/$name" --output "$dir/$name"
done
python -m pytest -q adaptive/test_rj.py
```

The loader verifies both SHA-256 hashes in `rj.py`. Prediction only reads
local files. The reference values in `test_rj.py` come from five synthetic
inputs run through the pinned calculation methods in Java 21 JShell.
The harness extracted the Java grid, parameter and probability methods,
opened the local table directly, and passed parameters from the pinned JSON.
It omitted unrelated dependencies and the production pipeline. The five
locations return STREC codes 11, 13, 4, 13 and 11, respectively.

## Calculation and source trail

The [Java package](https://github.com/opensha/opensha-oaf/tree/287978f775f757f43da83e3bc6b7e4b621189c74/src/main/java/org/opensha/oaf/rj)
contains the methods below. In the adjacent `aafs` package,
`ForecastParameters.fetch_generic_params` selects the regime at the seed
and `ForecastResults.calc_generic_results` constructs the model with
the seed magnitude.

1. `OAFParameterSet.getRegion`, `TectonicRegimeTable` and
   `OAFTectonicRegime` assign the nearest 0.05° Garcia/STREC grid point
   and map its code to the generic Page et al. parameters. The only
   special polygons in the pinned configuration are in California,
   outside Chile, New Zealand and Turkey. Depth plays no role here.
2. `GenericRJ_Parameters.get_aValueSigma(M)` sets the variance of
   productivity to `sigma0² + sigma1² / 10^max(M,6)`. The floor applies
   only to this variance. The rate uses the original magnitude M.
   `RJ_AftershockModel_Generic.apc_build` weights the 401 values of
   a from −4.50 through −0.50, spaced by 0.01, by a Gaussian centered
   on the regime mean. The regime fixes p, c and b.
3. `RJ_AftershockModel.apcFinish` normalizes the grid and drops the
   smallest weights up to total mass 0.0001, keeping ties together.
   The remaining weights sum to one after renormalization.
4. For each threshold m and start s in days after the seed,
   `AftershockStatsCalc.getExpectedNumEvents` integrates
   `10^(a + b(M − m)) (t + c)^(−p)` from s to s + 7 to give N(a).
   `RJ_AftershockModel.getProbOneOrMoreEvents` averages
   `1 − exp(−N(a))` across the retained weights, integrating uncertainty
   in productivity with the conditional Poisson distribution.
