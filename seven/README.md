# Seven matched comparisons

This implementation extends the existing SCEDC experiment to all seven California configurations in the official EarthquakeNPP release. The study uses seven input settings on five source catalogs. Their regions and years overlap. The three SCEDC settings use the same target earthquakes. See the [fixed design](PROTOCOL.md) and [source manifest](sources.sha256).

## How to read the results

The M3+ task is primary. Each model receives all previous reports meeting the specified history threshold inside the same polygon, including the same auxiliary history. For the M3-only controls, refit each model using only M3+ reports in that same catalog. M4+ is an extension of the same exercise. The user-facing benchmark question concerns likelihood per event, not classification accuracy, percentage loss reduction, or fixed-horizon aftershock probability.

For a model with target intensity λ and evaluation window W, the joint log likelihood is the sum over target events of the log of the rate integrated over the event's reporting cell, minus the integral of λ over all of W and the full geographic region. The expected-count term includes quiet periods. For N identical targets, the reported ratio is exp[(LL of V3 − LL of reference)/N]. One is a tie. A ratio of 1.5 corresponds to a gain of log(1.5) natural log units per target. Nothing in this design estimates operational USGS forecast performance.

The ETAS history model uses EarthquakeNPP's prescribed starting parameters and uniform background. Fit via the project's etasfast implementation using the ETH kernel. Reference magnitude is Mc minus half of the 0.1 reporting step. Standard ETAS multiplies both event rates and exposure by the fraction of fit-window reports reaching the target. The calibrated reference estimates separate amplitudes by maximizing the same target likelihood, including small-source productivity where possible. The relative amplitudes of a uniform background, an auxiliary-years Gaussian mixture and large and small parents are nonnegative. Kernel shapes remain fixed at that history's fitted values.

V3 uses the public reproducible starting correction on the same standard ETAS. It predicts a multiplicative correction from a boosted classifier distinguishing target events from controls sampled under ETAS. The training offset and normalization are estimated with training data only. V3 retains 10% of the standard ETAS intensity. This is the original fixed 400-tree recipe with no hyperparameter search. The later 30-round model and the weekly M4+ models play no role.

The protocol is a Stockman-style fixed-target extension. Magnitudes are rounded by the upstream ETAS convention. EarthquakeNPP's preprocessing perturbs positions when duplicates occur anywhere in a file. Those perturbations are reversed with the published random sequence on each chronological prefix to prevent future duplicates leaking into feature inputs. Times are rounded to milliseconds and ties excluded. The original projection columns are discarded. Event rates integrate over 0.001-degree reporting cells clipped to each true polygon. Full cells use a two-by-two Gauss rule. Polygon fragments use triangles and a degree-four rule. Grid points near the same boundary use the same convention for both arms. The ETAS regional fractions and control samplers retain local planar approximations. Two independent exposure estimates are stored for the learned correction. These scores differ in target and spatial convention from the benchmark's published native-cutoff point scores.

## Files

* Development outputs live in results/seven/dev. The val rows are train-only forecasts on validation. The test suffix on fit and correction parameter files denotes the intended use of a model fit through the day before the official test. No test events are used to fit those models.
* The separate review archive holds results/seven/evaluation. Data from evaluation must be kept outside future selection. For each stage, targets.csv records cell intensities and event identity, blocks.csv records event log rewards and two exposure streams, scores.csv provides totals and comparisons.csv reports paired ratios, uncertainty and sensitivity. In per-event files t, and in block files start and end, are days since the auxiliary start UTC. Event IDs are scoped to a catalog. The M3-only SCEDC control is reused by identity.
* Input subsets and fitted binary estimators reside outside the repository. Each source file, prefix, fit, and tree has a SHA-256 check. The development lock also binds scoring code. These are local integrity checks. They cannot demonstrate independent preregistration or cure prior familiarity with historical periods.
* The paired intervals use 10,000 draws of contiguous runs of two or six 30-day blocks, wrapping at the period boundary. Each draw includes the same blocks for both methods, including the last partial block. Intervals are suppressed for inadequate or degenerate support. A gain marked as worst_drop6_gain removes the most favorable six adjacent blocks for that contrast, without wrapping, among deletions leaving targets. The two stream gains help identify numerical sensitivity. Interval coverage does not include estimation uncertainty or past model selection. The many intervals are pointwise.

## Verification and rerunning

For an independent check, extract a package at its own root. Verify the included hashes before running code. With Python, NumPy and pandas installed, run

```sh
sha256sum --quiet -c SHA256SUMS
python -m seven.audit dev
```

In the separate review archive, run `python -m seven.audit evaluation`. The independent audit reads per-event rates, reconstructs common target identities, reconstructs scores with quiet time, and independently calculates the paired intervals and sensitivity checks. It cannot verify the physical completeness of the underlying catalogs.

For fresh fitting use a new working copy of the code from the development archive. The development package has already computed results. Move the supplied results/seven/dev folder outside your working copy if fitting on different hardware. Exact numerical reproducibility of the EM and tree fits depends on the libraries, compiler, processor and reduction order. The immutable-file checks intentionally reject changed output bytes.

```sh
python -m pip install -r requirements.txt
export QUAKE_WORKDIR="$HOME/earthquake-npp-replay"
bash seven/run.sh develop
```

Use Linux with GCC and OpenMP, Python 3.13 and the pinned dependencies. The raw full-period source CSVs are read by the partitioner only. The public inputs are read from the pinned EarthquakeNPP checkout at QUAKE_WORKDIR/.cache/forecast_v4/npp_bench/repo, or downloaded from the pinned GitHub commit and verified if absent. The development partitioner immediately slices out the prefix before any coordinate recovery, fitting or feature computation. The engine receives only materialized development subsets. The held partitioner refuses to run without the trained recipe and lock, rechecks the prefix byte for byte, and writes evaluation events in a separate directory. Binary estimators are loaded only from local fits verified against the correction hashes. Never load untrusted pickle files.

Perform the following separately and only when ready to score the fixed experiment.

```sh
bash seven/run.sh evaluate
```

Synthetic tests cover time ties, future observations, calibration accounting, coordinate recovery, nonrectangular boundaries, bootstrap support, consistency between cuts and immutable writes. Run with `python -m pytest -q seven`. An authorized prospective replication would require a new window and time-stamped catalog snapshots, with forecasts stored before verification.

## Sources and credits

* [Stockman et al. (2023)](https://arxiv.org/abs/2301.09948) for the fixed-target comparison idea. [EarthquakeNPP](https://github.com/ss15859/EarthquakeNPP/tree/26d18048e1ca8ff2b02c7016b993de48ed0760f5) from Stockman, Lawson and Werner, with its [MIT license](EarthquakeNPP-LICENSE.txt) and [paper](https://arxiv.org/abs/2410.08226).
* [U.S. Geological Survey](https://www.usgs.gov/), Department of the Interior for the ComCat data. USGS-produced information is public domain in the US.
* [SCEDC](https://doi.org/10.7909/C3WD3xH1), [SCSN](https://doi.org/10.7914/SN/CI), and [Ross et al. (2019)](https://doi.org/10.1126/science.aaw6888) for QTM. [SCEDC public data terms](https://registry.opendata.aws/southern-california-earthquakes/).
* [White, Ben-Zion and Vernon (2019)](https://doi.org/10.1029/2019JB017641), A Detailed Earthquake Catalog for the San Jacinto Fault-Zone Region in Southern California. [Data](https://data.mendeley.com/datasets/7ywkdx7c62/1) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes include coordinate recovery, time and magnitude rounding, cropping and generation of derived intensity and score tables.
* ETH Zurich and Leila Mizrahi, [ETAS](https://doi.org/10.5281/zenodo.6583992). Source data remain subject to their respective licenses.
