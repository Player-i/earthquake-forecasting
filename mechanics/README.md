# Physical covariates for the global weekly M4+ benchmark

[Study design](PROTOCOL.md) · [Proposal interface](AGENT.md) · [Frozen model](model.py) · [Physical calculations](fields.py) · [Base benchmark](../globalbench/README.md)

Use the development ZIP for experimentation. It contains development outcomes, models, source manifests, and the issue-only files used in earlier integrity checks. It omits the new cases, their scores and all evaluation labels. The evaluation ZIP includes previous experiments as separate folders. Once opened, its cases are unsuitable for further tuning. No part of this package establishes operational safety.

## Running the development package

Use Python 3.13 with the repository requirements. The runs used Python 3.13.5, pyarrow 22.0.0, numpy 2.5.3, pandas 3.0.5, SciPy 1.18.1 and scikit-learn 1.9.1. Working from the root of an extracted copy, run

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pip install -r requirements.txt pyarrow==22.0.0
sha256sum --quiet -c SHA256SUMS
python -m unittest mechanics.test_mechanics
python -m mechanics.search
```

The search recomputes all nine proposals on the same four development folds from the parent forward predictions. Outputs are write-once and must match the packaged files byte for byte. Library versions and floating point environments matter. Use a separate research directory for a new experiment. Use the parent README to regenerate the underlying ETAS fits. The main forecast API takes a table with only authorized feature names. Prediction never uses development IDs as covariates.

## Rebuilding physical inputs

Run in an empty work directory of your choice. Rebuilding is optional for the search because the derived feature tables are packaged. The acquisition tool reads the pinned manifests, verifies hashes of cached or downloaded files, then executes local format converters. Public mirror availability can change.

```sh
D=/path/to/physical-inputs
python -m mechanics.acquire "$D"
python -m mechanics.ingest "$D"
```

Each field table aligns on the globalbench event ID, with one row per forecast. Join development_fields.csv to results/globalbench/train.csv. Availability tables contain audit-only metadata. Inputs were added to all historical partitions, including previously scored global cases. Only development outcomes are used in fitting.

### Field definitions, availability and rights

* [Global CMT](sources/fault/README.md) provides focal mechanism context from 18,734 events before 2002 in a historical NDK mirror. The archive was copied later and does not establish contemporaneous issue dates. The newer catalog and focal mechanisms of the actual mainshocks are excluded. Distance is a 3-D chord in km between the hypocenter and an older centroid. Up to 12 neighbors within 300 km contribute with weights proportional to 1 / (1 + (distance/60)^2). Both nodal planes contribute to the fault style fractions. Rakes in [45,135] degrees give thrust, [−135,−45] normal and other rakes strike slip. Coherence is the Frobenius norm of the weighted unit double couple average divided by √2. fm_ok flags spatial support.
* [ITRF2000](sources/gps/SOURCES.txt) supplies 361 static GPS velocity solutions. Fit local deformation to at most 12 nearby stations, within 2,000 km, with horizontal uncertainties at most 5 mm/year. Require four stations and at least 50 km weighted coordinate spread along the minor axis. Weight by distance and inverse variance with a 1 mm/year noise floor. Remove local rigid Euler rotation, subtract weighted means and regress the two horizontal velocity components on east and north position. gps_shear is the principal strain rate difference. gps_dilation is the horizontal trace. Both use nanostrain/year. gps_misfit is weighted residual RMS in mm/year. gps_distance is distance in km to the closest quality-screened station. gps_ok flags a usable fit. This is a sparse long-term deformation proxy.
* GEM Foundation (2014), [Global Strain Rate Model v2.1](https://doi.org/10.1002/2014GC005407), by Kreemer, Blewitt and Klein. Copyright GEM Foundation. The grid-derived data in these tables are supplied under [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/). Changes consist of matching the closest grid point within 30 km, enforcing a 2015-01-01 cutoff after the 2014 release, and computing grid_shear and grid_dilation from the horizontal tensor. grid_ok flags a match. Respect noncommercial and share-alike terms for adaptations. Source licenses remain with the original providers. See [pinned GPS links](sources/gps/SOURCES.txt).
* Modeled stress is a static historic proxy in kPa. For the nearest old mechanism assumed as receiver, project other pre-2002 point double couples within 300 km onto both possible receiver planes. Rotate ENU tensors into Earth-fixed axes. Use moment in Nm given by 10^(1.5 Mw + 9.1), infinite homogeneous isotropic elasticity, Poisson ratio 0.25, effective friction 0.4 and tension positive. The near-field guard is the larger of 5 km and two circular rupture radii at 3 MPa stress drop. Sum shear in slip direction plus friction times normal stress, averaged over receiver planes. stress_count gives valid source count, stress_signed the sum, stress_abs the sum of absolute values and stress_positive the positive share of that absolute sum. No relaxation, free surface, finite faults or current mainshock solution is modeled. These quantities describe an assumed historic loading pattern and cannot identify current causation.
* [Regional stress archive](sources/stress/README.md) contains 66 pinned files including static maps, dynamic examples and slip inputs. The two published static collections contain 50,103 modeled points. Audit spatial matches inside each forecast circle only after the documented release proxy. Report signs separately by source, with missing proportions where no points match. The [five daily GPS series](sources/gps/daily/SOURCES.txt) have 23,053 station-days, counted only after release, within 100 km and with a recent observation. Neither product is supplied to the estimator. Missing coverage never establishes zero physical stress or motion. Feature matrices use zero placeholders together with coverage flags or source counts.
* Source hashes are in [sources.sha256](sources.sha256) and the subdirectories of [sources](sources/). Additional alternate archives documented there are excluded from the automated rebuild. The USGS catalog and issued forecast collection retain their original provenance as described in [globalbench](../globalbench/README.md).

### Forecasting new sequences

Apply the trigger, geography, isolation and catalog coverage checks yourself before passing in issue-only data. For each active mainshock, supply main.csv columns id,ms_time,mag,depth,lat,lon and history.csv columns id,ms,mag,r in that order. ms_time is UTC milliseconds. ms is a positive within-circle offset of up to 48 hours in milliseconds. Use raw M≥2.95 history and r equal to epicentral distance divided by forecast radius. The calling system must also ensure each supplied event was actually available by cutoff. A revised catalog alone cannot establish this.

```sh
python -m mechanics.predict main.csv history.csv "$D" predictions.csv
```

The result contains id, t0, t1, etas, parent, and challenger probabilities. Forecasts use the frozen A model and the selected development recipe. The separate K transfer uses early counts for historical USGS decisions where full event histories are unavailable. Do not infer exact information parity with the agency.

## Integrity notes

All development gains were computed after fixing the proposals. The original plan and weights are in [audit](audit/). During cohort construction, pandas returned an immutable view. A one-line [copy fix](audit/pandas.patch) enabled the exclusion mask to be updated. Only the cohort implementation hash and its dependent plan checksum changed. There were no prediction, score, criterion or weight changes. The original and amended manifests are supplied. File hashes and write-once checks guard against accidental changes. They do not establish independent public preregistration.
