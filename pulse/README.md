# Can the first 48 hours improve on upgraded ETAS?

This is the development release. Use the [protocol](PROTOCOL.md) for timing, eligibility, hypotheses and the stopping rule. Keep the separate assessment release away from model development. This is a retrospective research experiment using human-curated catalogs with mixed magnitude scales. It cannot support operational warnings.

### What changed

The matched reference calls limits.controls.fit with the full upgraded ETAS design. The previous learned blend has no role in the predictor. Added measurements come from the first 48 hours with coordinates relative to the seed in km. The benchmark already has counts, elementary geometry, timing, triggering change, reporting and activity measures. Each new group uses the same regularized calibration with extra columns. Different spatial transformations include the ring up to four seed radii. The old model only summarizes the ring up to three radii, from the same underlying regional catalog.

|Step|Measurement family|Source|
|---|---|---|
|1|Directional migration, expansion, continued motion|[f01](f01.py)|
|2|Rupture-scale recurrence and return to secondary patches|[f02](f02.py)|
|3|Burst spacing on an Omori clock|[f03](f03.py)|
|4|Near-rim loading and inward triggering|[f04](f04.py)|
|5|Peak size, top gap and record order given count|[f05](f05.py)|
|6|Depth consistency, migration and discretization|[f06](f06.py)|
|7|Possible immigrant events and multigeneration chains|[f07](f07.py)|
|8|Diffusion, migration front and late large events|[f08](f08.py)|
|9|Detection recovery and renewal across magnitude bands|[f09](f09.py)|
|10|Concentration and timing of moment release|[f10](f10.py)|
|11|Repeated activation of separated patches|[f11](f11.py)|
|12|Second burst resetting the Omori clock|[f12](f12.py)|
|13|All 44 additional measurements in a single joint fit|[model](model.py)|

[Agent instructions](AGENT.md) limited each contributor to synthetic checks. A physical name describes a statistical proxy. For example, no focal mechanisms are available to infer stress transfer. Most descriptors are sensitive to detection issues and sparse sequences. Ties are sorted in the provider's identifier order. See [feature code](features.py) for geodesic coordinates, units and cutoffs.

The [round log](../results/pulse/dev/path.csv) records every reoptimized weight vector. The iteration log includes provisional numerical iterates. [Selection](../results/pulse/dev/selection.json) identifies the highest-weight individual family and the locked mixture. The [metrics](../results/pulse/dev/metrics.csv) give the single-family results, joint model and blend for each threshold and stream. Positive reduction means lower loss than matched ETAS. The fit and check2016 streams have both been used in earlier development work. The year 2016 does not enter the weight choice in this experiment. Only the separate later assessment supports a transfer comparison. The network-exclusion check removes networks at the calibration layer, keeping the historical local temporal ETAS.

### Reproduce development

Use Linux with GCC, Python 3.13.5, NumPy 2.5.3, pandas 3.0.5, SciPy 1.18.1, scikit-learn 1.9.1 and PyArrow 22.0.0. Use separate project and work directories. The development package contains earlier code, pins, fitted parameters and development forecasts. Catalogs stay external. Follow the development prerequisites in [limits](../limits/README.md) and [switch](../switch/README.md) through the ten-source development rebuild. You can skip the seven-catalog point process and previous study evaluations. Earlier archive links describe separate releases. Set QUAKE_WORKDIR to the prepared raw-data workspace.

```sh
export QUAKE_ROOT="$PWD"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
sha256sum --quiet -c SHA256-development.txt
python -B -c 'from limits.data import development; development()'
python -B -m pulse.features
python -B -m pulse.search audit
python -B -m pulse.audit
python -B -m pytest -q -p no:cacheprovider pulse limits switch ranking frontier adaptive regional escalation seven
python -B -m pulse.predict pulse/example/seeds.csv pulse/example/catalog.csv demo.csv
```

Use the provided [synthetic file schemas](example). Supply the seed ID, UTC origin in milliseconds, magnitude, depth in km, latitude and longitude in degrees and exact area code. Include all reports M≥2.95 in the study rectangle from 730 days before the earliest seed through 48 hours after the last, with provider ID ordering for equal times. Check reporting quality and seed separation upstream. Each forecast filters by its own observation cutoff. Columns p4–6 are blend probabilities. etas4–6 refer to the upgraded ETAS, lead4–6 to the selected family, and joint4–6 to the full feature fit. Interpret each as a first crossing only when the corresponding below flag is true. Dates use UTC. The target is [t0, t1).

For a fresh fit create a separate project copy with an empty results/pulse/dev directory. Rebuild pulse.features and the local data below. Run pulse.search plan, pulse.forward, pulse.search select and pulse.search audit via python -B -m. The search verifies code hashes. Byte-identical output can depend on platform and library versions. Keep future scores out of this copy.

### Recreate site fits and the sealed assessment

The pre-2017 site fits and analog weights are included. The local ETAS fit can hit the 0.99 branching ceiling. Data are EMSC records from the [pinned monthly archive](../limits/sources/archive/README.md) at TheShelterApp/earthquakes-feed revision beeeb1a341911021d4ff465f280321864702bbc9. Use the provider-specific files before fusion. This experiment uses only EMSC. Raw sources and redistributed records are excluded. The previous study applied other rectangles to this archive. No prior evaluation labels are inputs.

```sh
d="$QUAKE_WORKDIR/limits/archive"
mkdir -p "$d"
cp limits/sources/archive/acquire.py "$d/"
(cd "$d" && python -B -c 'from acquire import main; main("emsc")')
python -B -m pulse.data
```

The acquisition script makes separate pre-2017 and later files. pulse.data reads only training rows. In an isolated assessment copy, put only results/pulse/evaluation/overlap_geometry.csv from the assessment release at that path. The geometry file is used solely to flag overlaps. After verifying the frozen model run the following.

```sh
set -e
python -B -m pulse.evaluate forecast
python -B -m pulse.evaluate replay
python -B -m pulse.evaluate outcomes
for name in score project rank quotas contrast audit; do
    python -B -m pulse."$name"
done
```

For faster verification without catalogs, see the assessment release. Those outcomes must not inform any future model scoring on these same sequences.

### Inspect the selected hypothesis

The largest standalone weight is f07. [Development coefficients](../results/pulse/dev/coefficients.csv) give the standardized, regularized slopes for the four ancestry measures when added to upgraded ETAS. The fit_before column identifies the forecast year or full for the final pre-2017 fit. The exponential is the odds multiplier per unit of the transformed standardized feature before nesting and analog mixing, holding the other regressors fixed. It is an association, subject to collinearity and selection bias. To reproduce this post-selection diagnostic, run the following from the development root.

```sh
PYTHONPATH=. python -B results/pulse/dev/inspect_fit.py
```

The inspection script captures the fixed training procedure's coefficients and checks that its chronological predictions match the saved development streams. It has no role in selection.
