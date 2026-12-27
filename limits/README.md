# Transfer, quiet periods and first crossings

Use this release for historical research only. It combines a block calibration experiment on the seven EarthquakeNPP configurations with a separate weekly escalation experiment. The [design](PROTOCOL.md), [weekly proposal contract](AGENT.md) and [point process contract](POINT.md) describe the information and objective for each.

## Contents and frozen choices

- [Weekly search](../results/limits/dev/path.csv) starts with the ten-source frontier blend. For each additional candidate it re-optimizes all available weights. The [iteration log](../results/limits/dev/iterations.csv) also includes numerical trial steps. Only feasible endpoints are used in the path. The [selection file](../results/limits/dev/selection.json) stores the simplex and nominal weights before clipping. The forecast code applies the same vertex clipping as training.
- [Development diagnostics](../results/limits/dev/metrics.csv) include the 2016 check and the network split for the new layer. The parent and other components have seen some of those development periods. The correction's weights and development features are fixed before assessing later source periods. Neither diagnostic can estimate a completely independent error rate.
- [Point results](../results/limits/dev/point_scores.csv) and [block decisions](../results/limits/dev/point_path.csv) use only validation blocks from the earlier seven study. M3 and M4 use the actual threshold in this experiment. Expected counts here are integrated intensity along the observed history. A gain is the natural log score difference including empty-block exposure. Exponentiate the gain per target for the ratio shown. A missing ratio means zero targets. The configurations share events. Treat each row separately.
- The 35 new weekly measures characterize reporting and activity. The count near the lower magnitude cut, rounding, distribution tails and changes across windows can reflect either seismicity or detection. They cannot identify missed events by themselves. A target is measured in the source's own magnitude scale.
- For each transferred source pre-2017 ETAS parameters and the three nearest training populations are stored in its JSON file. The analog selection uses magnitudes, rounding and depth in the last two development years before the embargo. All ten-source methods use the same past observations. The upgraded ETAS control uses the same new features. This comparison does not isolate architecture alone.

## Development reproduction

Extract the development release alone. Set QUAKE_ROOT to that directory and QUAKE_WORKDIR to a separate data directory. Use Linux and the environment from [switch](../switch/README.md), including its earlier development instructions through switch.data.development(). Set all three thread variables below. Files in the original source archives stay outside the extracted project. Recovered EarthquakeNPP development inputs require the pinned partitioner in [seven](../seven/README.md). The commands below use the supplied frozen development outputs. To reproduce the original seven base fits independently, use the seven/run.sh develop command in a separate working copy following that study's guide.

```sh
export QUAKE_ROOT="$PWD"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
sha256sum --quiet -c SHA256-development.txt
python -B -m seven.partition development
python -B -m limits.point
python -B -c 'from limits.data import development; development()'
python -B -m limits.audit
python -B -m limits.check_opt
python -B -m pytest -q -p no:cacheprovider limits switch ranking frontier adaptive regional escalation seven
python -B -m limits.predict limits/example/seeds.csv limits/example/catalog.csv demo.csv
```

Data acquisition and earlier prerequisites may require internet access. The development archive excludes the large availability, evidence and dynamic tables rebuilt from source. Recalculation checks hashes against the study machine and will reject changes. For new fitting, use a clean separate working copy with an empty results/limits/dev directory. Recreate development inputs and local source fits as below. Then run limits.point, limits.search proposals, limits.search plan, limits.search select, limits.audit and limits.check_opt via python -B -m. The final check recomputes all 11 endpoints and performs finite differences of the objective. The assessment release is unnecessary for model fitting. Do not use assessment metrics for subsequent selection.

## Issue-time interface

The example files are synthetic. For each seed supply a unique ID, UTC epoch milliseconds, magnitude, depth in km, latitude, longitude and exact region code from the protocol. Supply every regional M≥2.95 report for the preceding 730 days and the first 48 hours, with times in UTC milliseconds. Issue-time revisions must be available by the cutoff. The interface filters histories, verifies disk containment and requires at least one observed aftershock. Screen eligibility, chronology, separation and catalog quality upstream. Columns p4, p5 and p6 give probabilities of at least one qualifying report during [t0, t1). A true below flag indicates a first crossing forecast. The matched ETAS probabilities are etas4–6. The frontier and previous triggering controls use prior and trigger respectively. No assessment labels are needed.

## Local calibration and historical replay

Use a separate research copy for acquisition. Record archives are immutable snapshots. Some providers have since revised their catalogs. See [INPRES](sources/latin/README.md), [AusPass](sources/other/README.md) and [monthly sources](sources/archive/README.md) for attribution and limitations. Local calibration consumes the earlier split and records both digests. The later split is used only for evaluation. Four local ETAS fits reached the branching parameter ceiling of 0.99. Australia and northern California have few training sequences.

```sh
d="$QUAKE_WORKDIR/limits"
for region in latin other archive; do
    mkdir -p "$d/$region"
    cp limits/sources/"$region"/acquire.py "$d/$region/"
done
python -B "$d/latin/acquire.py" --release both
python -B "$d/other/acquire.py"
python -B "$d/archive/acquire.py"
python -B -c 'from limits.data import local; local()'
```

To reconstruct the scored run after checking the frozen selection, copy only results/limits/evaluation/overlap_geometry.csv from the evaluation release into that path in a clean replay copy. Keep all other evaluation outputs outside the copy. Run the following commands in order.

```sh
set -e
python -B -m limits.evaluate forecast
python -B -m limits.evaluate replay
python -B -m limits.evaluate outcomes
for name in score project rank quotas secondary calibration audit; do
    python -B -m limits."$name"
done
```

Replaying previously viewed results cannot provide new independent confirmation. For a faster audit without catalogs, use the score-only instructions in the evaluation package.
