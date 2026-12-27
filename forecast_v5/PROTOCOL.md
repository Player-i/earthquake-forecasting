# V5.1 California catalog experiment

This is a retrospective development study. We have already seen all seven v3 test results and the audit. The fixed comparison below measures whether a specific extension is worth a future test. It cannot establish a prospective win, a world ranking or a physical ceiling. The 57-zone M6+ study uses different data, a different reference and a one-hour delay. No global claims follow from this experiment.

## Question and decisions

Does the fine-scale spatial distribution of earlier events and their recent timing improve v3? V5.1 adds distances to nearby past events, local shape and offset statistics, activity among those neighbors and short-lag regional features. Use only events strictly before the query time, including for ETAS rates at tied timestamps. Keep the v3 catalog and location features, its archived tree size, the archived weights of the corrected and uncorrected rates, and its train-plus-validation fit window. Use one fixed augmented model per task. No tuning, filtering catalogs or selecting an ensemble on these results.

* Primary comparison is gain per event against **adaptive ETAS**, using each archived validation choice for nearest neighbors and bandwidth floor. The first target is 1.5× on every task. The second is 2× on every task. Report counts above each threshold, the minimum and the unweighted median. A median of 1.5× would still fall short of consistency.
* Also compare v5.1 directly with the matched v3 fit and the benchmark regional ETAS. Report all seven paired gains and their uncertainty. Keep v3 as the reference model unless all seven v5.1 point estimates beat it and the primary target is met. Require future confirmation before promoting any model for real use.
* Use the seven original EarthquakeNPP splits at 26d18048e1ca8ff2b02c7016b993de48ed0760f5. Three tasks overlap in SCEDC. Keep the benchmark's distributed coordinates and simulated immediate reporting. Catalog revisions, duplicate-location preprocessing and historical validation choices limit interpretation.
* Reuse the v3 final-fit controls (seed 103, three draws per expected event) and the paired evaluation controls (seed 104, five draws per expected event). Both learned models use exactly the same target and control queries. Integrate the difference from the known base expected count in each block. Evaluate the full regional log likelihood including the expected count term.
* Bootstrap paired 30-day blocks with 2,000 resamples, seed 1. Repeat using six consecutive blocks per group, retaining the final partial group. Divide total score by total events in each resample before exponentiating. Report pointwise 95% intervals, not simultaneous coverage. The short-window tasks have few long blocks. Record numerical integration uncertainty separately.

## Versioning

The original publication is at 63226509df42a02b3ceda6a2115231a9efdeece6. Keep the original tables, frozen files and manifests unchanged. Commit the protocol and implementation before measuring the new scores. Save paired block totals, settings and source and input hashes with the result. Any model or evaluation change after seeing these scores needs a new experiment identifier and an explicit description of what was learned from the previous run.
