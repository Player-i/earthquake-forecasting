# Seven-day M5+ escalation after 48 hours

The [protocol](PROTOCOL.md) specifies a frozen replication, nine development rounds and a separate locked transfer study. This development release contains no new assessment outcomes. Keep future evaluations outside this tree. See [Pulse](../pulse/README.md) for the two parent algorithms. This is retrospective research with mixed catalog magnitude scales. Do not use it for public warnings.

### Forecast and verify

Use Linux, GCC with OpenMP, Python 3.13.5, NumPy 2.5.3, pandas 3.0.5, SciPy 1.18.1, scikit-learn 1.9.1 and PyArrow 22.0.0. The saved training features, parent predictions, site coefficients, choices and model code are included. Use a new external working directory. After extracting the development ZIP, run these commands from its root.

```sh
export QUAKE_ROOT="$PWD" QUAKE_WORKDIR="$(mktemp -d)"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
sha256sum --quiet -c SHA256-development.txt
python -B -m cascade.portable audit
python -B -m cascade.portable rebuild
python -B -m cascade.portable predict cascade/example/seeds.csv cascade/example/catalog.csv example-output.csv
```

The portable command uses a compact snapshot of aggregated inputs, earlier model outputs and labels for eligible pre-2017 cases. It verifies the snapshot and model hashes and uses the locked search and prediction functions. Rebuild recreates both forecast streams, the search path, the metrics and the weights and compares them to the release. The original upstream catalogs and training histories are excluded. The full audit, tests and full rebuild below require the prior development tables. With those in place, python -B -m cascade.portable compare checks every compact input against its original.

Use the exact example headers. Supply UTC epoch milliseconds, degrees, depth in km, a unique seed ID, and one of the 11 region names in [data.py](data.py) and [pulse/data.py](../pulse/data.py). Provide the same network's complete regional catalog of reports from M2.95 for at least 730 days before each seed through 48 hours afterward. Include the seed. Sort ties by the original provider ID. The examples contain invented observations to check execution only. Confirm upstream that seed disks and study windows meet the protocol and that coverage is sufficient. The CLI scores specified eligible seeds. It does not select a cohort. Use the replay code for the full screening procedure.

The probabilities base5, chain5 and candidate5 refer to the same interval [t0,t1) and in-disk target ≥4.95. Base uses the original calibrated full ETAS specification. Chain uses the same data plus the four triggering-chain descriptors from Pulse f07. Candidate is a weighted recalibration of these forecasts. Reports in the gap between cat_end and t0 do not enter the history or target. This design measures an escalation after an observed subthreshold history. It cannot rule out activity in that gap or missed events elsewhere.

### Development and selection

Frozen coefficients in [frozen.json](../results/cascade/dev/frozen.json) reproduce the earlier Pulse fits. There are 13,801 original training rows and 8,383 eligible M5 rows with prior predictions in 2012–16. We use 28-day embargoes. The 2013–15 fitting portion has 4,587 cases and 36 crossings. The 2016 diagnostic has 2,046 cases and 14 crossings. These years have featured in earlier experiments. The two streams cover the same cases and must never be counted twice.

Each contributor received the [blind contract](AGENT.md). The models use historical measurements and train-only labels. They test local magnitude tails (01), secondary triggering (02), partially pooled M4 and conditional M5 calibration (03), decay residuals (04), threshold transitions (05), shifts in detection (06), clustering (07), energy and order (08) and surrounding activity (09). Each model's contribution includes a fixed 50% share of base. The final effective weights are roughly 63.22% base, 36.58% clipped proposal 03 and 0.21% clipped proposal 01, subject to rounding. The standalone chain weight is zero. The CLI refits the selected proposal functions on fixed pre-2017 prediction rows. No evaluation label or test batch statistic enters those fits.

The [path](../results/cascade/dev/path.csv) includes the two reference vertices and all nine additions. [Metrics](../results/cascade/dev/metrics.csv) are unpenalized. The development objective penalizes deviation from base. Its numerical gap bounds further improvement only within this bank of fixed predictions and weights. The cross-network diagnostic excludes target networks separately at each regression layer. Local ETAS still uses local history, and opposite-side training inputs may inherit earlier information from the target side via parent fits. Treat this as a sensitivity check. It cannot measure fully unseen geography.

For a full reconstruction, first rebuild the missing pre-2017 tables described in [Pulse](../pulse/README.md) and its prerequisites. Run python -B -m cascade.search audit and python -B -m pytest -q -p no:cacheprovider cascade. To reproduce selection in a disposable copy with those tables, move results/cascade/dev to a separate reference directory. Recreate the dev directory with just Peru.json, frozen.json, replication_sources.json and transfer_sources.json from that reference. Run python -B -m cascade.search with arguments plan, forward, select and audit in that order. Compare the resulting CSVs, weights and checksums against the reference. A different numeric platform can change the final digits. The earlier [Pulse development instructions](../pulse/README.md) describe rebuilding upstream data. To reproduce Peru's shared temporal calibration run python -B -m cascade.data peru with its training file and those upstream catalogs in place. Run python -B -m cascade.frozen to re-extract the parent coefficients in a fresh build.

### Source reconstruction in a separate assessment workspace

Copy each acquire.py into the corresponding external folder below and run it there. Always check output against the supplied digests. No raw catalogs are redistributed.

| Source and attribution | Directory relative to QUAKE_WORKDIR |
|---|---|
| [EMSC/CSEM through TheShelterApp](sources/emsc/SOURCES.md) | extend/emsc |
| [Instituto Geofísico del Perú](sources/peru/README.md) | extend/other/peru |
| [CSN, Universidad de Chile](sources/chile/README.md) | extend/other/chile |
| [SSN Mexico](sources/mexico/README.md) | extend/mexico |

Earlier EMSC reports for context are in limits/archive/emsc/test.parquet, rebuilt with the Pulse instructions. Rebuild regional/mx/test.parquet with [the previous Mexico processor](../regional/sources/mx/prepare.py). Those reports supply trailing predictors. The original predictions and outcome receipts in the separate evaluation package record hashes for local intermediates. See its README for the exact replay commands. Never use any part of the assessment package for further selection.
