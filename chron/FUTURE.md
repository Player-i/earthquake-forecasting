# Evaluate the frozen mixture on a new cohort

Two workflows are available. Use the calendar workflow for forecasts made before the week starts. The separate offline replay below permits late forecasts and reports their timing. Both use the same [fixed weights](../results/chron/weights.json), source schemas and verification criteria.

## Calendar and timestamp checks

Use the data, trusted local checkpoints and CSV column definitions described below. Select one complete future period before inspecting outcomes. The earliest start allowed by this workflow is April 1, 2027 UTC, after the existing V5.25 reservation. Allow for adjacent weeks and independently screen for overlap with other reserved studies. The first release must be publicly indexed after the plan is fixed. Times are integer UTC epoch milliseconds and the period is defined by start_ms ≤ weekly start < end_ms.

```sh
mkdir forecasts
python -m chron.prospective begin "$START_MS" "$END_MS" plan.json
```

Preserve the printed digest as PLAN_SHA, the plan itself and independent dated evidence of the plan **before** the first eligible release. Include all eligible first releases. Keep a separate, complete inventory of active and inactive mainshocks. For each active release, as soon as it is publicly indexed, use one row each of the issues and releases schemas. The command rejects forecasts completed at or after the start. Each output file is named after the issue ID.

```sh
python -m chron.prospective issue plan.json "$PLAN_SHA" "$DATA" one_issue.csv one_release.csv forecasts
```

Obtain an independent timestamp on each printed forecast digest **before** that week starts. Preserve the original evidence. Supply a receipts.csv with header `id,sha256,attested_ms` and one row per active forecast. Keep only these forecasts in the forecasts directory. If a launch was missed, report the gap. Do not backfill it as a prospective forecast or silently remove the case.

Close once the entire calendar plus 35 days has elapsed. Use a separately verified inventory of every eligible first release, including inactive issues, and the complete matched control and label files. Keep outcome data inaccessible for tuning. Make a single assessment without extending the calendar in response to the result.

```sh
python -m chron.prospective close plan.json "$PLAN_SHA" "$DATA" issues.csv releases.csv forecasts receipts.csv controls.csv labels.csv report.json
```

The command first replays predictions with the pinned model and supplied inventory. It checks calendar eligibility, cross-release aliases, model and forecast digests, timings and one-to-one coverage of the active inventory. It then scores the recorded pre-start probabilities. The primary result is the ratio for the fixed correction versus issued USGS over every active forecast. Report the estimate and uncertainty even if unfavorable. A point estimate of 1.50 by itself is insufficient evidence for a reproducible 50% advantage.

**Independent evidence is still required.** The software checks consistency of supplied receipts and inventories. It cannot prove their authenticity, that the local clock was accurate, that a missing case was not omitted from all supplied records or that the plan was publicly fixed in advance. Retain raw products, all timestamps, a complete screening log and the original independent attestations for review. The calendar workflow was tested with simulated issues, including a run with actual trained checkpoints. No live study has been registered.

## Offline replay of the frozen mixture

Use the [chronological protocol](PROTOCOL.md) and the exact CSV headers,
source checks and attestations in [the external panel guide](../m4binary/EXTERNAL.md).
Choose a complete new cohort before inspecting USGS probabilities or outcomes.
Use the earliest verified qualifying US release per mainshock. Include inactive
issues and negative weeks. Keep reserved studies and both autumn cases separate.

### Register

Set `DATA` to the pinned V5.23 `files/data` directory containing
`versions_qc.csv.gz`. Follow the [SCEDC setup](../oaf/README.md) for
`QUAKE_WORKDIR` and the trusted local refits. Registration requires
`model_3_30.pkl` and `model_4_30.pkl` under
`$QUAKE_WORKDIR/stockman/queries/`. Use only checkpoints you generated
locally. Pickle loading can execute code. Recorded hashes document which
files were used and cannot establish trust.

From the repository root, use a new output path for each command.

```sh
python -m chron.future register "$DATA" issues.csv releases.csv frozen.json --workers 1
```

The historical eligibility bound is 1792854000000 epoch milliseconds. It predates the November 2026 historical catalog extract. For prospective work the actual model freeze and the training data must also precede the release.
Registration rejects alias reuse and overlap with historical cells using
the existing panel checks. Independently screen for other reservations,
previous batches and aliases missing from those records. For each active
issue (`n3 >= 1`), the command computes SCEDC30 and all 30 proposals,
then applies the fixed [weights](../results/chron/weights.json).
Inactive rows remain registered without predictions.

Save the printed SHA-256 separately as `SHA256` before opening either
verification file. Preserve independent evidence of timing for a prospective
claim. The local clock and digest alone cannot establish one.

### Score

Wait until every week has ended and another 28 days have elapsed.
Supply the issued one-week USGS probabilities and independently verified
ComCat labels for every registered row, including inactive issues. Use
the original circle, depth limits and half-open week, exclude mainshock
aliases and use raw magnitude at least 3.95. Never code missing data as zero.

```sh
python -m chron.future score frozen.json "$SHA256" controls.csv labels.csv report.json
```

The primary result is `chron.gain`, the geometric mean probability ratio
against issued USGS for the observed M4+ outcomes across all active weeks.
The goal is 1.50. SCEDC30 is the starting forecast. Paired bootstrap
intervals group overlapping cells and are unavailable for one group.
`ceiling` assumes perfect information and `oracle_bound` chooses the best
available component after each outcome. Both use information unavailable
at issuance. No command tunes weights, promotes a model, collects
data or schedules another run.
