# V5.98 — Source-authenticated native mask repair, fixed NZ static-mixture test

V5.96 remains a failed, unscored source gate. V5.97 completed the distinct
geometry-only diagnostic, without interpreting rate columns, calibration or
assessment targets. V5.96 did parse PPE forecast rates in its failed
validation; these are pre-2026 source predictions, not assessment outcomes.
This narrow successor repeats the identical frozen V5.96 hypothesis,
forecast, calibration cohort, assessment, positivity constraints,
observational cross-check, integrated likelihood, paired uncertainty,
ablations and advancement thresholds. It replaces only the generic mask
requirement with the source authors' documented exact native shared mask.
No assessment targets have been fetched or examined. There is no tuning,
selection by achieved likelihood, post hoc target exclusion, intersection,
or spatial interpolation.

The 2024 pinned publication script `scripts/plot_fig_4to6.py` in commit
`a740d3c1c12a9692a0f44fbdb4cb47091053a5ec` (same source files), lines174–181,
uses `PPE_f.region` for both PPE and SUP, with M≥4.95 and depth <40 km. It is
source-author evidence that the actual released PPE native region is the
proper evaluation support for this transfer, rather than a generic later
pyCSEP test grid. V5.97 proves both forecast tables contain exactly the
same 6,344 full active spatial reporting cells, no inactive cells, 260,104
exact matched space–magnitude bins, and terminal upper edge 10.05 (semantic
open M≥8.95). Each contains the entire 6,343-cell generic canonical mask
plus one common extra native cell (no missing canonical cells). The exact
native mask is primary; both calibration and assessment use it identically.
The one-cell discrepancy remains fully disclosed; no geographic rows or
forecast weights enter Git. This is not scoring on the canonical NZ grid.

The geometry-only aggregate `results/v5.97/geometry.json` is pinned SHA256
`263cf5a5502b3d6a485b6412081d9270a804f6d0d4c66cc3823329f2b4dcbabf`.
Native mask fingerprint
`7a5e502650e0e761db6c93238ab9e514471d4db0df6a2910f7e8c41f49e423f2` and
canonical mask fingerprint
`8b719ff43f08476d8ac6b693bd01887669a8252d3a2e7f39e6c263f7c379d779`.
Use exactly the original V5.96 source hash-only ledger
`results/v5.96/acquisition.json` SHA256
`cb65f05375a3c7510578bff19de5c58b50f95ccb75f3d95466b825ef4324ffe9`.
Recheck V5.97 diagnostic and exact source hashes from cache; require native
all-cell, active-cell, all-bin, active-bin sets and terminal edge agreement
and frozen geometry fingerprints and discrepancy; fail closed otherwise.
Only after this protocol commit may V5.98 interpret source rates or
calibration. The original acquisition objects remain immutable. Lock
forecast fingerprint before requesting original V5.96 target cohort,
and lock independently encoded raw digest receipts before target parse.

See `forecast_v596/PROTOCOL.md` for scoring and source contracts, unchanged:
2014-01-01–2022-01-01 UTC calibration and 2026-07-01–2026-11-01 UTC
assessment (both end-exclusive), 123 days, M≥4.95, [0,40) km depth, 41
magnitude bins, 0.1° native half-open location cells. Same fixed daily
calibrated expected count and probability-normalized native PPE and SUP
baselines, fixed 50/50 mixture. No coefficient search, no government
issuance claim, no real-time warnings. Mature final verification, not
historical input revision archive. Joint integrated daily bin Poisson log
score vs BOTH components; count and quiet identical by design, spatial
and conditional magnitude decomposition. 18 paired weekly blocks, 10,000
bootstrap draws seed 596, leave-one-week-out. Advance only when both
comparisons have per-report gain and 95% lower bound >1 and positive active
delta; report both 1.30 gates. No tuning on this panel after score. A
failure on support, rate validity/positivity, calibration, verified target
identity or any independent score check is not evidence of a numeric gain.

Reproduce, in gate order, after committing protocol and implementation:
```
python -m unittest forecast_v598.test_prepare
python -m forecast_v598.run prepare /tmp/v596-source-cache results/v5.96/acquisition.json /tmp/v598-forecast.json
# commit exact aggregate forecast gate as results/v5.98/forecast.json
python -m forecast_v596.targets /tmp/v596-source-cache results/v5.96/acquisition.json results/v5.98/forecast.json /tmp/v598-targets.json
# commit exact hash-only target receipt ledger as results/v5.98/targets.json
python -m forecast_v598.run score /tmp/v596-source-cache results/v5.96/acquisition.json /tmp/v598-score.json --forecast-ledger results/v5.98/forecast.json --target-ledger results/v5.98/targets.json
```

For independent arithmetic replay (the same frozen input/identity gates,
separate Decimal arithmetic and paired draws), after primary score:
```
python -m forecast_v598.verify /tmp/v596-source-cache results/v5.96/acquisition.json results/v5.98/forecast.json results/v5.98/targets.json /tmp/v598-score.json
```
