# V5.20 · The count correction missed the busier winter

[Before scoring](https://github.com/Player-i/earthquake-forecasting/commit/0cd27dcf0e8c2b33b1a1ae7c0326b3d6dadee7f9)
we locked two five-week gaps in earlier Southern California
weekly tests. The unchanged V5.10 correction **failed to replicate**.
The comparison holds time and location fixed and changes only the
weekly scale of the learned rate. Gains are geometric joint likelihood
ratios per rounded M≥3 report. Higher than one favors V5.10.

| Sunday issue range | Observed | Expected V5.10 / fixed 0.95 | Δ nats | Gain (paired 95%) |
|---|---:|---:|---:|---:|
| Dec 29, 2024 – Jan 26, 2025 | 7 | 9.68 / 10.95 | +0.406 | 1.060 (0.973–1.720) |
| Dec 28, 2025 – Jan 25, 2026 | 26 | 10.01 / 11.56 | −2.203 | 0.919 (0.892–1.077) |
| Both | 33 | 19.69 / 22.50 | −1.797 | 0.947 (0.911–1.098) |

The correction reduced expected counts in every week. It helped during the
quieter winter but worsened underprediction during the busier one. The
January 18, 2026 issue alone had 15 reports against 1.99 expected by
V5.10. Omitting that week gives 1.0034×. All leave-one-out ratios
span 0.9392–1.0034. The exact enumeration covers 15,625 paired resamples,
with no empty combined draws. Two of 125 first-winter draws were empty
and excluded only from ratios. Five weeks per winter and clustered
reports make these intervals descriptive.

The second calibration gave 0.9383× and the separate assessment 0.9507×
against their respective 0.95 controls. Against unscaled the primary gave
0.9325×. With the earlier cutoff it gave 0.9457× vs 0.95. Using one
additional day of archive history gave 1.0172× (0.9811–1.0337) for V5.10.
Against refitted adaptive online ETAS at the same late cutoff V5.10
gave 0.9090× (0.6130–1.8689). Against the best of eight ETAS entries,
refitted adaptive without online scaling, it gave 0.8586× (0.5595–1.7163).
The competitor was reselected within each resample.

## Verification and limits

[Weekly ledger](weeks.csv) · [All 27 comparisons](summary.csv) ·
[Release trees](../../forecast_v520/manifest.csv)

Both rebuilt training summaries and feedback states matched the archived
runs exactly. The two histories per issue were fixed before label scoring.
Both years came from one tree after New Year. All 56 year files passed.
Publication is approximated by Git time. The most recent archive was
almost a day old at each deadline. Labels use week end +28 days.
The integrated score includes quiet weeks. An independent Poisson
calculation verified all 15 count comparisons and bounds from the same
forecast ledger. This is internal retrospective replication. Other
nonweekly research overlaps these dates. No prospective rank follows.

## Reproduce

Use Python 3.13.5, GCC and repository requirements from the project root.
For offline verification run the last three commands using results/v5.20
as the folder. Training here used one shared vintage fit and two independent
annual updates, held locally between fitting and scoring.

~~~bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
out=$(mktemp -d)
git clone --no-checkout https://github.com/SCEDC/SCEDC-catalogs.git "$out/git"
python -m forecast_v520.releases "$out/git" "$out/input"
python -m forecast_v520.run "$out/input" "$out/scores"
python -m forecast_v520.report --folder "$out/scores" --write
python -m forecast_v520.report --folder "$out/scores"
python forecast_v520/independent.py --folder "$out/scores"
python -m pytest -q forecast_v517 forecast_v518 forecast_v519 forecast_v520
~~~

Sources follow [V5.14](../v5.14/README.md) and [V5.15](../v5.15/README.md).
[SCEDC](https://doi.org/10.7909/C3WD3xH1) · [SCSN](https://doi.org/10.7914/SN/CI).
