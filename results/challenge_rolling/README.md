# Updating ETAS fits narrows the gap in Southern California

At M3.0, V5.10's likelihood per report exceeded the strongest alternative
in this comparison by **25.14% for 2020–25** and **10.48% for January
through November 2026**. Updating the ETAS fits with more recent reports
reduced both margins considerably.

| Period | Reports | Against the best of the original eight | Against the best of all fourteen entries | Strongest new competitor |
|---|---:|---:|---:|---|
| 2020–25 | 1,050 | 1.3323× | 1.2514× | Refitted adaptive ETAS, ongoing count updates |
| Jan–Nov 2026 | 169 | 1.2442× | 1.1048× | Refitted adaptive ETAS, ongoing count updates |
| Nov 2026 | 32 | 1.2843× | 1.1877× | Refitted adaptive ETAS, raw |

These ratios are exp(total log-score difference / number of reports).
A value above one favors V5.10. November is part of the eleven-month
window. For 2020–25, the 95% paired bootstrap range against the best
competitor was 1.182–1.316× for 30-day groups and 1.183–1.320× for 180-day
groups. Each of 2,000 draws with seed 1 reselects the best fixed rival
over the resampled period. The ranges describe time variation conditional
on the fits, catalog and integration draws. No intervals are assigned to
the short windows.

## What changed

The [frozen protocol](../../challenge_rolling/PROTOCOL.md) keeps the
[original six ETAS and two Deep-STPP forecasts](../forecast_external/deep/README.md)
and adds two ETAS models, each scored three ways. These entries share
models, data and sometimes scores. For instance, the two count update
variants coincide until the 2026 refit.

| V5.10 / new rival | 2020–25 | Jan–Nov 2026 | Nov 2026 |
|---|---:|---:|---:|
| Regional ETAS | 1.630× | 1.401× | 1.295× |
| Regional, ongoing updates | 1.571× | 1.421× | 1.376× |
| Regional, reset in 2026 | 1.571× | 1.403× | 1.306× |
| Adaptive ETAS | 1.309× | 1.109× | 1.188× |
| Adaptive, ongoing updates | 1.251× | 1.105× | 1.251× |
| Adaptive, reset in 2026 | 1.251× | 1.106× | 1.200× |

The original fitted ETAS parameters use pre-2014 events. Here both
ETAS models were refitted from scratch in two expanding windows. Each fit
includes 1,272 auxiliary reports starting in 1981. The first fit uses
13,217 target reports from 1985 through 2019. The second uses 14,267
through 2025. Adaptive smoothing uses the existing five-neighbor bandwidth
and 0.05 km floor. Both models update their event histories within each
assessment window. Every block includes the regional exposure charge,
including the two-day 2025 tail without events. For count updates, each
block starts with (200 + preceding count) / (200 + preceding unscaled
exposure), clipped to [0.6, 1.5]. The reset variant discards pre-2026
counts and exposures at the second fit.

This is a retrospective stress test. Prior outcomes were known when
the additional comparison was specified. Revised reports enter at
origin time, including changes to 2025 reports recorded in January
2026. The new ETAS fits have access to more recent training examples
than V5.10. All models use the same evaluation reports, clipped 0.001°
cells, 86 observation windows and temporal endpoints. Results concern
this specific Southern California task. They do not establish real-time
performance or worldwide superiority.

## Independent numerical checks

An additional [audit](audit.json) checks the original pre-2014 regional
and adaptive ETAS fits and the V5.10 history features.

* For the first event of each of the 84 nonempty blocks, the audit
  removed its own and all later records from the prepared source arrays.
  All 137 features matched the full-catalog computation exactly. Removing
  all reports at or after each block end also reproduced every coordinate
  and weight of the 6,256 calibration controls across both seeds in the
  85 blocks feeding subsequent updates. This tests dependence on the
  prepared history. It cannot detect retrospective catalog revisions.
* The ETAS score uses great-circle distances, while the usual integration
  approximates spatial offsets in a local plane. A second calculation
  sampled the planar kernel radii, mapped bearings onto the sphere, applied
  the spherical area factor sin(r/R)/(r/R) and rejected points beyond the
  regional boundary or the maximum geodesic distance. For each original
  ETAS fit and each of the three windows, 1,048,576 draws gave absolute
  exposure differences below 0.00018 expected reports per observed
  report. These differences include sampling error. This check isolates
  the unscaled ETAS exposure. The learned multiplier has its own
  [integration uncertainty](../forecast_external/transfer/README.md).

## Reproduce

Run from the repository root. The saved tables can be checked offline
with Python, NumPy, pandas and SciPy. The tests also need pytest.

```bash
python -m challenge_rolling.report
python -m pytest -q challenge_rolling
```

For fresh fits, use the [project environment and pinned EarthquakeNPP
checkout](../v5.4/REPRODUCE.md#earthquakenpp). The commands fetch and verify
the frozen SCEDC annual snapshots when absent. The report reads the
previous score tables solely for pairing and comparison.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
out=$(mktemp -d)
python -m challenge_rolling.run --archive "$out/annual" --output "$out/rolling"
python -m challenge_rolling.report --folder "$out/rolling"
python -m challenge_rolling.audit --archive "$out/annual" --output "$out/audit.json"
```

Compare the new [block scores](blocks.csv), [paired summary](summary.csv)
and [fit details](manifest.json) allowing for differences in floating-point
arithmetic across compilers and processors. The [Southern California
Earthquake Data Center](https://doi.org/10.7909/C3WD3xH1) and [Southern
California Seismic Network](https://doi.org/10.7914/SN/CI) provide the
annual catalogs.
