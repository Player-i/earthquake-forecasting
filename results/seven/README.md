# Does the V3 correction still improve ETAS under equal data access?

**Yes in ComCat and SCEDC. The evidence is mixed on the three high-resolution catalogs.** On the common M3+ task V3 beat target-calibrated ETAS on the point estimate in five of seven official configurations. The primary 95% interval excluded equality in favor of V3 in four. These represent ComCat and three history cutoffs applied to the same SCEDC targets. No independent seven-region claim follows.

[Three-page report](EarthquakeNPP-seven-review.pdf) · [Results by configuration](summary.csv) · [Test scores](evaluation/scores.csv) · [Test contrasts](evaluation/comparisons.csv) · [Protocol](../../seven/PROTOCOL.md) · [Reproduction and credits](../../seven/README.md)

## Primary M3+ result

Both ETAS and the fixed V3 correction had the same strictly prior earthquakes available at every prediction time. Histories specify the minimum reported magnitude supplied to both. Higher ratios favor V3. The ratio is the exponential of the difference in full joint log likelihood divided by the number of common targets, including a penalty for forecast counts throughout quiet time. It does not estimate the probability of predicting an individual earthquake correctly.

| EarthquakeNPP setting | History | Targets | V3 / standard | V3 / recalibrated | Paired 95% interval vs recalibrated |
|---|---:|---:|---:|---:|---:|
| ComCat | M2.5+ | 7,850 | 1.415× | 1.363× | 1.294–1.417 |
| SCEDC | M3+ | 2,063 | 1.274× | 1.264× | 1.165–1.575 |
| SCEDC | M2.5+ | 2,063 | 1.470× | 1.393× | 1.334–1.588 |
| SCEDC | M2+ | 2,063 | 1.834× | 1.571× | 1.447–1.631 |
| WHITE | M0.6+ | 134 | 1.164× | 0.949× | 0.812–1.090 |
| QTM San Jacinto | M1+ | 45 | 0.917× | 0.825× | 0.609–1.012 |
| QTM Salton Sea | M1+ | 63 | 1.409× | 1.253× | 0.656–1.757 |

The reference with target-specific calibration is the primary comparison. Standard ETAS uses a fitted frequency to convert the history rate into the target rate. V3 beat that standard reference on six point estimates. Recalibrating ETAS reverses the WHITE point estimate. Earlier seven-catalog results concerned every event at each catalog's native cutoff. The common M3+ target answers a different question.

### Smaller events explain a substantial share

As a diagnostic, hold V3 fixed and restrict ETAS to M3+ reports, then give ETAS the full history and refit. The original apparent ratio in SCEDC with M2+ history fell from 2.384× to 1.571×. Matching the inputs closed 48.0% of the initial log-score gap. In ComCat it closed 49.4%. In WHITE and QTM San Jacinto the direction reversed. The diagnostic percentage equals the gain in ETAS log likelihood divided by the original unequal-input log-likelihood difference. Values greater than 100% indicate a reversal. The unequal comparisons are never counted as wins.

Both models benefit from smaller earthquakes in all six settings with a history below M3. In SCEDC, V3 with M2+ history achieved 1.886× its own M3-history likelihood per target. Recalibrated ETAS improved by a factor of 1.518×. Both methods used the same targets in each comparison. The adjusted SCEDC result agrees with the earlier locked starting-model result.

### Sensitivity and calibration

The ComCat and three SCEDC ratios stay above one under either numerical integration stream, six-block intervals and removal of the most favorable six consecutive blocks. The San Jacinto interval extends to 1.012 with two-block draws but only 0.970 with six-block draws. At Salton Sea the M3+ ratio falls to 0.784 when the most favorable six blocks are removed. V3 integrated to 112.0 expected M3+ events there, compared with 65.7 under recalibrated ETAS and 63 observed. A likelihood gain alone does not establish good count calibration.

## Secondary M4+ extension

| Setting | History | Targets | V3 / recalibrated ETAS | Paired 95% interval |
|---|---:|---:|---:|---:|
| ComCat | M2.5+ | 823 | 1.317× | 1.209–1.403 |
| SCEDC | M3+ | 195 | 1.331× | 1.056–1.438 |
| SCEDC | M2.5+ | 195 | 1.364× | 1.063–1.501 |
| SCEDC | M2+ | 195 | 1.197× | 1.091–1.775 |
| WHITE | M0.6+ | 11 | 0.554× | 0.133–1.292 |
| QTM San Jacinto | M1+ | 3 | 1.306× | 0.062–12.887 |
| QTM Salton Sea | M1+ | 3 | 0.079× | Withheld |

The M4+ evidence is strongest in ComCat and SCEDC. Each QTM region had just three targets. For Salton Sea, fewer than 95% of resamples contained any M4+ targets and V3 predicted 14.1 events against three observed. The numerical integration streams gave ratios of 0.048 and 0.131. These sparse estimates should not be used to select future model changes.

## Separation and audit

The 22 distinct ETAS fits cover 11 histories and two fit periods. Each of 44 V3 corrections used the same fixed recipe. No search was run. Earlier time windows were used for training and validation. The final fits used the combined train and validation periods only. A checksum lock covered all fits, training prefixes, scoring code and validation outputs before the test tables were materialized. The lock digest is `98d121bdf58a11dbf240a111b07b864cefc1b6fa0c657594b28f691387a48382`. Local hashes provide integrity checks, not a third-party timestamp.

The independent arithmetic audit reconstructed 78 scores and 88 contrasts in each stage, including paired intervals, all quiet blocks, and both integration streams. A second [source audit](evaluation/source_check/split_summary.csv) checked dates, IDs and membership against the pinned upstream release. Correcting the duplicate-location jitter changed polygon membership for eight distinct development reports and two sub-M3 reports during testing. Both QTM test histories gained one small earthquake. No M3+ or M4+ target IDs changed in validation or test. See [membership changes](evaluation/source_check/polygon_changes.csv). To replay that check after a full rerun with source files present, use `python results/seven/evaluation/source_check/check.py` from the project root with QUAKE_WORKDIR set.

The 95% intervals are pointwise block estimates, without multiplicity correction. The test periods have appeared in previous project work. The analysis assumes access to revised event reports at origin time. It cannot exclude all overfitting, establish prospective skill or quantify USGS weekly forecast performance. Preserve the fixed forecasts and reserve new, timestamped observations for future confirmation.
