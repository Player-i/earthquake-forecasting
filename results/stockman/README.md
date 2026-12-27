# What survives a matched ETAS comparison?

**Keep the starting V3 correction for M3+ forecasting with M2+ history.**
On 2,063 Southern California targets in 2014–2019, its likelihood per
target was **1.571×** that of target-recalibrated ETAS with the same
history. The 30-round model scored **1.549×** against that reference.
The correction's advantage persisted on later data. The extra tuning
did not reliably improve it.

## What smaller earthquakes explain

For the same 2,063 M3+ reports, hold the learner's inputs at M2+ and
change the ETAS input cutoff. The first comparison in each row deliberately
gives ETAS less history. The second gives both models M2+ history.

| Learner | ETAS reference | ETAS sees M3+ | ETAS sees M2+ | Original log gap closed |
|---|---|---:|---:|---:|
| Starting V3 | Standard | 2.402× | 1.834× | 30.8% |
| Starting V3 | Recalibrated | 2.384× | **1.571×** | **48.0%** |
| After 30 rounds | Standard | 2.369× | 1.809× | 31.3% |
| After 30 rounds | Recalibrated | 2.351× | 1.549× | 48.8% |

The fraction closed is the improvement in ETAS log score divided by
the original unmatched log-score gap. Lowering the cutoff includes
refitting both the underlying ETAS parameters and the target calibration.
These percentages describe the change under those procedures.

With both sides using only M3+ reports, the starting model still scored
**1.264×** recalibrated ETAS. With both using M2+ history, its gain of
0.452 nats per target comprised 0.254 for timing and 0.197 for location,
rounded separately. The paired 95% interval on the joint ratio was
**1.447–1.631×**. Its lower endpoint was 1.414× with longer blocks.
Omitting any six consecutive 30-day blocks left at least 1.480×.

## Five tests on the official SCEDC calendar

EarthquakeNPP's SCEDC time split uses 1981–84 for history, 1985–2004
for training, 2005–13 for validation and 2014–19 for testing. The M4+
tasks use that calendar as an extension. The 195 M4+ targets are a subset
of the 2,063 M3+ targets. All histories and targets use inclusive reported
magnitudes after rounding. Each row uses identical prior observations
for the competing models.

| Target | History | Start / standard ETAS | Final / standard ETAS | Start / recalibrated ETAS | Final / recalibrated ETAS (95%) | Final / start (95%) |
|---|---|---:|---:|---:|---:|---:|
| M3+ | M3+ | 1.274 | 1.381 | 1.264 | 1.371 (1.317–1.544) | 1.084 (0.966–1.133) |
| M3+ | M2.5+ | 1.470 | 1.547 | 1.393 | 1.465 (1.435–1.567) | 1.052 (0.969–1.083) |
| M3+ | M2+ | 1.834 | 1.809 | 1.571 | 1.549 (1.446–1.611) | 0.986 (0.977–1.010) |
| M4+ | M3+ | 1.483 | 1.583 | 1.331 | 1.421 (1.146–1.502) | 1.067 (0.961–1.165) |
| M4+ | M2+ | 1.863 | 2.359 | 1.197 | 1.515 (1.141–1.683) | 1.266 (0.845–1.396) |

![Matched likelihood gains and paired intervals](official.png)

Each ratio exponentiates the difference in joint natural log likelihood
per target, including an integrated count penalty for all time and space.
A ratio of one is a tie. The score does not measure the percentage of
earthquakes correctly predicted.

## Did the 30 rounds help?

I ran the fixed comparison first, kept its test scores closed during
selection, and used only 2005–2013 for the search. The algorithm accepted
14 of 30 changes, including neighborhood geometry, recent activity,
regularization and rate adjustments. Each change had to improve the mean
validation log gain across all five tasks. There was no per-test selection.

| Period | M3+ / M4+ reports | Final vs start, equal-weight geometric mean | Paired 95% interval | Tasks improved |
|---|---:|---:|---:|---:|
| Validation 2005–13 | 3,456 / 360 | +7.68% | Used for selection | 5/5 |
| Official 2014–19 | 2,063 / 195 | +8.74% | −3.78% to +12.48% | 4/5 |
| Later 2020–25 | 1,050 / 100 | −2.23% | −5.41% to +0.46% | 1/5 |
| Jan–Nov 2026 | 169 / 18 | −3.62% | −10.90% to +2.07% | 1/5 |

All five individual final-vs-start intervals on the official test included
a tie. The largest nominal improvement, +26.6% for M4+ with M2+ history,
turned into a 6.2% loss after removing a six-block stretch beginning
February 4, 2019. This is a sensitivity check after the search.

### M3+ forecasts using M2+ history

| Period | Start / recalibrated ETAS (95%) | Final / recalibrated ETAS (95%) | Final vs start |
|---|---:|---:|---:|
| 2014–19 | 1.571 (1.447–1.631) | 1.549 (1.446–1.611) | −1.37% |
| 2020–25 | 1.815 (1.689–1.946) | 1.752 (1.635–1.876) | −3.52% |
| Jan–Nov 2026 | 1.560 (1.392–1.796) | 1.528 (1.383–1.710) | −2.03% |

**Recommended next experiment.** Keep the starting model as the reference.
Freeze its location component and compare the original count forecast
with a past-only update applied to both ETAS and the learner. In 2020–25
the starting model expected 1,151 M3+ reports on the realized history and
the final model expected 1,298, against 1,050 observed. This motivates a
calibration test. It does not prove count error explains the full deficit.
Use new timestamped catalog releases, save predictions before outcomes
and preserve quiet intervals. Reserve future observations for that test.

## Scope and limitations

* This is a Stockman-style fixed-target comparison using SCEDC. The public
  V3 implementation was refit because the archived V5.27 ensemble needs
  private prediction files. Neither the other EarthquakeNPP datasets nor
  published point-location scores enter this comparison.
* Standard ETAS uses a fitted target fraction to scale event rates and
  exposure. Recalibrated ETAS fits separate triggering amplitudes and an
  additional map from the auxiliary years. Both are controlled alternatives.
  Other ETAS specifications could change the margins.
* The 2014 fits use training and validation only. Later windows keep those
  fits fixed. All windows assume immediate access to revised reports after
  origin, excluding simultaneous events. Prior project work already examined
  these periods. No genuinely untouched prospective sample was available.
  This replay cannot establish live or fixed-week forecasting skill.
* The intervals use 10,000 paired circular resamples of two adjacent
  30-day blocks. The five-task summary uses the same calendar draws across
  all thresholds. Six-block results are also available. The intervals omit
  uncertainty from model selection, fitting and catalog revisions. Only
  12 blocks and 18 M4+ events are available in the short 2026 period.
* The primary score uses two independent integration samples. For the
  initial M3+ model with M2+ inputs the estimated integration standard
  error of the gain over calibrated ETAS was 0.0027 nats per target.
  The temporal and spatial breakdown uses an additional sampling approximation.

## Reproduction and evidence

[Methods and commands](../../stockman/README.md) · [Protocol](../../stockman/PROTOCOL.md) ·
[Initial comparison](initial.csv) · [30 rounds](rounds.csv) ·
[Frozen recipe](selection.json) · [Model scores](scores.csv) ·
[Paired comparisons](comparisons.csv) · [Aggregate intervals](aggregate.csv) ·
[Block scores](blocks.csv) · [Sensitivity checks](diagnostics.csv) ·
[ETAS calibration](calibrated_coefficients.csv)

The offline audit checked all 30 decisions, 60 scores and 147 paired
comparisons against the recorded blocks. The starting model's five
original test scores reproduced after the search. All 24 tests passed.
