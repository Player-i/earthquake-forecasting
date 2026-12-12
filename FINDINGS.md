# Findings, in the order they happened

The [v5.1 follow-up](results/v5.1/README.md) records the latest California comparison and its limitations.
The global v3 and v4 numbers below are from the original archive. After the sampler fix both models
need refitting and forward evaluation. No model has been validated in live use.

The long-term goal is to improve earthquake forecasts from public data. Each section records a method, its test and the result, including unsuccessful experiments.

**How the gains are measured.** Unless stated otherwise, a gain is the probability gain per target earthquake. It is
the exponential of the mean log-likelihood difference per target, with the point-process integral included, so a
forecast is penalized for raising odds where nothing happens. 95% intervals come from block bootstraps.

## 1. Replicating the GPS precursor claim

Bletery & Nocquet (2023, *Science*) reported a precursory signal in 5-minute GPS data, in the hours before large
earthquakes, stacked over 90 events.

**Reproduction.** From the paper's own station lists, Green's functions and the NGL archive, the statistics come out
at r = 1.82, SNR = 3.86 and 23 rising points. The paper reports 1.82, 3.85 and 23.

**New detector.** The projected matched filter (PMF) is exactly blind to motion common to the whole network:

- It detects planted precursors with 3.9x less moment than the published method on the same 90 earthquakes, and 5.9x
  less once the 2024 Noto earthquake is added.
- Its full significance test runs 112x faster.

**Result: the claimed precursor is not there.**

| Method | p on the real earthquakes | Chance of catching a precursor of the claimed size |
|---|---|---|
| Published method | 0.0005 (paper 0.0003) | 58% |
| Critics' far-field filter | 0.30 | 90% |
| PMF | 0.71 | 99.7% |
| PMF with Noto added | 0.52 | 100% |

The published method is sensitive to network-wide GPS noise. 3 mm of it, planted, raises its false-alarm rate from
0.1% to 2-3%.

**Code and reports:** `fastprecursor/`, `results/precursor-field-comparison.md`.

## 2. The ETAS baseline for large subduction earthquakes

**Targets:** 94 M7+ thrust earthquakes near subduction boundaries, 2010-2026.

**Result:** daily temporal ETAS beat a constant-rate model by 1.23x per quake on its fit years and 1.44x on unseen
years. That is the bar any new signal had to clear.

**Report:** `results/etas_baseline_report.md`.

## 3. A blind GPS slow-slip detector

The detector used daily GPS only, with its threshold fixed in advance.

**Result:** it found 30 of the 45 major tremor episodes of 2010-2025 in northern Cascadia, with no false alarms. Random
date shifts give 6.7 episodes and 14.5 false alarms (p < 0.001).

**Report:** `results/cascadia_validation_report.md`.

## 4. Does slow slip improve forecasts worldwide? No (pre-registered)

**Setup:**
- 413 detections from 3,283 stations, 2010 to 2026.
- Each detection opened a 150-km alarm for the following 28 days.

**Result: the test failed.**
- The alarm windows contained 18 M5.5+ events against 18.6 expected in 2010–19, then 15 against 9.7 in 2020–26.
- The training multiplier was 0.97. The test score was −0.17 with p = 0.44.
- The historical peak detector can revise an earlier alarm using later observations. Treat the power and
  effect estimates below as retrospective until the alarms are replayed in issue order.

**The test had power.** A real doubling would have passed 75% of the time, and any boost is at most 1.6x (95% bound).

**Even a real effect would be small.** The alarms held 0.7% of quakes.

**A lead that did not replicate.** In Sumatra, alarms caught 18 quakes against 5.8 expected. Pre-registered on
separate 2005-2009 data, it gave 1 against 3.1.

**Reports:** `results/slow_slip_test_report.md`, `results/sumatra_replication_preregistration.md`.

## 5. Strong ETAS

**Setup:**
- Model: the ETH Zurich `etas` package, with spatial kernels, an Omori decay with a long-term taper, and a
  place-dependent background.
- Data: 57 subduction zones, ComCat M4.5+ quakes from 1990.

**Result**, on unseen years 2020-2026 with weekly forecasts:
- 2.07x per M6+ quake over a smoothed map of past quakes;
- 1.45x per M7+ quake;
- 1.64x per M6+ quake over basic ETAS.

**Report:** `results/strong_etas_report.md`.

## 6. Machine learning on the catalog (pre-registered)

**Method:** gradient-boosted trees on 24 causal features rescale strong ETAS per 1-degree cell and week.

**Result:**
- 1.057x per M6+ quake (1.012 to 1.110) on 2020-2026.
- Replicated on 2005-2009 with the frozen model: 1.029x (1.002 to 1.056).

**What it learned:** strong ETAS over-forecasts its busiest 10% of cell-weeks by about 18%, and under-forecasts the
rest by about the same.

**Report:** `results/ai_catalog_report.md`.

## 7. Forecasts updated after every quake (v2)

Updating the forecast the moment each quake is catalogued raises the gain over the map to 11.8x per M6+ quake on
2020-2026. The gain falls with reporting delay:

| Reporting delay | Gain over the map |
|---|---|
| None | 11.8x |
| 10 minutes | 8.4x |
| 1 hour | 6.0x |
| 1 day | 2.5x |
| Weekly forecast | 2.07x |

Almost all of it comes from update speed. Strong ETAS updated the same way already reaches 11.4x. The new ideas from
other fields added 1.039x (1.003 to 1.074), and their replication was not significant.

**Lesson:** compare against ETAS fed the same data with the same delay.

**Report:** `results/forecast_v2_report.md`.

## 8. Global catalog model search

The corrections used five held-out blocks from 2005–19 with 1,396 M6+ quakes and a one-hour delay.
Training could include later years. The underlying ETAS fit used data through 2019.

The best tested correction reached 1.19× per M6+ quake. This leaves the theoretical limit open.

The larger model showed a wider gap between training and held-out performance.

| Model size | Fit years | Held-out correction folds |
|---|---|---|
| Large | 6.3x | 1.05x |
| Small (best) | 1.43x | 1.19x |

**Where the held-out gain comes from:** short-term and local information, meaning the quakes of the last hours to
days near the forecast point.

**Report:** `results/etas_ceiling_report.md`.

## 9. v3: the frozen test against strong ETAS (pre-registered)

The original 1992–99 hindcast reported 1.20× per M6+ quake (1.15 to 1.26, 703 quakes, one-hour delay).
Some earlier events could enter later training histories. The result remains provisional.

**Report:** `results/forecast_v3_report.md`.

## 10. Head to head against the best available models (pre-registered)

**Setup:** 1983-1991 had never been scored on: 669 M6+ quakes, 1-hour delay. The challengers were:
- the strongest ETAS versions we could build, including Nandan-style global ETAS and ETAS with time-varying
  completeness;
- an ensemble of those versions;
- RECAST and FERN, run with their official code.

**Result:**
- v3 beat every challenger by 1.18x to 1.47x per quake, with every interval above 1.
- v4, built to beat v3, beat every outside challenger but lost to v3: 0.96 (0.93 to 0.99). By the rule written
  before the test, v4's claim failed.

**Report:** `results/forecast_v4_report.md`.

## 11. The public EarthquakeNPP benchmark

**Method:** v3's method sits on top of the benchmark's own fitted ETAS, on its 7 California catalogs, splits and
metric.

**Result:**
- It beats the benchmark's ETAS on all 7 catalogs by 0.25 to 0.60 log-likelihood per quake (1.29x to 1.81x).
- Two stronger ETAS versions with learned background maps took part of that margin. v3 still beats the strongest by
  0.11 to 0.50 per quake (1.11x to 1.66x), with every interval above zero.

**Checks:**
- The v3 score replay matched the archive. Upstream duplicate-location handling can depend on future events.
- On 15 catalogs simulated from ETAS, the same recipe gained 0.000 to 0.010, and it never beat the true model.
- The saved re-scoring rows match within 2e-11 nats per event.

**Where the edge comes from:**
- 60% to 79% of the edge comes from quakes more than a day after any large nearby quake. So it is not mainly missed
  small aftershocks.
- v3 leans most on how much of ETAS's rate at a spot is background, on recent nearby activity, and on the 10-year rate
  within 1 to 2 km.

**Report:** `results/earthquakenpp_benchmark_report.md`.

## 12. Engineering

`etasfast` reimplements the ETH `etas` fit, forecast and simulator in C, checked against the package.

| Program | Speedup |
|---|---|
| Fitting all 57 zones (1,966 s to 13.9 s) | 141x |
| The whole fit-and-score pipeline | 109x |
| The simulator | 436x |

This made everything above affordable on two CPU cores.

**Report:** `results/speed_report.md`.

## 13. What other fields teach

The fields that made large gains in rare-event forecasting got them by measuring the hidden driving state:

- weather: satellite radiances;
- finance: intraday prices;
- epilepsy: implanted electrodes;
- volcanoes: gas and deformation.

Fields left with an event history plateau at roughly 1.0 to 1.6x over their history baseline, which is where the
catalog-only 1.2x sits.

**Reports:**
- `research/rare-event-forecasting-across-fields.md`;
- `results/sota_comparison_review.md`, which places these results against published gains.

## Lessons

- **Pre-register, freeze with checksums, and test once.** Models judged with hindsight looked up to 6x better than
  they were.
- **Compare against ETAS fed the same data with the same delay.** Headline "10x" gains came almost entirely from update
  speed.
- **Compare matched tasks.** The global model search leaves the theoretical limit open. On California
  catalogs, test sensitivity to coordinate precision before attributing gains to earthquake physics.
- **Null tests on simulated catalogs are cheap and catch leaks.** The benchmark result passed one.
- **Negative results count.** Both GPS studies reported negative results under their specific test conditions.
