# Step 1 result: does GPS slow slip improve earthquake forecasts?

2026-12-11. Rules frozen in `slow_slip_preregistration.md` (06:21 UTC) before any comparison with earthquakes. The test code ran unchanged; no deviations.

## Bottom line

- **The pre-registered worldwide test failed.** Inside GPS slow-slip alarms, M5.5+ quakes came at about the rate the strong ETAS model already expects: 18 vs 18.6 expected in 2010-2019, 15 vs 9.7 in 2020-2026. The gain fitted on 2010-2019 was 0.97, so the test-period score was -0.17 (p = 0.44 against random alarm dates).
- **The test could have seen a real effect.** A true doubling of the rate inside alarms would have passed 75% of the time, and a tripling 97%. Combining both periods, any boost is at most 1.6x (95% bound).
- **Even a real boost would barely move the global forecast.** The alarms held 33 of the 4,590 M5.5+ quakes in the study zones (0.7%). Information gain per quake: 1.000.
- **One lead, not confirmed.** In Sumatra, alarms caught 18 quakes against 5.8 expected over 2010-2023. That was found after the fact, by looking at regions one by one. A test on separate 2005-2009 Sumatra data, with the rules frozen first, did not repeat it: 1 quake against 3.1 expected.
- **Decision, per the plan:** slow slip seen by land GPS is not a route to large gains. Next is step 3: AI on the earthquake record.

![Slow-slip alarms against the strong ETAS expectation](slow_slip_test.png)

(a) Quakes inside alarms divided by what strong ETAS expects, with 95% intervals. (b) Sumatra: GPS detections (blue ticks) and M5.5+ quakes (circles, size by magnitude); orange quakes fell inside an alarm.

## What was tested

- **Detections.** The causal slow-slip detector found 413 detections from 2010 to November 2026. It used 3,283 GPS stations and 1,660 possible slip spots on the plate interface (Slab2). The same detector caught 35 of 45 major Cascadia tremor episodes blind, with 3 false alarms in 60 (p < 0.001).
- **Alarms.** Each detection opens a 150-km alarm for the weeks starting within 28 days after it. A detection within 300 km of a running alarm extends it.
- **Forecast.** Inside alarms the forecast is strong ETAS times a gain G, fitted on 2010-2019 and scored on 2020-2026. The null is 1,000 random shifts of the detection dates.

## Results

| Target | Detections | 2010-2019: quakes / expected | Gain G | 2020-2026: quakes / expected | Score | p |
|---|---|---|---|---|---|---|
| M5.5+ (primary) | all | 18 / 18.6 | 0.97 | 15 / 9.7 | -0.17 | 0.44 |
| M5.5+ | after-slip removed | 17 / 14.2 | 1.19 | 15 / 8.8 | +0.94 | 0.10 |
| M6+ | all | 5 / 5.2 | 0.97 | 5 / 2.8 | -0.07 | 0.44 |
| M7+ | all | 1 / 0.4 | 1.40 | 0 / 0.2 | -0.10 | 0.65 |

"After-slip removed" drops the 21 detections that came within 60 days after an M6+ within 300 km.

**Checks**

- **Calibration.** Over every week and spot near the GPS network, not just alarms, strong ETAS is on target for M5.5+: observed/expected is 1.09 in 2010-2019 and 1.01 in 2020-2026. So the bookkeeping is right and the model is not biased there.
- **Test period alone.** 15 quakes against 9.7 expected, a ratio of 1.55 (95% interval 0.87-2.56). Random alarm dates reach a ratio this high 19% of the time.
- **Power.** Chance the test passes if alarms truly multiply the rate: 6% at 1.25x, 28% at 1.5x, 75% at 2x, 97% at 3x.
- **Coverage.**
  - 2,713 of the 4,590 M5.5+ quakes lie within 150 km of a usable GPS slip spot.
  - Only 33 fell inside alarms.

## The Sumatra lead

12 of the 15 test-period quakes inside alarms were in Sumatra. Looking there after the fact:

- **Both periods.** 6 quakes vs 3.5 expected in 2010-2019, and 12 vs 2.3 in 2020-2023. Random date shifts of the 63 Sumatra detections match the test-period excess 0.2% of the time and the 2010-2019 excess 1.9% of the time. None of 1,000 shifts matches the combined 18 vs 5.8.
- **Separate episodes.** The 18 quakes fall in 10 separate alarm-months, against a median of 3 for random dates.
- **Not everywhere.** Other regions don't show it. In 2020-2026 the Aleutians had 0 vs 3.2 expected, Ryukyu 2 vs 1.2 and the Kurils 0 vs 0.3.
- **Not one lucky setting.** Most single changes to the rules keep the excess (table below).
- **Not set off by earlier quakes.** 5 of the 6 test-period alarms that caught quakes had no catalogued M4.7+ quake within 150 km before the detection.
- **The 2020-2023 cases:**
  - 2021-02-27 detection: M5.6 on 03-05.
  - 2021-04-02: M5.6 on 04-14, M6.1 on 04-19, M6.7 on 05-14 (the alarm was extended by a 04-25 detection).
  - 2021-04-06: M5.5 on 05-02, M5.7 on 05-05.
  - 2022-03-06: M6.7 and M5.6 on 03-13.
  - 2022-08-25: M5.7 on 08-28, M6.2 on 08-29, M6.0 and M5.7 on 09-10.

| Change (one at a time, after the fact) | 2020-2023: quakes / expected | share of random dates as high | 2010-2019: quakes / expected | share as high |
|---|---|---|---|---|
| none (pre-registered settings) | 12 / 2.31 | 0.002 | 6 / 3.45 | 0.019 |
| radius 100 km | 4 / 1.05 | 0.037 | 3 / 1.59 | 0.034 |
| radius 200 km | 12 / 3.32 | 0.003 | 8 / 4.87 | 0.020 |
| alarm 14 days | 7 / 1.08 | 0.004 | 2 / 1.78 | 0.21 |
| alarm 56 days | 6 / 3.30 | 0.16 | 6 / 5.28 | 0.087 |
| detections z >= 6 | 3 / 0.80 | 0.053 | 5 / 1.12 | 0.006 |
| detections z >= 7 | 2 / 0.17 | 0.003 | 1 / 0.18 | 0.015 |
| M6+ quakes | 5 / 0.58 | 0.001 | 1 / 0.86 | 0.41 |

**Why it is still only a lead**

- **Picked after the fact.** Sumatra was chosen out of 14 regions after seeing the results. Correcting for that puts the test-period evidence near p = 0.03 to 0.1.
- **It did not repeat in independent data.** The 2005-2009 test, frozen in `sumatra_replication_preregistration.md` before any comparison, found:
  - 10 detections from 21 stations;
  - 1 quake inside the alarms against 3.07 expected (ratio 0.33, p = 0.91), and 0 against 0.77 at M6+.
  - If alarms truly tripled the rate, seeing 1 or fewer quakes where 9.2 are expected happens about 0.1% of the time.
- **That replication was weak, though.** Only 22 of its 55 slip spots had enough clean data after the great quakes of 2004-2007. 8 of its 10 alarms sat at one spot near the Banyak Islands (2.25°N), and only one fell on the Mentawai segment where most 2020-2023 hits were.
- **It can't be followed forward with this data.** The Sumatra GPS network (SuGAr) stops in the Nevada archive on 2023-03-30: 35-36 stations in 2021-2022, then 1. The M7.1 Mentawai quake of 2023-04-24 came 25 days after the data end.

What would settle it: SuGAr data after March 2023 from the Earth Observatory of Singapore, run through the frozen detector and scored the same way.

## What this means for the goal

The question was whether land GPS slow slip could carry a large improvement worldwide. It can't:
- Its alarms cover under 1% of big quakes.
- Inside them, any boost is at most about 1.6x.

Per the plan, the next step is AI on the earthquake record, scored against strong ETAS the same way.

## Files

- `slow_slip_test.png`: the figure above.
- `slow_slip_preregistration.md` and `sumatra_replication_preregistration.md`: the frozen rules.
- In the work cache, `.cache/global/slowslip/`:
  - main test: `test_results.json`, `test_secondary.json`, `test_alarm_hits.csv`, `test_nulls.npz`;
  - Sumatra checks: `sumatra_sensitivity.csv`;
  - replication: `replication_2005_2009/`.
- Code: `slowslip/detector.py` and `slowslip/forecast_test.py`, both unchanged since pre-registration. One note: `step_mask` counts step dates from 2010-01-01. That was right for the main run, which starts then; the replication used a copy with the start as a parameter.
