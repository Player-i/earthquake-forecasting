# The 30% USGS target did not hold up

The forecast chosen on 85 development sequences assigned **0.6% less**
geometric mean probability than USGS to the observed weekly class on 67
later sequences. Its score was **19.9% lower on already-active sequences**.
It forecast too little M4+ risk. Keep USGS as the operational reference.
The earlier 30-round SCEDC transfer is worth keeping as a research comparison.

![Probability gain for the selected model with paired uncertainty intervals](comparison.png)

## What was tested

Each forecast predicts the largest recorded earthquake class in the next
seven days within the original issued circle and depth range. The three
classes are below M3, including no events, M3 to below M4, and M4 or larger.
A recorded event enters at raw magnitude 2.95 or 3.95 under the published
rounding rule. The reference is the original USGS operational aftershock
forecast. One mainshock contributes one decision.

Active means that at least one M3+ aftershock had already been reported
at issue time. This is knowable before the week starts. A later table
separates what happened during the forecast week. The headline is for
the full panel to count false alarms as well as misses.

| Selected model vs USGS | Development | Assessment | 95% assessment interval |
|---|---:|---:|---:|
| Joint score, all sequences | +49.9% | −0.6% | −19.3% to +19.8% |
| Joint score, already active | +54.9% | −19.9% | −43.5% to +10.2% |
| M4+ binary score, all sequences | +9.2% | −7.3% | −21.9% to +6.8% |
| M4+ binary score, already active | +10.2% | −9.0% | −35.6% to +21.0% |

Development spans December 2024 through November 2025. December 2025
was excluded. Assessment spans January through September 2026.
There were 25 active sequences in development and 22 in assessment.
No interval establishes a reliable improvement in assessment. The four
assessment intervals all include parity and end below the 30% goal.

## Why it failed

The development sample had 8 M3+ weeks out of 85, including only 3 M4+
weeks. Assessment had 18 M3+ weeks out of 67, including 7 M4+ weeks.
Lowering probabilities worked well on quiet weeks. The forecast gave
up that gain when shocks occurred.

| Observed maximum in the 2026 week | Decisions | Total joint log-score change | Geometric gain |
|---|---:|---:|---:|
| Below M3 or no event | 49 | +13.65 | +32.1% |
| M3 to below M4 | 11 | −3.81 | −29.3% |
| M4+ | 7 | −10.25 | −76.9% |

These are diagnostic subsets selected by outcome. They cannot serve as
standalone forecast benchmarks. The M4+ binary score above also charges for
false alarms on all 60 weeks without an M4+ event.

The selected forecast expected **2.92 M4+ weeks**, USGS expected **8.06**,
and **7 occurred**. On already-active sequences the corresponding figures
were 2.70, 5.47 and 5. The selected model gave a lower probability than
USGS to six of the seven observed M4+ outcomes. Two followed zero prior
M3+ reports. Their estimated probabilities were 0.16% and 0.57%, versus
USGS at 5.79% and 3.81%. A third had one earlier M4+ event, yet received
3.63% versus USGS at 47.61%. See [all seven cases](m4_hits.csv).

The selected model's overall joint Brier score improved from 0.4301 to
0.3918, while the M4+ Brier score worsened from 0.0734 to 0.0785. Lower
Brier is better. Log scoring penalizes assigning very little probability
to events that occur more heavily than squared error does. Removing any
one assessment decision leaves the joint gain between 0.974× and 1.050×.

## What the learned correction added

| Weekly forecast | Joint, all | Joint, active | M4+, all | M4+, active |
|---|---:|---:|---:|---:|
| Uncorrected ETAS | +3.7% | −7.3% | +1.8% | +0.9% |
| Learned V3 ETAS transfer | +5.7% | −9.8% | −2.6% | −6.0% |
| Earlier 30-round SCEDC transfer | +7.6% | −9.0% | +0.7% | −1.1% |
| V5.29 count control | +1.5% | −23.1% | −4.7% | −11.4% |
| New search selection | −0.6% | −19.9% | −7.3% | −9.0% |
| Same formula with raw ETAS replacing learned forecasts | +1.6% | −16.4% | −4.9% | −4.6% |
| V5.30 equal USGS and count blend | +5.5% | −8.4% | −1.0% | −3.7% |

All entries compare with USGS on the 2026 assessment. The blend alone
uses USGS probabilities as inputs. V5.47 needs 14 days of history for a
weekly forecast, so its fallback here is V5.29. The earlier SCEDC transfer
had the largest overall point gain, with a 95% interval from −4.5% to
+20.8%. We did not switch models after assessment.

Relative to uncorrected ETAS, the earlier SCEDC transfer gained 3.7% in
joint score and lost 1.2% on M4+. Within the new selection, keeping all
other changes fixed and replacing raw ETAS with the learned component
cost 2.2% jointly and 2.6% on M4+. These differences remain uncertain.
[Paired component checks](effects.csv) include intervals.

## Fairness and limitations

* All 152 original windows, USGS probabilities, forecast publication times
  and independent November 2026 ComCat outcome counts were matched against
  the pinned archive. Forecast windows start after original public indexing.
  The outcome catalog was never used to construct an input history.
  The project had reported earlier studies on these sequences. Only the new
  model selection excluded the 2026 outcomes. This is retrospective.
* The comparison matches decisions and targets. Identical event-level
  information with USGS could not be confirmed. Direct retrieval of a
  historical USGS product returned HTTP 403. The public archive contains
  issued counts and geometry but omits the raw catalog files. The transfer
  uses the M3-history SCEDC models fitted through 2013. It averages over
  possible times, locations and magnitudes for the 47 nonempty M3+
  histories. Raw ETAS and both learned transfers share the same samples.
  Missing long-term history, international transfer and ordinary ETAS
  branching for later generations can all affect the result.
* Removing the earlier 24-hour observations changed the 2026 joint gain
  from 0.994× to 0.991×. Their archived update clocks were earlier, but
  their public index times were unavailable. Retaining only the 64
  exact 48-hour releases gave 1.018×. Requiring at least five minutes
  between public indexing and the forecast start left 58 releases and
  gave 0.969×. Finer integration with independent draws gave 0.994×.
* The gain is the exponential of the average paired natural log-score
  difference. Class probabilities have the same 0.000001 floor and
  renormalization for each model. The intervals resample connected
  groups of overlapping forecast circles and weeks 20,000 times.
  Here all assessment groups were singletons. Intervals cannot account
  for all dependence, prior research or model selection.
* Even a perfect forecast has log score at most zero. The upper bound on
  the geometric gain is exp(−mean USGS log score). For binary M4+ across
  all assessment weeks it was **1.2929×**, so a 30% gain on that metric
  was impossible on this sample. The upper bound was 1.4656× for M4+ on
  active sequences and 2.0932× for the full joint comparison. Both targets
  were possible and both were missed.

## Search and decision

Each of 24 rounds used a different agent. The proposals were applied in
order to the current forecast. Some proposals were drafted in parallel.
Nine improved the four-part development objective. The accepted changes
combined V5.29 activity with V3 conditional magnitude probabilities, then
accounted for recent activity, depth, completeness, circle size,
variable productivity, and the observed mix of magnitudes. Round 19
was the last improvement. Five consecutive proposals failed the
[predefined rule](../../oaf/PROTOCOL.md). The [round log](rounds.csv)
includes all weights and gains. The [selection record](lock.json)
covers code and both sets of predictions before assessment.

The next fair experiment needs new sequences. Preserve the current
prediction files. Archive original USGS product pairs, exact event
histories and their public availability times before forecast start.
Compare the unchanged 30-round transfer and uncorrected ETAS with a
candidate that calibrates M4+ risk separately when few aftershocks have
been reported. Train the calibration on separate older sequences and
freeze it before collecting new outcomes. Repeatedly optimizing the 67
assessment outcomes would no longer test generalization.

## Evidence

* [Methods and forecast command](../../oaf/README.md)
* [All scores and intervals](scores.csv) and [individual decisions](paired.csv)
* [Development forecasts](predictions_dev.csv) and [assessment forecasts](predictions_test.csv)
* [Independent arithmetic check](../../oaf/check_scores.py)

All 55 tests across the two workflows passed. The independent checker
verified all 540 point-score rows. The issued-probability blend matched
the six published V5.30 gain and Brier pairs to within 1e−12. Running
the forecast command without outcome inputs reproduced all 152 selected
probability pairs exactly.
