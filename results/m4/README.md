# Active aftershocks | Did the M4+ correction beat USGS?

**The model reached +30.8% on the weekly development score. A 30% advantage on new sequences remains unverified.** M4+ alone gained 10.1% in development. Both scores fell below USGS in a separate check on much later forecasts. Keep USGS as the operational reference and carry the frozen candidate forward for evaluation.

An active sequence had at least one reported M3+ aftershock by the forecast cutoff. The weekly score considers three possible maxima within the issued USGS circle and depth range over the next seven days. The classes are below M3 (including no event), M3 to below M4, and M4+. The binary M4+ score measures whether at least one M4+ occurred. Both scores include false alarms and misses.

| Active sequences | Weeks | Weeks with M4+ | Weekly gain vs USGS | M4+ gain vs USGS |
|---|---:|---:|---:|---:|
| Development, Dec 2024 to Nov 2025 | 25 | 3 | +55.3% | +8.1% |
| Development, Jan to Sep 2026 | 22 | 5 | +7.6% | +12.4% |
| **Development, combined** | **47** | **8** | **+30.8%** | **+10.1%** |
| Separate late-issue check | 10 | 1 | −4.5% | −13.0% |
| Separate 48-hour forecasts awaiting verification | 2 | — | — | — |

Each gain compares geometric mean probability assigned to the observed outcome. A 30% gain means a ratio of 1.30. It says nothing by itself about the number of earthquakes successfully flagged. Both historical periods informed selection, including the former assessment period. December 2025 stayed excluded.

## What improved

The starting model was the earlier 30-round SCEDC learned ETAS transfer. We fitted a dedicated M4+ adjustment using mainshock magnitude, the reported completeness threshold and the mix of smaller and larger aftershocks. Each fit used only earlier active weeks that had ended at least 28 days before the issue's catalog cutoff.

| Development forecast on the same 47 active weeks | Weekly gain | M4+ gain | Expected weeks with M4+ |
|---|---:|---:|---:|
| Issued USGS | 0% | 0% | 11.39 |
| Uncorrected ETAS transfer | +2.4% | +2.3% | 9.54 |
| Previous 30-round transfer | +6.6% | +3.1% | 8.24 |
| Transfer with dedicated M4+ adjustment | +8.3% | +4.7% | 8.29 |
| Final M4+ probabilities with the original smaller-event conditional probability | +13.8% | +10.1% | 8.88 |
| **Full model after round 29** | **+30.8%** | **+10.1%** | **8.88** |

The fifth row isolates the effect of the final M4+ forecasts while keeping the starting probability of M3 to below M4 given no M4+. Allowing the conditional probability to change explains the rest of the improvement. The final model improved over the starting transfer by 22.7% on the weekly score and 6.8% on M4+.

![Weekly gain and M4+ gain over 29 development rounds](search.png)

A different agent proposed each of 29 changes. We applied the proposals sequentially and accepted 17. Some were drafted in parallel. We used equal weight on the two log scores to choose among the allowed steps, with limits on any loss in either period. The [selection rule](../../m4/PROTOCOL.md) stopped the search at the first weekly gain of at least 30% with M4+ at least tied with USGS. The last accepted change lowered M4+ risk for deep sources dominated by small aftershocks. The [round log](rounds.csv) records all proposals, weights, scores and code hashes. The [lock](lock.json) covers the code, coefficients and all three panels of forecasts before the separate check.

## Where the gain came from

| What happened in the next week | Weeks | Total weekly log-score change | Geometric gain in that class |
|---|---:|---:|---:|
| Below M3 or no event | 30 | +15.00 | +64.9% |
| M3 to below M4 | 9 | −2.68 | −25.8% |
| M4+ | 8 | +0.29 | +3.8% |

The historical gain came mostly from sequences that went quiet. For M4+ alone, 4.23 of the 4.52 log-score units gained came from the 39 weeks without an M4+. On the eight M4+ weeks the candidate assigned more probability than USGS twice. Those two improvements offset six losses. These outcome groups explain the score after the fact. Only activity known at issue time defines evaluation eligibility.

The M4+ Brier score improved from 0.0842 for USGS to 0.0547 for the candidate. Lower is better. Even a perfect binary forecast on these 47 weeks could gain at most 32.5% on the probability scale. To reach 30% it would have to assign a geometric mean probability of roughly 98.1% to the correct binary outcome.

## How stable is it?

* Removing one active development case at a time puts the weekly gain between +24.8% and +35.6%. The 30% crossing depends on the sample.
* The 41 exact 48-hour active forecasts scored +33.0% weekly and +12.0% on M4+. Restricting instead to the 37 active releases publicly indexed at least five minutes before the week gave +17.1% and +11.0%.
* Finer numerical integration with independent draws and the frozen correction gave +31.5% and +10.5%. All 152 development decisions together gave +24.5% and +6.0% with the original integration. The 105 inactive forecasts stayed unchanged.
* Descriptive paired 95% intervals on the 47 active cases are +8.5% to +57.9% weekly and +2.9% to +19.6% for M4+. They omit the effect of searching the same cases. They cannot establish a prospective gain.

## Separate checks and the next decision

**Late forecasts.** We scored the frozen predictions once on 26 other mainshocks from V5.31. They cover the same seven-day duration, starting 9–140 days after the mainshock instead of the usual 1–7 days. Ten were active. Two of those forecasts overlapped in time and space, leaving nine groups for uncertainty estimates. One M4+ week occurred. The selected forecast gave it 3.56% probability, the starting model 7.29% and USGS 17.07%. The loss on this case outweighed the net gain on the nine other active weeks. The weekly 95% interval was −38.6% to +27.3% and the M4+ interval was −39.9% to +4.2%. The panel was studied in earlier research, and the issue ages differ. We kept it out of all fitting, selection and pooled scores.

**Standard 48-hour forecasts.** Of 12 additional V5.24 releases, 11 had exact matches in the input archive. Two were active. Neither had mature verification in the November 10, 2026 catalog extract. The two forecasts are [saved separately](autumn_predictions.csv) with no outcome columns. The V5.24 study published aggregate scores for a different model. The original event-level responses are absent from the repository, and this cloud environment blocked a fresh USGS download. We did not infer labels from those aggregates.

| Mainshock ID | Week starts, UTC | Earliest mature snapshot, UTC | Frozen M4+ probability |
|---|---|---|---:|
| aka2026ukynnb | 2026-10-17 12:00 | 2026-11-21 12:00 | 5.64% |
| ci41572064 | 2026-11-05 19:00 | 2026-12-10 19:00 | 0.62% |

**Decision.** Keep the round 29 recipe fixed. Score the two pending cases together with the [offline checker](check_autumn.py) when the original records are available. Even then, two retrospective forecasts cannot settle generalization. Accumulate a new panel of disjoint sequences, saving the original product, event history, public issue time and challenger probabilities before each week. Use the same issue rule, geometry and 28-day verification delay. Evaluate the full panel at a predetermined endpoint, report both gains with uncertainty, and keep it out of future tuning. The main risk to track is assigning too little probability when M4+ activity persists.

## Audit trail

The issued [USGS operational aftershock forecasts](https://earthquake.usgs.gov/data/oaf/) provided the reference probabilities. Challenger inputs use archived counts and metadata at the same issue cutoff. The available archive lacks the original event-level input histories, so the transfer averages over plausible times, locations and magnitudes consistent with those counts. Exact parity with USGS internal inputs is unverified. Reconstructed [ComCat](https://earthquake.usgs.gov/fdsnws/event/1/) outcomes were used for verification. For the 178 scored releases, both magnitude counts agreed with archived verification. Published probability bins were excluded from challenger features.

We used one decision per mainshock, half-open seven-day windows and the USGS rounding boundaries of 2.95 and 3.95. We floored class probabilities at 0.000001, renormalized, subtracted USGS log probability from model log probability, averaged over sequences and exponentiated. Reported gains subtract one from that ratio. Intervals resample connected groups of intersecting circles and overlapping weeks in 20,000 paired bootstrap draws. The component counts and intervals are descriptive. The lock is a local integrity record without an external timestamp.

* [Model and reproduction instructions](../../m4/README.md) · [Protocol](../../m4/PROTOCOL.md) · [Parameters by eligible date](parameters.csv)
* [Scores and intervals](scores.csv) · [Active cases](active_cases.csv) · [Outcome breakdown](diagnostics.csv) · [Sensitivity checks](sensitivity.csv)
* [All paired releases](paired.csv) · [Data availability](availability_audit.json) · [Overlap and exclusions](availability.csv) · [Original transfer](../oaf/README.md)

The forecast command reproduced all 152 historical and 11 autumn predictions exactly from observations and the frozen recipe. A separate standard-library implementation verified 72 point estimates across the 178 scored releases.
