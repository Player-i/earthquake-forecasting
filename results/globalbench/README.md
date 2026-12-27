# Global weekly M4+ benchmark

**The primary model reduced log loss by 6.77% against refitted temporal ETAS in the held-out global replay. Its 2.07% reduction against spatial ETAS was uncertain. No comparison reached the 100-fold goal.** Keep the primary model fixed for future verification. The available issued data cannot establish a durable operational advantage over USGS.

[Two-page review](M4-global-benchmark.pdf) · [Methods and reproduction](../../globalbench/README.md) · [Protocol](../../globalbench/PROTOCOL.md) · [Round ledger](rounds.csv) · [Point scores](scores.csv) · [Uncertainty](relative.csv)

## What was tested

There are 5,464 active sequences across the two global partitions, of which 794 had an M4+ event in the target week. Activity means at least one preceding M3+ event in the first 48 hours, independent of the later outcome. A 30-day exclusion around intersecting trigger circles and checks for disjoint observation and target windows limit reuse. Regional correlation and common reporting practices can remain. We used all qualifying weeks including those without an M4+ aftershock.

| Panel | Years | Active weeks | M4+ weeks | Use |
|---|---|---:|---:|---|
| Global development | 2004–16 | 4,037 | 582 | Fitting and selection |
| Global assessment | 2017–21 | 1,427 | 212 | Single held-out replay |
| Historical USGS | 2024–26 | 47 | 8 | Previously examined transfer |

The [development](train_screen.json) and [held-out](test_screen.json) screens record all exclusions and missing dates. The supplemental archive lacks whole dates, including month ends. Excluding sequences spanning any of these gaps removed 35,016 potential triggers from development and 17,683 from evaluation before the isolation and activity tests. These are the numbers of potential triggers, not verified active sequences. The held-out period also excludes circles touching a 600 km cap around Southern California. Historical catalog revisions and late reporting cannot be fully undone. These are simulated issue clocks.

## Model and procedure

Separate agents proposed [12 methods](../../globalbench/ideas.txt) using the same feature specification. Four time-ordered development folds provided 2,331 forecasts per arm. Each fit used only earlier outcomes mature by at least 28 days. The constrained search evaluated one new component per round in a fixed order. The 84 decisions include rejections. The primary model retained 12.5% temporal ETAS, 37.5% regularized logistic adjustment of the Gamma–Poisson Omori model and 50% shallow gradient-boosted trees. It uses a mainshock and its observed history, without any issued USGS risk.

The [plan](plan.json) bound code and all forward predictions before selection. The [weights](weights.json) were frozen before building the test inputs. The [forecast lock](freeze.json) bound both prediction sets before the new outcome extraction. These records are internal hashes. They provide no third-party time attestation. The raw catalog archives contain events across periods, so this separation was enforced by code and files. The standalone development package excludes all held-out labels, histories and scores. Do not use either reported assessment to choose the next revision.

## Primary result

Lower mean binary log loss is better. For a comparison with reference loss R and candidate loss L, the factor is R/L and the reduction is 1 − L/R. The target is L≤R/100. The 2017–21 primary result was 0.33790 versus 0.36242, a factor of **1.073×**. The 100-fold target would have required 0.003624 or lower. This measure differs from the geometric probability gain reported in earlier studies.

| Primary M3+ candidate versus | Reference loss | Relative reduction | Paired 95% interval |
|---|---:|---:|---:|
| Pooled temporal ETAS | 0.36242 | 6.77% | 3.78% to 9.91% |
| Spatial ETAS from Southern California | 0.34505 | 2.07% | −0.34% to 4.19% |
| Gamma–Poisson Omori | 0.36268 | 6.83% | 3.32% to 9.85% |

The primary comparison improved in all five held-out years. The 488 cases after mainshocks of raw M≥4.95 had an 11.24% reduction versus temporal ETAS. The primary model expected 208.26 event weeks and 212 occurred. Removing its best case left a gain of 0.02329 nats per week against temporal ETAS. On that comparison, summed gains were 20.40 nats for M4+ weeks and 14.59 for quiet weeks. Positive contributions from both groups are encouraging. Class-specific results are diagnostic only.

**Reference limitation.** All 15 temporal fits converged, but each final fit put the productivity exponent at its lower bound of zero. The pooled Gutenberg–Richter b value was 0.418 for A and hit the 0.4 floor for B and C. These results suggest that the global temporal model has trouble representing selected sequences and variable detection. It uses the same catalog and cutoff but ignores location within the circle. After identifying this weakness during fitting, we locked a [spatial sensitivity](supplement.json) before reading the test labels. It used the same M3+ histories, actual radial distances and the 2014 SCEDC parameters. [Its result](extra.csv) limits the case for general superiority.

## Data combinations

The table reports all 1,427 global weeks. The right column compares candidates against A to keep the denominator fixed. The two models in each row use the same event window and magnitude cutoff. D, E and F supply plate context to the challenger and also to a separate adjusted ETAS reference. Raw temporal ETAS uses event times and magnitudes only.

| Input set | Candidate loss | Raw ETAS | Adjusted ETAS | Reduction vs A |
|---|---:|---:|---:|---:|
| A · M3+ histories | 0.33790 | 0.36242 | 0.36229 | reference |
| B · M2+ histories | 0.33824 | 0.39680 | 0.38701 | −0.10% |
| C · M1+ reported histories | 0.33425 | 0.45621 | 0.40146 | +1.08% |
| D · M3+ and boundaries | 0.33771 | 0.36242 | 0.36227 | +0.06% |
| E · M3+ and long-term plate motion | 0.33700 | 0.36242 | 0.36250 | +0.27% |
| F · M1+ with both plate inputs | 0.33339 | 0.45621 | 0.40459 | +1.33% |
| K · Nested counts and mainshock details | 0.34673 | — | — | −2.61% |

F reduced loss by 26.92% against the comparatively weak M1 temporal ETAS. Most of that gap came from deterioration in the benchmark as smaller events were added. Relative to C alone, adding plate information in F reduced loss by 0.26% (−0.29% to +0.80%). F gave the realized outcome below 5% probability eight times, compared with four for A. Only 157 histories had an extra event below the M3 cutoff, and only 92 had one below M2. Detection varies by region. The models also have different development-selected mixtures, so changes cannot be attributed to data alone.

PB2002 gives regional geography and long-term plate kinematics. Exact contemporaneous focal mechanisms, live GPS deformation, fault geometry and stress changes were unavailable. The M1 sensitivity uses reported small events and cannot establish global M1 completeness. Credit USGS ComCat, Peter Bird, Hugo Ahlenius (Nordpil) and csterling for inputs, with [plate data under ODC-By 1.0](https://opendatacommons.org/licenses/by/1-0/). Full sources and caveats appear in the methods.

## Issued USGS comparison

The [47 historical decisions](issued_cases.csv) have matching weekly clocks, geometry, depths and threshold. Individual release-time histories were unavailable. Only K, the new counts-only model, can use the available fields. These 47 weeks had already been examined in earlier studies. The 1,427 global replay cases contribute no new issued forecast pairs.

| Same 47 weeks | Mean loss | Reduction vs issued USGS |
|---|---:|---:|
| USGS | 0.28116 | reference |
| Earlier ETAS transfer with imputed events | 0.25809 | 8.21% |
| Earlier learned ETAS transfer | 0.25053 | 10.89% |
| New K model | 0.26676 | 5.12% |

The K model's interval spans −28.25% to +28.40% relative to USGS. It increased loss 3.36% relative to the historical ETAS transfer. It reduced loss by 21.85% on the earlier 25 decisions but increased it by 4.44% on the later 22. K lost 1.27 nats on the eight event weeks and gained 1.95 on the quiet weeks. Removing its best week reversed the pooled gain. These results support keeping USGS as the operational reference. The frozen M3+ event model has no verified issued head-to-head result.

Paired intervals use 20,000 draws of entire calendar quarters in the global test and matched sequences in the historical panel. The relative intervals recompute both numerator and denominator within each draw. They condition on the frozen choices and do not adjust for multiple exploratory comparisons. A separate recount verified every retained mainshock, primary history, timing and outcome. A standard-library audit replicated the 84 selection decisions and 252 point comparisons. Reproducibility cannot establish absence of overfitting. Additional evidence needs fresh releases, exact issue-time histories and independently dated predictions.
