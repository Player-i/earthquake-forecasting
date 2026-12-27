# Regional escalation and later weekly forecasts

**The previous model remains the better early benchmark for M4+ and M5+ in this replication.** The new model beat spatial ETAS for both thresholds. Its M5+ advantage mostly reflected improved probabilities, with almost identical ranking. Later USGS comparisons remain uncertain and highly concentrated in the Aleutians. No arm achieved the target of 50-fold lower loss.

[Two-page summary](Renewal-brief.pdf) · [All scores](scores.csv) · [Paired estimates](comparisons.csv) · [Cohort counts](screen.json) · [Forecast lock](forecast_lock.json) · [Outcome lock](verification.json) · [Fixed design](../../../renewal/PROTOCOL.md)

## 48-hour forecasts

We used 1,166 active sequences spanning January–November 2025 and January–September 2026, with the full verification week inside the relevant period. Results are paired mean binary log losses per forecast in nats. Smaller is better. The primary question is whether the sequence reaches a threshold in the coming week when the seed and events seen by the cutoff are all below it. Raw cutoffs of 3.95, 4.95 and 5.95 reflect reporting precision. First refers to the recorded sequence since the seed, excluding any unobserved gap before week start.

| First crossing | Events / eligible | Selected | Earlier 18-round model | Spatial ETAS | Refit temporal ETAS | Calibrated temporal ETAS |
|---|---:|---:|---:|---:|---:|---:|
| M4+ | 18 / 338 | 0.19668 | 0.19355 | 0.20878 | 0.26929 | 0.25708 |
| M5+ | 31 / 868 | 0.14253 | 0.14153 | 0.16756 | 0.17636 | 0.14993 |
| M6+ | 4 / 1,123 | 0.02262 | 0.02303 | 0.02430 | 0.06402 | 0.02366 |

The reductions against spatial ETAS were 5.8%, 14.9% and 6.9%, with paired 95% intervals of 2.5 to 8.2%, 7.3 to 18.0%, and −91.9 to 8.8%. Only four sequences crossed M6. Against calibrated temporal ETAS the M5+ gain was 4.9% (−0.4 to 17.9%). The M5+ result against spatial ETAS was 17.5% in 2025 and 10.0% in 2026. Removing all overlapping earlier windows left 26 M5+ crossings among 804 eligible sequences and a 16.1% gain against spatial ETAS.

The primary M5+ model expected 16.0 cases, versus 6.4 for spatial ETAS and 31 observed. AUROC was 0.771 vs 0.770, average precision 0.133 vs 0.127. For M4+ the respective AUROCs were 0.747 and 0.655. The previous model ranked both targets at least as well and predicted 17.5 M5+ crossings. Its losses on M4+ and M5+ were slightly lower. The 12 new rounds did improve the development losses, showing why development wins alone should not trigger a model replacement.

### Replication of the earlier M4-to-M5 hypothesis

Among 530 sequences that had reached M4 but were still below M5 at cutoff, 30 crossed M5. The new model's loss was 0.22273. This was 15.4% lower than spatial ETAS (95% interval 7.4 to 18.2%), 1.4% lower than raw temporal ETAS, 0.8% higher than calibrated temporal ETAS and 0.8% higher than the previous model. Both the new model and spatial ETAS had AUROC 0.635. The advantage in log loss does not show that this model identifies the riskiest sequences more accurately than every alternative.

The independent time block for this study used no earlier escalation test cases. Previous M4 studies had examined some of the same calendar periods. The screens reject previously used seed IDs and known agency aliases before scoring. Retrospective alias availability can depend on later releases. The disjoint subset also removes intersecting earlier study windows, which can depend on subsequent activity. The separate 2022–23 analysis contains 1,068 additional seeds after screening. Earlier projects used other cases in those years for development, so it is a sensitivity only. On that block there were 19 M5+ crossings among 928 eligible cases and a 13.7% improvement over spatial ETAS.

## Official one-week USGS forecasts

We matched 393 active releases on 72 mainshocks from the indexed historical ledger. After excluding previously scored target overlaps, 386 nonoverlapping weeks remained on 69 mainshocks. Each had at least one M3+ event before cutoff, pre-start public index time and a mature target. The first eligible forecasts began December 15, 2024 and the last began October 1, 2026. The forecast ages were 10 to 56 days. Previous research had examined these mainshocks and parts of the source archive. These are retrospective follow-up weeks. They do not provide 386 independent sequences.

First M4+ crossings were ineligible on every week. There were zero first M5+ crossings in 133 weeks and zero first M6+ crossings in 343. The M5+ first-crossing forecast sum was 0.235 for our model and 0.109 for USGS, so our probabilities were penalized more in those entirely quiet cases. This panel cannot establish superior USGS escalation detection. The following comparison measures any exceedance including repeats.

| Threshold | Positive weeks / 386 | Selected | Issued USGS | Spatial ETAS with count updates | Gain vs USGS (95% interval) |
|---|---:|---:|---:|---:|---:|
| M4+ | 13 | 0.09479 | 0.10587 | 0.09300 | 10.5% (−0.1 to 18.2%) |
| M5+ | 2 | 0.02159 | 0.02174 | 0.01807 | 0.7% (−38.4 to 6.5%) |
| M6+ | 0 | 0.00042 | 0.00056 | 0.00060 | 25.4% (−3.2 to 37.1%) |

The M4+ Brier score was 0.02279 against USGS 0.02665. Average precision was 0.484 against 0.361. Seven mainshocks contributed positive M4+ weeks. A single sequence provided six of those weeks and both M5+ events. Taking only the earliest retained issue for each seed gave a 21.6% M4+ loss reduction from just two positives among 69 cases. The complete series remained the main comparison. Spatial ETAS with time increments scored better than the selected model at M4+ and M5+. No M6+ event occurred, so improvements there reward lower risk assignments to quiet weeks.

Cumulative counts, regional coordinates, age, disk radius and seed properties are public release inputs. For 204 decisions a compatible earlier release allowed a recent count increment. All 204 of those weeks were quiet at M4+. Overall, the model with increments gained 1.8% in M4+ loss relative to the same recipe refitted with increments hidden. No performance claim about detecting accelerating activity follows. We used the same counts in the corresponding spatial ETAS approximation with 64 simulated histories, respecting the earlier and later windows. Exact individual histories and complete parity with USGS internal inputs remain unverified. Agency probabilities were never learned-model inputs.

## Geographic concentration and uncertainty

The fixed comparisons use 20,000 paired bootstrap draws by seed quarter globally or by mainshock for issued forecasts. There were only seven quarters in the main replication. The intervals do not account for all prior exploration, multiple comparisons or geographic dependence across groups. Post-score exploratory checks in [concentration.py](concentration.py) removed locations and mainshocks without changing any forecast.

* The M5+ improvement against spatial ETAS remained between 11.9 and 15.5% after omitting each 10° cell in turn. A broader box covering 40–60°N, 150–170°E accounted for 68.5% of net gain. Removing it left 15 positives in 695 eligible sequences and 9.4% lower loss.
* M4+ loss against USGS improved between 8.4 and 11.7% after removing each mainshock in turn. The Aleutian area at 50–60°N, 180–160°W contributed 95.5% of net gain. Excluding it left four positives among 285 weeks and only a 1.1% reduction in loss. Regions were chosen after reviewing contributions and are diagnostic only.

## Inspecting and reproducing

All forecast files join one-to-one on id. Early IDs are seeds and late IDs are issued versions. Late event identifies the mainshock and previous records the matched earlier snapshot when present. The selected prediction is model4, model5 or model6. The global model uses observed M3+ histories on the same disks as the ETAS references. The agency table uses exact issued clocks and centers. Raw event histories are reconstructed from a revised catalog for the global test. Late labels were recounted from archived ComCat extracts under the published circle and depth bounds, then checked against the archive. Reserved releases and the December 2025 embargo were excluded. The public ledger is the pinned union of historical manifests, so there is no claim of exhaustive live coverage.

The archive is for verification only. In a separate copy alongside the development files, run python -m renewal.audit and PYTHONPATH=. python results/renewal/evaluation/concentration.py from the project root. See renewal/README.md for full source and replay instructions. No assessment here is suitable for training a replacement and then claiming a clean result on the same cases.
