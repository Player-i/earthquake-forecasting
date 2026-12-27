# Results of the 18-round escalation experiment

**The clearest result was an 11.2% reduction in M5+ first-crossing log loss against transferred spatial ETAS.** The 50-fold target required a 98% reduction and was missed. The 47 previously studied USGS releases did not contain a single observed first crossing. This study provides no evidence of better escalation detection than USGS. The model remains experimental.

[Two-page brief](Escalation-brief.pdf) · [Scores](scores.csv) · [Paired differences](comparisons.csv) · [Yearly breakdown](years.csv) · [Forecast hashes](prediction_lock.json) · [Outcome hashes](verification.json)

## First reported crossing within the week

We forecast a threshold only for the primary crossing analysis if neither the seed nor any in-disk event during observation reached it. All three probabilities were saved for every sequence. The global clock begins at the full UTC hour strictly after 48 hours, with a gap of at most one hour. Events in the gap are unobserved at issue time and outside the target week. This operational definition concerns the observed sequence and the specified week. There may be earlier, distant or unreported events in the same physical family. Raw cutoffs are 3.95, 4.95 and 5.95 to reflect reporting precision.

| Threshold | Crossings / eligible | Model loss | Temporal ETAS | Recalibrated temporal ETAS | Spatial ETAS | Loss reduction vs spatial ETAS (95% interval) |
|---|---:|---:|---:|---:|---:|---:|
| M4+ | 73 / 1,195 | 0.21766 | 0.28061 | 0.26841 | 0.22525 | 3.4% (−0.8 to 5.8%) |
| M5+ | 47 / 2,319 | 0.09002 | 0.15593 | 0.10740 | 0.10133 | 11.2% (7.2 to 14.6%) |
| M6+ | 4 / 2,767 | 0.01030 | 0.05591 | 0.01118 | 0.01014 | −1.6% (−109.6 to 6.9%) |

Mean binary log loss uses nats per eligible sequence. Lower is better. A negative reduction means a worse model. The loss factor is reference loss divided by model loss. The model reached 1.13× against spatial ETAS at M5+. The gain persisted when dropping the single most favorable case. Compared with refitted temporal ETAS, losses fell 22.4%, 42.3% and 81.6% respectively. That baseline had an estimated magnitude-frequency slope b at its lower bound of 0.4 and predicted 134.3 first M6+ crossings where four occurred. This makes its 5.43× loss ratio a weak measure of forecasting skill. The spatial comparator transferred a Southern California ETAS fit ending before 2014 and used a circular spatial integral and approximate branching. These two implementations do not represent all ETAS variants. Both received the same global M3+ histories, disks and target windows as the learned model. The refit and the learned model used the same development sequences. The model kept 0.44% direct temporal ETAS weight after selection.

### Did it distinguish sequences, or only adjust the probabilities?

For M5+ the model's average precision was 0.079 versus 0.063 for spatial ETAS and 0.038 for both temporal models. AUROC was 0.769 versus 0.741 for spatial ETAS. Brier loss fell from 0.01988 to 0.01937. The model predicted 33.9 first crossings compared with 15.3 from spatial ETAS and 47 observed. Its better probabilities in weeks with an M5+ event outweighed a penalty in quiet weeks. It still underestimated the total. At M4+ the small loss difference came with slightly worse Brier loss. Four crossings cannot establish stable M6+ performance.

The 2,870 retained seed IDs were absent from the listed previous panels. Removing the 135 remaining space-time overlaps with previous histories or target windows yielded 2,735 sequences, including 44 of 2,211 crossing M5+. The M5+ gain over spatial ETAS was 10.9% (6.7 to 14.3%). That sensitivity can depend on future activations and is secondary. Gains appeared in each sampled year. The 2017–21 reduction was 10.3% and January–October 2024 gave 18.4% from just five M5+ crossings, with an interval spanning zero.

Two additional checks were exploratory, after scoring. Omitting each occupied 10° by 10° cell in turn gave M5+ reductions of 10.1% to 12.3%. The model improved 13.9% where M4 had already occurred, with 40 crossings in 1,124 eligible sequences. For sequences still below M4 it did 0.4% worse, with seven crossings in 1,195. No forecasts, weights or primary cohorts changed. Use [these groups](exploratory_groups.csv) and [cell deletions](exploratory_spatial.csv) for hypothesis generation only. Recreate them with PYTHONPATH=. python results/escalation/evaluation/sensitivity.py from the combined project.

## Issued USGS comparison

The actual one-week probabilities came from [47 archived active decisions](issued.csv) between December 2024 and September 2026 with matching issue versions, thresholds, forecast windows and regions. These cases were previously studied at M4+. All 141 values were matched in the pinned archive and 138 were additionally checked against 46 original products. The nc75095651 product was available only in the archive. See [provenance](usgs_provenance.json). Recounted ComCat outcomes agreed with all archive hit flags and event counts. No global proxy was used for USGS.

No release was eligible for a first M4+ crossing. No first M5+ or M6+ crossings occurred among the 12 and 36 eligible releases respectively. The model assigned more probability than USGS to those event-free weeks. There are no positive cases to evaluate ranking or sensitivity. The table below instead measures any weekly exceedance, including repeat events.

| Threshold | Event weeks / 47 | Our counts model | USGS | Loss reduction vs USGS (95% interval) |
|---|---:|---:|---:|---:|
| M4+ | 8 | 0.29818 | 0.28116 | −6.1% (−37.7 to 15.4%) |
| M5+ | 2 | 0.09838 | 0.08468 | −16.2% (−63.1 to 9.1%) |
| M6+ | 1 | 0.05308 | 0.06610 | 19.7% (−55.5 to 23.8%) |

The apparent M6+ advantage reverses when the most favorable sequence is removed. The counts path used the released counts, observation age, region radius, timing and seed parameters. Ages ranged from 1.14 to 2.95 days versus two days in development. USGS may have had additional inputs. The separate spatial ETAS estimates on this panel average 64 simulated histories conditional on the counts. They are approximations. For context, on the global panel including repeats the full-history model reduced loss against spatial ETAS by 11.2%, 14.8% and 5.5% at M4+, M5+ and M6+.

## Interpretation and files

Predictions were fixed before retrieving labels for this study. The test period and development data do not overlap. The retrospective catalog includes revisions and variable small-event completeness. Previously inspected regions, spatial clustering and selecting among many proposals limit the claims. Each interval is a paired percentile estimate based on 20,000 resamples of the 24 represented UTC origin quarters globally, or mainshock IDs for USGS. These intervals do not account for multiple testing or long-range dependence. The next high-value test is to save forecasts for consecutive new USGS releases with an M4+ event but no M5+ yet, and score them once enough weeks have matured. Preserve all event-free weeks. Keep the current model fixed.

The global and issued CSVs contain issue-time data. Files ending in _forecasts.csv hold model and comparator probabilities. Files ending in _outcomes.csv are verification data. Every table joins by id. The history file contains only global observations available by the observation cutoff in catalog time. In scores.csv, cross is the primary population and any is the repeat-inclusive population. Early and late are the two calendar blocks. In comparisons.csv the fields pct_low and pct_high bracket percent reduction, gain_nats is reference minus model loss, and hit_gain plus quiet_gain equals gain_nats. The evaluation package has been scored and must remain separate from future model selection. For a read-only check, combine both archives in an isolated directory and run python -m escalation.audit.
