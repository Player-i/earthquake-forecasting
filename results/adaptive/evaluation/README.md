# Three-network assessment of a regional correction

[Two-page brief](Adaptive-brief.pdf) · [All paired results](comparisons.csv) · [All scores](scores.csv) · [Equal network weighting](equal_networks.csv) · [Rank diagnostics](ranking.csv) · [Anonymous case table](anonymous.csv) · [Prediction lock](prediction_lock.json) · [Verification lock](label_lock.json)

**The new model lowered first M5+ log loss by 5.1% against temporal ETAS recalibrated with the same regional information.** That advantage fell short of the requested 50-fold loss reduction, which would require 98% lower loss. The added information also helped ETAS. At M4+, ETAS with the same regional context was stronger than the new model. At M6+, only three sequences crossed the threshold.

## What the model saw

We used 2,699 active sequences from research mirrors of Chilean, New Zealand and Turkish catalogs, with 1,572, 638 and 489 sequences respectively. Chile spans 2017–2023 and the others 2017–2024. The model saw the seed and first 48 hours of reported M3+ activity. Regional background used magnitudes and counts in the preceding 730 days at 100 km, 300 km and network scales, including earlier observed earthquakes as the catalog progressed. We used no later labels to fit the model. These are retrospective, revised catalog versions with different magnitude scales and coverage limits. They cannot demonstrate real-time performance.

Every case must have at least one observed M3+ aftershock. The verification week begins at the next whole UTC hour after the 48-hour cutoff. Eligibility for first crossing requires both seed and recorded history below the threshold at cutoff. We ignore the unobserved gap of up to an hour. Raw cutoffs are 3.95, 4.95 and 5.95. The same rules apply to every comparison, including quiet cases. Loss is mean binary log loss in nats, clipped identically to [0.000001, 0.999999]. Reduction is 100 times one minus our loss divided by the comparator's. Negative values favor the reference.

| First crossing | Observed / eligible | Our expected | Our loss | ETAS with context | Spatial ETAS | Earlier recipe refit |
|---|---:|---:|---:|---:|---:|---:|
| M4+ | 111 / 1,636 | 88.8 | 0.23173 | 0.22264 | 0.26375 | 0.24697 |
| M5+ | 14 / 2,486 | 16.0 | 0.03077 | 0.03241 | 0.03209 | 0.03428 |
| M6+ | 3 / 2,667 | 1.8 | 0.00838 | 0.00869 | 0.00858 | 0.00886 |

| Loss reduction against | M4+ | M5+ | M6+ |
|---|---:|---:|---:|
| Prior model refitted on eight networks | 6.2% | 10.2% | 5.4% |
| Regional temporal ETAS | 12.7% | 44.4% | 38.9% |
| Temporal ETAS with network and slope calibration | 10.3% | 31.9% | 23.2% |
| Temporal ETAS with regional context and history calibration | −4.1% | 5.1% | 3.5% |
| Prior model with the same additional calibration | −4.0% | 4.9% | −0.5% |
| Transferred spatial ETAS | 12.1% | 4.1% | 2.3% |
| Spatial ETAS with locally fitted magnitude distribution | 10.5% | 33.3% | 36.4% |
| Generic OpenSHA Reasenberg–Jones replay | 36.7% | 20.6% | 9.4% |

Temporal ETAS was fit separately on each network. The basic calibration adjusts slope, intercept and network effects. The stronger context comparator also receives the same background statistics and sequence measurements as the proposed model, using penalized regression on forward predictions. The spatial law was fitted on earlier Southern California data. The local-mark version updates the magnitude distribution using the region's training catalog.

The generic OpenSHA model uses seed location, magnitude and elapsed time only. It has no explicit radial density for the study disk and uses nominal thresholds. It omits operational updates. The implementation was checked against Java calculations across all 15 tectonic regimes. The pinned resources, semantics and validation fixtures are documented in adaptive/RJ.md in development. **These are offline calculations. Actual USGS products were unavailable for a direct comparison.** The three previously audited public archive mirrors had unchanged revisions. The direct USGS query failed with HTTP 403 at the network tunnel. Earlier matches had no observed first crossings among eligible weeks. No operational advantage is established.

## Uncertainty and calibration

Paired 95% intervals use 20,000 bootstrap samples by network-quarter. Against temporal ETAS with context, the intervals for M4+, M5+ and M6+ are [−7.0, −1.3]%, [2.4, 9.9]% and [−4.7, 44.7]%. For M5+ the intervals against the earlier model, spatial ETAS and generic RJ are [6.1, 14.7]%, [−5.3, 9.6]% and [−5.7, 32.8]%. Resampling common quarters instead gives [2.6, 9.5]% against ETAS with context. These are conditional on this sample, with no adjustment for selection, multiple comparisons or other geographic dependence. They may understate uncertainty for rare crossings.

* M5+ loss improved against ETAS with context by 11.0% in Chile, 4.5% in New Zealand and 1.9% in Turkey. With equal network weight the gain was 3.4%. Against spatial ETAS, loss worsened by 13.0% in Chile. Omitting Turkey in an exploratory check left only five events and a 2.0% deterioration against spatial ETAS.
* Regional errors partly cancel. Our model expected 9.44, 3.03 and 3.53 M5+ crossings in Chile, New Zealand and Turkey. It observed three, two and nine. The earlier model expected 19.35 overall, ETAS with context 19.47 and spatial ETAS 10.67. Quiet weeks accounted for about 86% of the gain over ETAS with context.
* M5+ pooled AUROC was 0.791, versus 0.724 for ETAS with context and 0.788 for spatial ETAS. Average precision was 5.58%, 4.24% and 3.92%. Among the highest 125 estimates, our method captured seven events, both ETAS comparators captured six and the earlier model captured four. These retrospective ranks cannot define a prospective alert. With the same percentage reviewed within each network, the respective counts were six, five, five and five.
* Among 850 sequences already at M4 but below M5, 12 reached M5. Loss fell 2.8% against ETAS with context and 7.9% against spatial ETAS.
* After excluding windows overlapping earlier worldwide studies, seven of 2,292 eligible sequences reached M5. The gain was 6.0% [2.6, 13.3] against ETAS with context and 2.4% [−14.4, 10.1] against spatial ETAS. This is a sensitivity only. The exclusion can depend on later activations and cannot certify physical independence.

## What was locked

Development used 24,228 sequences in eight networks through 2016. The first stage created 17,020 forward forecasts. Seven independent agent submissions were assessed on 12,932 subsequent development cases over three chronological folds. Two proposals passed the fixed guards. The final blend is 25% refitted prior, 25% partially pooled local correction and 50% magnitude distribution correction. M6+ first crossing had only 15 development positives on these folds and did not drive the normalized objective. Prior weights had been selected on overlapping development periods, so development metrics are diagnostics only.

All 2,699 forecasts for all nine models were replayed exactly before opening the verification outcomes. A second check through the standalone prediction interface matched the selected model exactly. Local digests check integrity without establishing an external timestamp. The earlier project examined some underlying global events. Data separation reduces the risk of overfitting but cannot eliminate it.

Run from a clean evaluation extraction with standard Python. The first command checks package integrity. The second independently recomputes the counts, log losses, Brier scores, expected counts, paired point estimates and equal-network summaries. The last command reproduces the rank and [exploratory exclusion](exploratory_omissions.csv) files.

```sh
sha256sum --quiet -c SHA256-evaluation.txt
python -B adaptive/audit.py --scores-only
python -B results/adaptive/evaluation/diagnostics.py
```

The development package contains the full protocol, prediction interface, source notes, fitting code and instructions. The evaluation projection uses shuffled integer case keys in place of source identifiers. No raw regional source records are included in either release. Keep all evaluation files outside future model development.
