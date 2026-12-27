# Weekly escalation on Indonesian and Santander records

[Two-study summary](Local-brief.pdf) · [First study](../../adaptive/evaluation/README.md) · [Full score table](scores.csv) · [Paired contrasts](comparisons.csv) · [Ranking](ranking.csv) · [Equal-network comparisons](equal_networks.csv) · [Prediction lock](prediction_lock.json) · [Outcome lock](label_lock.json)

**M5+ mean log loss fell 5.0% against ETAS calibrated on the same histories and local measurements.** The paired 95% interval was 2.5% to 7.4%. Indonesia alone showed a 3.5% gain and the Santander regional supplement showed a 7.1% gain. The pooled gain against the previous model was 2.2%, with an interval spanning zero. At M6+ the new model lost to spatial ETAS and the prior model. Neither study achieved a 50-fold reduction in loss. There is no paired result against actually issued USGS forecasts.

## Two studies, different models

The earlier study used Chile, New Zealand and Turkey. Its matched M5+ gain was 5.1% with a different blend. It used only data before 2017 for training. After that study we expanded the feature set, kept the first study's evaluation out of all fitting and assessed the next development-only choices on two separate network records. Treat the two studies as sequential research experiments. They cannot be combined into one validation of the final version. Underlying earthquakes can overlap earlier worldwide research. The new post-2016 cases were never used to fit or select the model or determine when to stop.

The second study uses 2,631 Indonesian BMKG sequences in 2019–2025 and 283 sequences in a regional mirror attributed to the Colombian SGC around Santander in 2017–2025. The Indonesian source has flagged historical missing days through 2018. We excluded affected training windows and began evaluation after those gaps. We also restricted the assessment to 2021 onward as a sensitivity to missing historical context. The Santander record has a concentration of deep events, an uncertain geographic footprint and a reporting format transition in 2018. It is a supplemental regional test. Neither source establishes uniform completeness at M3. These are historical catalogs and the inputs can differ from what was known in real time.

Use reported M≥2.95 events and the local disk for the seed. An active sequence contains at least one further M3+ in 48 hours. The forecast starts at the next whole UTC hour, lasts seven days and includes quiet weeks. First-crossing eligibility requires every observed magnitude including the seed to be below the threshold at cutoff. The gap before week start is ignored. Raw cutoffs are 3.95, 4.95 and 5.95. The primary loss is mean binary log loss in nats using a common probability clip at 0.000001 and 0.999999. Positive reductions favor the learned model. A factor of 50 would require 98% lower loss.

| Target | Events / eligible | Model expected | Model loss | ETAS with all inputs | Prior correction | Spatial ETAS |
|---|---:|---:|---:|---:|---:|---:|
| M4+ | 160 / 1,315 | 132.21 | 0.269452 | 0.275819 | 0.281473 | 0.428351 |
| M5+ | 28 / 2,605 | 26.17 | 0.053535 | 0.056336 | 0.054715 | 0.061084 |
| M6+ | 2 / 2,854 | 3.01 | 0.006057 | 0.006251 | 0.005932 | 0.005631 |

| Reduction in loss against each reference | M4+ | M5+ | M6+ |
|---|---:|---:|---:|
| Initial equal blend | 2.5% | 2.9% | 0.2% |
| Earlier eight-network recipe refitted here | 4.3% | 2.2% | −2.1% |
| Earlier regional recipe refitted here | 5.1% | 2.3% | −1.7% |
| Raw regional temporal ETAS | 8.3% | 35.8% | 72.2% |
| Temporal ETAS with slope and network calibration | 3.4% | 7.0% | 13.3% |
| Temporal ETAS with preceding regional context | 3.8% | 5.6% | 1.0% |
| Temporal ETAS with all regional, local and depth features | 2.3% | 5.0% | 3.1% |
| Earlier regional recipe with full contextual calibration | 2.5% | 5.0% | 1.9% |
| Transferred spatial ETAS | 37.1% | 12.4% | −7.6% |
| Transferred spatial ETAS with local magnitude law | 35.4% | 50.4% | 84.7% |
| Generic Reasenberg–Jones offline replay | 57.5% | 32.6% | 13.4% |

Each method had access to its allowed inputs from the same catalogs. The matched temporal ETAS control uses the same pre-seed activity, observed counts, magnitudes, 48-hour summaries, local depth and spatial features through a regularized calibration step. The raw temporal model fits only the network under study. The spatial ETAS parameters were transferred from Southern California, which can be a poor match for a deep cluster. The offline OpenSHA generic calculation uses only seed magnitude, tectonic regime and time. It does not reproduce official forecast areas, aftershock updates or analyst choices. The paired operational USGS comparison still lacks first-crossing cases. See adaptive/RJ.md in development for the source and numerical checks.

## Robustness and discrimination

* For M4+ and M5+, paired 95% intervals against ETAS with all the inputs are [1.0, 3.5]% and [2.5, 7.4]%. For M6+ the interval is [−2.6, 36.3]%. Against the prior model and spatial ETAS the M5+ intervals are [−0.8, 5.5]% and [4.4, 19.4]%. We used 20,000 paired resamples of network-quarter blocks. Resampling common calendar quarters gave [2.9, 7.3]% for M5+ versus fully informed ETAS. These intervals do not adjust for model selection, multiple comparisons, revisions or all possible dependence. Two networks provide little evidence on geographic variation.
* Indonesia had 15 M5+ cases in 2,330, against 17.17 expected. The gain against fully informed ETAS was 3.5% [1.1, 6.6] and against spatial ETAS 1.4%. For Indonesia in 2021–2025, after two complete context years, there were nine M5+ crossings in 1,695 and a 4.5% gain against fully informed ETAS.
* Santander had 13 M5+ cases in 275, against 9.01 expected. The gain against fully informed ETAS was 7.1% [2.5, 9.8]. However, M5+ ranking was poor, with AUROC 0.353 compared with 0.751 in Indonesia. M4+ ranking in Santander was also weak at 0.499. Better average probability scores in this cluster provide little evidence of identifying which individual sequences will escalate.
* Pooled M5+ AUROC was 0.789 compared with 0.739 for fully informed ETAS and 0.7746 for the prior model. Pooled average precision was 3.87%, 2.84% and 3.67% respectively. Comparing only positive-negative pairs from the same network reduced our AUROC to 0.716. The top 131 forecasts included five of 28 crossings versus two for fully informed ETAS, five for spatial ETAS and three for the prior model. At 261 forecasts, the counts were seven, eight, six and nine. The cutoffs are retrospective summaries. No live decision threshold is implied.
* With equal weight per network, mean M5+ loss fell 6.6% against fully informed ETAS, but only 0.5% against basic calibrated ETAS. The basic calibration had a slight advantage in Santander. The pooled loss gain is sensitive to the chosen reference.
* Excluding intersections with earlier worldwide study windows left 14 M5+ cases in 2,336 eligible sequences and a gain of 8.8% against fully informed ETAS. All M6+ crossings disappeared. This exclusion may depend on later activations. One-class subsets can evaluate quiet-week false confidence only.
* Among sequences already at M4 but below M5, 12 of 1,290 reached M5. The gain was 3.3% [0.5, 6.7] against fully informed ETAS. Including all sequences irrespective of earlier crossings gave 398 M4+, 49 M5+ and three M6+ positive weeks, and reductions of 2.2%, 3.8% and 1.0% respectively.

## Verification and scope

The final model used 26,081 development cases through 2016 and 13,801 forward cases for the six new proposals. The first stage supplied 17,999 earlier-period predictions. Two proposals passed. All forecast probabilities for 2,914 issues and twelve models were replayed exactly before scoring. A separate forecast command reproduced the selected model on every issue and on a reordered subset to floating point precision. Local hashes verify files without providing external timestamps. Data separation and a fixed search budget limit overfitting risk. They do not guarantee future results.

The development package holds both studies' sources, protocols, model choices, tests and synthetic prediction examples. The assessment package contains [anonymized probabilities and labels](anonymous.csv), diagnostics, paired scores and digests. Its point estimates can be checked offline with standard Python. Use a separate extraction. The last command rebuilds the rank checks and exploratory omissions.

```sh
sha256sum --quiet -c SHA256-evaluation.txt
python -B adaptive/audit.py --scores-only
python -B frontier/audit.py --scores-only
python -B results/frontier/evaluation/diagnostics.py
```
