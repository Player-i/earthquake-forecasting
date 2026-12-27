# Weekly escalation in five regional earthquake catalogs

[Two-page brief](Regional-brief.pdf) · [Scores](scores.csv) · [Paired comparisons](comparisons.csv) · [Equal-network losses](equal_networks.csv) · [Frozen prediction hashes](prediction_lock.json) · [Outcome hashes](label_lock.json)

**The model showed a modest M5+ advantage in a retrospective test.** Mean binary log loss fell 5.9% against calibrated temporal ETAS and 5.7% against transferred spatial ETAS. The probabilities overestimated total M5+ crossings. The evidence falls far short of a 50-fold loss reduction, which would require a 98% reduction against each target baseline. No new official USGS comparison was possible.

## What was measured

The sample covers 20,552 active sequences after the start of 2017, with 15,961 from Mexico, 1,863 from Japan, 1,550 from Taiwan, 989 from Greece and 189 from Italy. Cutoffs were the end of December 30, 2023 UTC in Japan, August 31, 2025 UTC in Mexico and December 31, 2025 UTC elsewhere. Only complete windows entered. Catalogs were built from pinned research mirrors of SSN UNAM, JMA, Taiwan CWA GDMS, NOA and INGV ISIDe. The national networks use differing magnitude scales, depth ranges and reporting practices. Revised catalogs can differ from what was available in real time.

A seed and at least one additional M3+ event within 48 hours in a local disk were required. The forecast runs for one week starting at the next whole UTC hour strictly after the 48-hour cutoff. A sequence qualifies for each first-crossing task only if the seed and all observed events through cutoff are below that threshold. Nothing in the gap before the forecast week determines eligibility. Raw cutoffs were 3.95, 4.95 and 5.95. Every forecast gets the same weight, including quiet weeks. Comparisons use the same M3+ observation windows, regions, eligibility and labels. Models can represent the histories differently. The spatial law uses earlier Southern California training. Reported relative improvement is 100 × (1 − model loss / reference loss). Binary log loss uses natural logs and identical clipping at 0.000001 and 0.999999.

| First crossing | Observed / eligible | Model expected | Our loss | Calibrated ETAS loss | Spatial ETAS loss | Earlier recipe refit |
|---|---:|---:|---:|---:|---:|---:|
| M4+ | 1,328 / 14,949 | 1,099.7 | 0.292585 | 0.298272 | 0.316770 | 0.291536 |
| M5+ | 74 / 19,980 | 117.1 | 0.022255 | 0.023653 | 0.023603 | 0.025861 |
| M6+ | 12 / 20,466 | 10.4 | 0.004217 | 0.005149 | 0.004620 | 0.004739 |

| Reference | M4+ loss reduction | M5+ loss reduction | M6+ loss reduction |
|---|---:|---:|---:|
| Regional temporal ETAS | 9.6% | 65.0% | 70.4% |
| Calibrated temporal ETAS | 1.9% [1.2, 2.7] | 5.9% [2.5, 9.5] | 18.1% [10.0, 28.2] |
| Transferred spatial ETAS | 7.6% [5.7, 9.4] | 5.7% [2.8, 8.2] | 8.7% [3.5, 13.9] |
| Spatial ETAS with local magnitude distribution | 2.0% | 51.2% | 76.0% |
| Previous 18-round recipe refit on these regions | −0.36% | 13.9% | 11.0% |
| Previous 18-round recipe transferred directly | 2.8% | 8.6% | 8.6% |

Brackets are 95% paired intervals from 20,000 resamples of network-quarter blocks. Using common calendar quarters produced M5+ intervals of [2.3, 9.6] and [2.9, 8.0] against calibrated and spatial ETAS. The intervals are conditional on the sampled histories and fixed models. They omit model selection, catalog revision effects, multiplicity and possible dependence across blocks. M6+ is especially fragile, with only 12 events and none on the overlap exclusion described below. The M4+ change relative to the earlier refit had an interval of −0.81% to 0.12%.

The raw temporal model fit each network separately. The calibrated version used magnitude-specific intercepts, slopes and partially pooled network offsets learned from forward development predictions. Spatial ETAS transferred a Southern California fit through 2013. Its local variant changed the magnitude distribution using regional development data. Large raw-model gains reflect weak transfer in some networks, especially Mexico. A blanket claim of a large improvement over ETAS would be misleading.

## Robustness and ranking

* Giving each network equal weight in the mean losses yielded M5+ reductions of 6.4% against calibrated and 7.7% against spatial ETAS. Mexico contributed about 78% of all sequences. In an exploratory check excluding Mexico, the corresponding gains were 6.2% and 7.8%. The model expected 81.3 M5+ crossings in Mexico against 19 observed. Elsewhere, it expected 35.7 against 55 observed.
* In sequences that had reached M4 but remained below M5, 41 of 5,031 crossed M5. Loss fell 8.6% against calibrated ETAS and 7.2% against spatial ETAS.
* Some physical earthquakes also appear in previous global work. Removing intersecting prior study windows left 36 first M5+ crossings among 19,387 eligible sequences. Gains fell to 2.3% [−0.9, 4.9] against spatial ETAS and were 7.1% [3.7, 11.1] against calibrated ETAS. This sensitivity can depend on later activations. All 12 M6+ crossings were excluded. Estimates with only quiet cases cannot establish escalation detection.
* Pooled M5+ AUROC was 0.779 versus 0.765 calibrated and 0.654 spatial. Average precision was 5.82%, 1.97% and 2.63%, respectively. Against calibrated ETAS, positive and quiet cases contributed nearly equally to the log-score gain. Against spatial ETAS, gains on positive cases outweighed losses on quiet cases.
* A post-score ranking check found 14 of 74 M5+ crossings in the 200 highest forecasts versus seven each for calibrated and spatial ETAS. Among the top 999, the counts were 26, 17 and 16. Selecting the highest 5% separately in each network gave all three 17 of 74 in 1,000 cases. Within-network AUROC, weighted by the number of positive-negative pairs, was 0.683, 0.639 and 0.678. Some pooled ranking gains reflect how risk is distributed across networks. These retrospective cutoffs use the full assessment cohort and cannot serve as prospective thresholds.

## Training and data separation

Training used 16,895 regional sequences from 2000 through the development cutoff, with a 28-day gap before 2017. Nine fresh agents submitted independent proposals without data or feedback. Four chronological folds supplied 12,354 forward development forecasts per candidate. Three proposals passed the selection criteria. The blend used 50% ordered regression for weekly maximum magnitude, 21.875% partially pooled hazard corrections, 6.25% a continuation model and 21.875% the earlier 18-round recipe refitted to local data. M6+ first crossings numbered only nine on the forward folds and did not drive the normalized objective. The selection rules, candidate code, fitted choices and forecast hashes were locked before assessment scoring. All 20,552 predictions were reproduced exactly in a second run. Local hashes verify file integrity and supply no independently trusted timestamp. The procedure reduces the risk of overfitting. Future performance remains uncertain.

The [USGS exposure audit](usgs/README.md) found zero active issues below M4 among 14,435 versions, and summed M5+ and M6+ risks of only 0.171 and 0.158 on the previously matched panels. The archive previously matched 47 early decisions and 386 later weeks on 69 mainshocks, with repeated mainshocks. There were no eligible M4+ cases and no first M5+ or M6+ hits in those panels. Repeat exceedances answer a different question. There is no issued USGS score for the five-network panel. A direct escalation comparison needs time-stamped probabilities before a threshold is reached, matching observation histories, verification regions and windows, and both crossings and quiet cases.

## Verification

Keep this assessment archive separate from model development. Run the following from its root with standard Python.

```sh
sha256sum -c SHA256-evaluation.txt
python -B regional/audit.py --scores-only
python -B results/regional/evaluation/exploratory.py
```

The [anonymous projection](anonymous.csv) contains randomized row identifiers, network, quarter, overlap flag, eligibility, seven sets of forecast probabilities and the binary labels. The audit verifies counts, losses, Brier scores, expected counts and paired point estimates. The exploratory script recreates [network exclusions](exploratory_omissions.csv) and [ranking diagnostics](exploratory_ranking.csv). Rows use no network omission when omitted equals none. The raw local earthquake records are omitted from both releases. For source acquisition, exact study protocol, model code, training diagnostics, prediction interface and full replay, see regional/README.md in the separate development package. Results are for research use only.
