# Our forecasts against the state of the art

Our forecasting pipeline sits inside the published range, not above it. Its headline numbers (11.8x per M6+ quake when updated instantly, 6.0x at a 1-hour delay) come mostly from update speed and from scoring choices that every short-term study also benefits from. Measured the way the field judges new ideas, against ETAS run on the same data and updated the same way, our gain is 1.039x per quake (95% CI 1.003 to 1.074), about the size of the best published machine-learning gains. No published model has beaten ETAS by more than a few tens of percent per quake, and none comes near 10x.

## Gains over a smoothed map

### Global and subduction-zone baselines

The closest published analogue to our setup, global branching models scored against a spatially varying but time-constant Poisson model, lands where our weekly model does. [Kagan et al. 2010](https://doi.org/10.1007/s00024-010-0075-3) fitted a Hawkes-type model whose intensity at each quake uses only earlier quakes, with parameters estimated from the whole record, and reported 1.18 bits per quake in trench zones for GCMT Mw 5.55+ and 1.99 bits for PDE m 5.0+, which is 2.3x and 4.0x per quake. Their all-zone scores (1.03 and 1.90 bits) convert to 2.0x and 3.7x, the same figures that [Kagan & Jackson 2011](https://doi.org/10.1111/j.1365-246X.2010.04857.x) quote for their daily global short-term forecasts (the match is my arithmetic). The GJI paper counts quake interactions in both time directions and expects a prospective score to be smaller, so these are upper bounds.

Our weekly strong ETAS scores 2.07x per M6+ quake on a pre-registered 2020 to 2026 test, in line with the GCMT figure. Our instant-update gain (11.4x for plain ETAS) is far above their continuous-time values. The likeliest reasons are our wider gap between input (M4.5+) and target (M6+) magnitudes and a test period rich in great-earthquake sequences, not a better model.

On the model side, [Nandan et al. 2021](https://doi.org/10.1140/epjst/e2020-000259-3) ran 362 thirty-day global tests (M5+ and M6+ targets, 1990 to 2019) and found that a magnitude-dependent Omori kernel beat the standard ETAS kernel in every configuration, and that lowering the auxiliary catalogue from M5 to M4 helped significantly. The paper gives these gains only in figures, so no per-quake number can be quoted.

### Regional daily and hourly forecasts

Regional studies with small-magnitude catalogues report larger gains and the same steep dependence on update speed. In California, next-day ETAS fed with M2+ events gained about 6.0x per M3.95+ quake over a time-independent map ([Werner et al. 2011](https://doi.org/10.1785/0120090340)). [Helmstetter & Werner 2014](https://doi.org/10.1785/0120130105) scored ETAS for M4+ targets at four horizons against a uniform Poisson model: 213x per quake for hourly forecasts, 47x daily, 17x for 10 days and 6.5x for 91 days. Dividing by the 91-day value (which the authors note is close to their long-term forecast's gain) gives roughly 33x, 7x and 2.6x over a long-term forecast; dividing by the long-term value itself (4.6) gives 46x, 10x and 3.6x (my arithmetic).

In the prospective CSEP Italy experiment (2009 to 2014, 97 targets of M3.95+), the best daily ETAS beat a time-independent reference built from the national hazard model by 290 nats in total, about 20x per quake, while two STEP models gained about 3x ([Taroni et al. 2018](https://doi.org/10.1785/0220180031); per-quake values are my arithmetic, consistent with the paper's per-event log-likelihoods). In Japan, next-day ETAS gained 0.97 nats per M4+ quake (2.6x) over a spatially varying Poisson model during one month around the 2003 Tokachi-oki earthquake ([Zhuang 2011](https://doi.org/10.5047/eps.2010.12.010)).

| Study | Region, targets (input) | Update | Gain per quake | Reference |
|---|---|---|---|---|
| Kagan et al. 2010 | Global trenches, Mw 5.55+ (same) | Continuous, retrospective | 2.3x | Spatial Poisson |
| Kagan et al. 2010 | Global trenches, m 5.0+ (same) | Continuous, retrospective | 4.0x | Spatial Poisson |
| Zhuang 2011 | Japan, M4+ (same), one month | Daily | 2.6x | Spatial Poisson |
| Werner et al. 2011 | California, M3.95+ (M2+) | Daily | 6.0x | Time-independent map |
| Taroni et al. 2018 | Italy, M3.95+, prospective | Daily | About 20x ETAS, 3x STEP | Hazard-model reference |
| Helmstetter & Werner 2014 | California, M4+ (M2+) | Hourly / daily / 10-day | About 33-46x / 7-10x / 2.6-3.6x | Long-term forecast |
| Ours | 57 subduction zones, M6+ (M4.5+) | Weekly | 2.07x | Past-only map |
| Ours | Same | Continuous, 10 min / 1 h delay | 8.4x / 6.0x | Past-only map |
| Ours | Same | Continuous, instant | 11.8x | Past-only map |

### Why update speed dominates

Every study that varies the horizon finds skill falling steeply as a forecast ages, and that is also what drives our large multipliers. [Helmstetter & Werner 2014](https://doi.org/10.1785/0120130105) note that for horizons of a day or more their models' skill comes mostly from spatial information. [Werner et al. 2011](https://doi.org/10.1785/0120090340) point out that CSEP allowed one update per 24 hours while their model's full potential needed an update after every quake. Operational Italy already works that way: OEF-Italy issues new seven-day M4+ forecasts at midnight and immediately after each M3.5+ event ([Brehmer et al. 2024](https://doi.org/10.1785/0220240209)). Updating after every quake is therefore standard practice, not our innovation.

What limits it is the catalogue. [Kagan & Jackson 2011](https://doi.org/10.1111/j.1365-246X.2010.04857.x) note that immediate aftershocks usually die out before a daily update and that final catalogues take months to complete, and [Mizrahi et al. 2024](https://doi.org/10.1029/2023RG000823) report that the Italian system does not automatically correct the incompleteness that follows strong events. Our 10-minute and 1-hour delay results (8.4x and 6.0x) are the realistic operational figures; 11.8x requires each quake to enter a final-quality catalogue the moment it happens.

## Gains over ETAS itself

### Neural and machine-learning models

Against ETAS run on the same data, published machine-learning models gain little or nothing, which places our 1.039x in the normal range. FERN matched ETAS when trained on identical Japanese data and raised the information gain by about 0.1 bits per quake (4 to 12% in the authors' words) only after adding below-threshold events as input, with no uncertainty analysis ([Zlydenko et al. 2023](https://doi.org/10.1038/s41598-023-38033-9)). The EarthquakeNPP benchmark found that none of five neural point processes beat ETAS on California catalogues and judged them not yet suitable for practical forecasting ([Stockman et al. 2024](https://doi.org/10.48550/arXiv.2410.08226), published in TMLR in 2026). Deep-learning next-day maps for Southern California and Italy performed similarly to an ETAS benchmark, ahead on classification scores and behind on count errors ([Dervisi et al. 2025](https://doi.org/10.1186/s40623-025-02241-6)). RECAST beat a temporal ETAS only once training catalogues passed about 10,000 events ([Dascher-Cousineau et al. 2023](https://doi.org/10.1029/2023GL103909) (not read in full)).

Our combined upgrades (1.039x) and the earlier weekly boosted-tree correction (1.057x) are the same size as these, and they come with pre-registration and bootstrap intervals that most published comparisons lack.

| Approach | Gain per quake over ETAS | Evidence |
|---|---|---|
| FERN, identical data | About none | Zlydenko et al. 2023, no uncertainty given |
| FERN with sub-threshold input | About 0.1 bits (about 1.07x) | Zlydenko et al. 2023 |
| Five neural point processes | None beat ETAS | Stockman et al. 2024 |
| CNN and transformer maps | Similar to ETAS | Dervisi et al. 2025 |
| ETAS plus kernel-model average | 1.015x hourly, 1.026x daily | Helmstetter & Werner 2014 |
| Ours, final model vs ETAS, instant | 1.039x (1.003 to 1.074) | Pre-registered 2020 to 2026 test |

### Ensembles and kernel refinements

Averaging models helps a little, as our blend did (1.020x, CI 1.008 to 1.032). Averaging ETAS with a kernel model raised Helmstetter and Werner's gain by 1.5% at one hour and 2.6% at one day (my arithmetic from their table). In CSEP Italy, ensembles performed about as well as the best single model ([Taroni et al. 2018](https://doi.org/10.1785/0220180031)), and over 2005 to 2020 of OEF-Italy forecasts a regression-weighted ensemble had the best Poisson score while simple score averaging did not beat the best ETAS ([Brehmer et al. 2024](https://doi.org/10.1785/0220240209)). [Mizrahi et al. 2024](https://doi.org/10.1029/2023RG000823) sum this up: ensembles are seldom much better than their best member and seldom much worse.

Shaped rupture kernels behave the same way. Smoothing early aftershocks to give M5.5+ quakes an anisotropic kernel moved Werner et al.'s California gain only from 6.04 to 6.19, helping mainly in the first days of sequences ([Werner et al. 2011](https://doi.org/10.1785/0120090340)), much like our non-significant 1.005x for rupture lines.

## Reading the numbers

### Caveats on comparability

Three differences keep these comparisons loose. The reference differs: Helmstetter and Werner use a uniform model, Taroni et al. a hazard-model reference, Kagan et al. a retrospectively fitted Poisson model, and we use a map built only from past quakes, which can be weaker than an optimised map and so inflates gains over it. Magnitude thresholds differ: gains rise as the input catalogue reaches further below the targets, which is why the M4 California and Italy studies post the largest numbers. Testing differs: CSEP Italy was prospective on real-time data, while ours is pseudo-prospective on the final ComCat catalogue, though with pre-registration, a held-out 2020 to 2026 period and a 2005 to 2009 replication.

### Levers the literature supports

The literature points to data and latency, not new model classes, as the levers that move gains by multiples. Lower-magnitude input helped in every study here that tried it ([Werner et al. 2011](https://doi.org/10.1785/0120090340); [Helmstetter & Werner 2014](https://doi.org/10.1785/0120130105); [Nandan et al. 2021](https://doi.org/10.1140/epjst/e2020-000259-3); [Zlydenko et al. 2023](https://doi.org/10.1038/s41598-023-38033-9)), a magnitude-dependent Omori kernel beat standard ETAS globally ([Nandan et al. 2021](https://doi.org/10.1140/epjst/e2020-000259-3)), and shorter latency multiplies gains ([Helmstetter & Werner 2014](https://doi.org/10.1785/0120130105)). A 2026 review preprint calls ETAS the field's de facto null model, notes that the best RELM and CSEP performers are almost always ETAS variants, and finds no consistent validation of non-seismic precursors for operational use ([Zhuang & Sornette 2026](https://doi.org/10.48550/arXiv.2607.26918)).

Reaching 10x over the map at a realistic 1-hour delay needs about 1.7x more per quake than we have. No published model change over ETAS comes close to that, so the realistic route is denser catalogues below M4.5 (regional networks, machine-learning detection) combined with the magnitude-dependent kernel.

Coverage: The papers I read came to me as an automatic summary of their full text, not the text itself, so check an exact number against the paper before you reuse it; for Mizrahi et al. 2024 and Brehmer et al. 2024 only the first part of each long text came through. Preprints from the last few weeks may be missing; I can search arXiv directly if you need them.
