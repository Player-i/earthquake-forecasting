# Non-catalog data streams for M6+ subduction-zone forecasting: what carries information beyond catalogs and ETAS

Conventions: "gain" = exp(mean log-likelihood difference per target event); "nats" = natural-log units. Our reference points converted: ETAS over a smoothed map 6x = 1.79 nats; catalog-learnable extra 1.2x = 0.18 nats; big models on unseen years 1.05x = 0.05 nats; target 50x = 3.91 nats, i.e. 3.73 nats beyond the 1.2x already found. Every conversion marked "computed" is my arithmetic on published numbers, not a published result.

## 1. Which non-catalog data streams have published, quantified forecasting gains over seismicity-only models, and how strong is that evidence?

### Takeaway
Only one non-catalog stream has prospective, likelihood-scored gains: geodetic strain rate used as a long-term spatial covariate (GEAR1-type multiplicative hybrids). Those gains are small and depend on the region: about +0.5 nats per earthquake in New Zealand, but about 1.0 nats per earthquake worse than a regional smoothed-seismicity model in California. No short-term stream (GNSS transients, slow slip, tremor, b-value, TEC, GRACE, dv/v) has a published prospective information gain. The best-quantified time signal is slow-slip phase modulation of M5+ rates off NE Japan (2.0-2.8x declustered rate ratio, retrospective). Under simple assumptions it is worth roughly 0.06-0.12 nats per event.

### Cited Findings

#### A. Geodetic strain rate and interseismic coupling (long-term, spatial)
- GEAR1 forecasts global shallow (<=70 km) seismicity from a log-linear, multiplicative combination of a strain-rate forecast and a smoothed-seismicity forecast. It was calibrated on 2005-2012 data and has been tested prospectively in CSEP since 1 Oct 2015. From 1 Oct 2015 to 7 Sep 2017, observed earthquakes were consistent with GEAR1, and GEAR1 was more informative than either parent model alone. The tectonic forecasts failed to anticipate the observed spatial distribution, mainly because they were "over-localized" (Strader et al. 2018, SRL 89(4):1262-1271). I read the abstract only. The magnitude threshold is garbled on the page (apparently M>=5.767), and the abstract page gives no IG values. [Bristol Research Portal](https://research-information.bris.ac.uk/en/publications/prospective-evaluation-of-global-earthquake-forecast-models-two-y/); [GEAR1 (Bird et al. 2015), USGS record, title only](https://pubs.usgs.gov/publication/70197947)
- Bayona et al. 2023 (The Seismic Record 3(2):86-95, doi:10.1785/0320230006) ran prospective CSEP T-tests at M>=4.95 from 1 Jan 2014 to 1 Jan 2022. **California, 38 targets:** the regional HKJ model (adaptively smoothed M2+ seismicity) beat GEAR1 by about 1.0 per earthquake. **New Zealand, 47 targets:** GEAR1 was the most informative model, about 0.5 per earthquake better than the 2002 NZ hazard model and PPE. **Italy, 11 targets:** only RI (~0.7) and HRSS-CSI (~0.6) were significantly more informative than GEAR1. The paper gives no strain-only or subduction-specific results. [GFZ pubman PDF](https://gfzpublic.gfz-potsdam.de/pubman/item/item_5022638_1/component/file_5022659/5022638.pdf)
- Bayona et al. (EGU21-8775, abstract) tested 16 multiplicative hybrids (Rhoades et al. 2014) and 6 RELM forecasts against HKJ in California, 1 Jan 2011 to 31 Dec 2020, with 40 M>=4.95 targets. None of the hybrids was significantly more informative than HKJ. The authors attribute this to the 2016 Hawthorne swarm and four Ridgecrest events falling into two bins, which a Poisson likelihood handles poorly. [EGU21-8775](https://meetingorganizer.copernicus.org/EGU21/EGU21-8775.html)
- Mizrahi et al. 2024 (Rev. Geophys. 62, e2023RG000823) say multiplicative hybrids built on strain and fault slip rates "have shown mixed results" prospectively. They can beat their components globally (Strader et al. 2018), but may not regionally. The strain-rate components of New Zealand's long-term model have been questioned for their long-term correlation with earthquakes. [Massey Research Online PDF](https://mro.massey.ac.nz/bitstreams/de753755-3a46-4783-bda8-cef42d60bd47/download)
- For the 2025 Mw 8.8 Kamchatka earthquake, an asperity-agnostic GNSS locking model finds a locked region whose slip deficit since the 1952 Mw 9.0 is comparable in moment to the 2025 release. Smaller clustered asperities coincide with the 2025 initiation zone, and slip in both 1952 and 2025 maps onto high locking probability. Shallow slip in 2025 was lower than inferred for 1952 (Periollat & Funning 2026, doi:10.1029/2026GL121826; the journal is inferred from the DOI; abstract only). [eScholarship](https://escholarship.org/uc/item/98p1b899)

#### B. Slow-slip rate modulation from repeating earthquakes (months to years)
- Uchida et al. 2016 (Science 351:488-492, doi:10.1126/science.aad3108) used 6,126 repeating earthquakes in 1,515 sequences, spanning up to 28 years, off NE Japan. They found quasi-periodic slow slip with periods of 1-6 yr (3.0 +/- 0.1 yr offshore Sanriku, 2.7 +/- 0.6 yr near-shore). Slip rate swings between 0 and 290% of the long-term 7.4 cm/yr. [Uchida et al. 2016, author PDF](https://www.aob.gp.tohoku.ac.jp/~uchida/paper/2016Science.pdf)
- M>=5 earthquakes were 6.2x more frequent in the positive-slip phase offshore (194 events) and 3.3x near-shore (68 events). After declustering, the offshore ratio stays at 2.0-2.8, but the near-shore ratio drops to about 1.2. The excess decays when the assumed period moves about +/-0.15 yr from the best fit. Extrapolating the sinusoid back to 1930 shows M>=5 clustering in positive phases until about 1945. Repeater activity accelerates a few days before M>=5, M>=6 and M>=7 mainshocks. The analysis is retrospective, and p-values appear only in a figure. [Uchida et al. 2016, author PDF](https://www.aob.gp.tohoku.ac.jp/~uchida/paper/2016Science.pdf)
- The authors say probabilistic forecasts "can be improved by explicitly considering cyclic loading-rate changes" and that real-time slow-slip monitoring could help time-dependent hazard estimates. [Uchida et al. 2016, author PDF](https://www.aob.gp.tohoku.ac.jp/~uchida/paper/2016Science.pdf)

#### C. Months-scale transients before specific M7+ events (seafloor geodesy, GNSS)
- Cruz-Atienza et al. 2025 (Sci. Adv. 11(37), doi:10.1126/sciadv.adu8259) used 5.4 yr (2017-2024) of ocean-bottom tilt and pressure plus GNSS and InSAR in Guerrero. They observed the first shallow slow slip events (SSEs) seen in Mexico. One began near the trench in early 2021 and migrated toward the 2021 Mw 7.0 Acapulco hypocenter over about 5-6 months, and one gauge recorded a ~3 cm water-column change in the 3 months before the earthquake. Near-trench "slab-pull surges" lasting 4-8 months preceded three regional M7+ earthquakes. The authors caution that Coulomb estimates have limited short-term predictive power and that seismicity bursts alone are not necessarily precursors. The claim rests on n = 3. [PMC full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC12422193)
- Bedford et al. 2020 (Nature, doi:10.1038/s41586-020-2212-1) found that onshore GNSS stations reversed toward the trench and back over several months, across a region of ~1,000 km, before both the 2010 Mw 8.8 Maule and 2011 Mw 9.0 Tohoku earthquakes. Each rupture came shortly after the second reversal. With n = 2, the authors make no forecasting claim, say it "remains to be seen" whether reversals will precede the next great earthquake, and note that the Chilean network is sparse. I read the press release only. [GFZ press release](https://www.gfz.de/en/press/news/details/does-accelerated-subduction-precede-great-earthquakes)

#### D. Hours-scale GNSS acceleration (Bletery & Nocquet 2023)
- Bletery & Nocquet (Science 381:297-301, doi:10.1126/science.adg2565) stacked 3,026 high-rate GPS time series, projected onto the expected precursory slip at the hypocenter, over the 48 h before 90 Mw>=7 earthquakes. They report an exponential slip acceleration lasting about 2 h before rupture. I read the abstract only. [IRD record](https://www.documentation.ird.fr/hor/fdi:010090123); [EGU24-9961 abstract (5-min sampling)](https://meetingorganizer.copernicus.org/EGU24/EGU24-9961.html)
- They claim no event-level skill: current networks lack the coverage and precision to detect precursory slip for individual earthquakes. Bürgmann's Science perspective says it is "not clear whether such slow-slip accelerations are distinctly associated with large earthquakes." [EurekAlert release, 20 Jul 2023](https://www.eurekalert.org/news-releases/995803)
- The claim is contested; question 2 has the details.

#### E. ML-enhanced catalogs and foreshocks (catalog-derived, but not ComCat)
- Trugman & Ross 2019 (GRL 46:8772-8781, doi:10.1029/2019GL083725): in an enhanced southern California catalog, 72% of M4+ mainshocks were preceded by foreshocks, and the ability to find them is tied to the completeness magnitude (Mc). [Eos editor highlight](https://eos.org/editor-highlights/most-southern-california-mainshocks-follow-foreshocks)
- van den Ende & Ampuero 2020 (GRL, doi:10.1029/2019GL086224) reassessed that result. 15 of 46 mainshocks (33%) are preceded by significantly elevated rates. After accounting for temporal fluctuations in the background, 18% of the foreshock sequences remain unexplained. Most earthquakes show no detectable foreshock sequence, even in a highly complete catalog (abstract). [KAB library DOAJ record](https://library.kab.ac.ug/Record/doaj-art-df5cf03d888e4bab80f60fb61a1d5307/Description)
- Moutote et al. 2021 (GRL 48(7), e2020GL091757): of 53 mainshocks, 10 had foreshock activity significantly above ETAS. Only 3 of those 10 were mainshock-specific anomalies with high predictive power once recurring anomalies were accounted for (abstract). [DHI Paris catalog record](https://katalog.dhi-paris.fr/vufind/Record/NLM327664924/Description)
- Mancini et al. 2022 (JGR Solid Earth 127, e2022JB025202) tested catalogs of the 2016-17 Central Italy sequence. They ranged from 73,009 events (real-time, Mc 2.3) to 900,058 events (deep learning, Mc 0.2), with 809-1,088 M3+ targets over 6 months depending on the catalog.
  - No CRS model built on an enhanced catalog significantly beat the one built on the real-time catalog (losses <= 0.9 IG units).
  - ETAS built on enhanced catalogs beat real-time ETAS when validated against one enhanced catalog, but ranked slightly worse against the deep-learning catalog.
  - IG rose as the minimum triggering magnitude dropped from M5 to about M2, then plateaued, with no gain at M1.
  - The enhanced catalogs came out years after the sequence.
  
  [PMC full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC9787792)
- Mizrahi et al. 2024 summarize the ML forecasting work. Temporal neural point processes (Stockman et al. 2023; Dascher-Cousineau et al. 2023) beat ETAS, especially when trained on more events. Google's FERN "performed slightly better than the ETAS model" (Zlydenko et al. 2023). An earlier deep-learning aftershock model (DeVries et al. 2018) was no more informative than a far simpler parameterization (Mignan & Broccardo 2019). [Massey PDF](https://mro.massey.ac.nz/bitstreams/de753755-3a46-4783-bda8-cef42d60bd47/download)

#### F. b-value and the Foreshock Traffic Light System (FTLS)
- The FTLS (Gulia & Wiemer 2019, Nature, doi:10.1038/s41586-019-1606-4) flags a likely larger event when post-mainshock b falls below the background b, and an ordinary aftershock sequence when b rises. Per the authors' 2021 comment, its empirical base was 31 sequences in Gulia et al. (2018) plus three in the 2019 paper. Mc is found by maximum curvature with fixed offsets: background Mc - 0.2, aftershock Mc + 0.2, plus 0.2 per time bin. No information gain has been published. [Gulia & Wiemer 2021 comment, author draft](https://cris.unibo.it/bitstream/11585/854900/4/Text_Gulia_WIemer_final_draft_with_figures.pdf); [2019 paper, ETH Research Collection (not readable)](https://research-collection.ethz.ch/bitstream/handle/20.500.11850/371470/3/s41586-019-1606-4.pdf)
- Gulia et al. (EGU24-6097, abstract) evaluated a real-time FTLS version pseudo-prospectively, and in real time where possible, on 2016-2024 sequences. The abstract gives no counts of hits, false alarms or misses. [EGU24-6097](https://meetingorganizer.copernicus.org/EGU24/EGU24-6097.html)
- Mizrahi et al. 2024 say the FTLS needs further testing before it can become probabilistic forecasts. [Massey PDF](https://mro.massey.ac.nz/bitstreams/de753755-3a46-4783-bda8-cef42d60bd47/download)

#### G. Ionospheric total electron content (TEC)
- Heki & Enomoto 2013 (JGR Space Phys. 118:6618-6626, doi:10.1002/jgra.50578) report enhancements before every M>=8.5 earthquake since 2004 except 2005 Nias, which was masked by plasma bubbles. The events are 2004 Sumatra-Andaman, 2007 Bengkulu, 2010 Maule, 2011 Tohoku and 2012 North Sumatra, plus that event's Mw 8.2 aftershock. They found anomalies before 2 of 5 M8.0-8.5 events and none below Mw 8. The Tohoku anomaly began about 40 min before the earthquake.
  - The authors concede the anomaly is "within the natural variability" under high geomagnetic activity, and write: "we cannot prove this particular preseismic TEC enhancement to be an earthquake precursor."
  - Their chance-coincidence estimate, (1/3)^5 < 0.5%, rests on an assumed 1-in-3 chance per event that is never derived.
  
  [Hokkaido eprints PDF](https://eprints.lib.hokudai.ac.jp/repo/huscap/all/54787/jgra50578.pdf)
- Cullen et al. 2024 (arXiv 2401.01773, preprint) used TEC data from 2000-2020. They find no significant, consistent global anomaly in the 24 h before earthquakes. Regional anomalies pass Wilcoxon tests at p <= 0.01: a median of -0.5 TECU 3-8 h before events in Japan, and up to +2 TECU 7-10 h before events in South America. No hit or false-alarm rates are given. [arXiv](https://arxiv.org/abs/2401.01773)

#### H. GRACE gravity
- Panet et al. 2018 (Nature Geoscience) reported months of gravity changes before Tohoku. Wang & Bürgmann describe it as a gravity-gradient anomaly about four months before the earthquake. I did not read the original. [Eos research spotlight](https://eos.org/research-spotlights/months-of-gravity-changes-preceded-the-tohoku-earthquake); [Earth Magazine](https://www.earthmagazine.org/article/gravity-changes-portended-2011-tohoku-earthquake/)
- Wang & Bürgmann 2019 (GRL 46(13):7323-7332, doi:10.1029/2019GL082682) found the proposed precursor "not statistically unique either in time or in space" (details in question 2). [eScholarship PDF](https://escholarship.org/content/qt425458jq/qt425458jq.pdf)

#### I. Ambient-noise seismic velocity (dv/v)
- Chaves & Schwartz 2016 (Sci. Adv. 2, e1501289) studied the 2012 Mw 7.6 Nicoya earthquake. Velocity dropped coseismically by ~0.4% at 1-3 s (upper ~5 km) and 0.4-0.6% at 3-10 s (~5-15 km), and the deeper drop built up over months. They report no change before the earthquake and make no forecasting claim. [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC4730859)
- Rivet et al. 2011 (GRL 38, L08308), "Seismic evidence of nonlinear crustal deformation during a large slow slip event in Mexico": title only, not read. [ADS](https://ui.adsabs.harvard.edu/abs/2011GeoRL..38.8308R)
- InSAR: no forecasting-skill study was found. Its only role in the sources above is as one input to joint slip inversions (Cruz-Atienza et al. 2025). [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC12422193)

#### J. Community assessments
- The ICEF report (Jordan et al. 2011, Ann. Geophys. 54(4), doi:10.4401/ag-5350) states: "The search for diagnostic precursors has not yet produced a successful short-term prediction scheme." Short-term probabilities can vary by orders of magnitude but "typically remain low in an absolute sense (< 1% per day)," and models should be under continuous prospective testing against established long-term forecasts. [Annals of Geophysics](https://www.annalsofgeophysics.eu/index.php/annals/article/view/5350)
- Mizrahi et al. 2024: searches for precursory signals have not yet yielded findings applicable to forecasting, and current models fail to forecast future large earthquakes with high probability. Only prospective evaluations are rigorous enough to assess skill. [Massey PDF](https://mro.massey.ac.nz/bitstreams/de753755-3a46-4783-bda8-cef42d60bd47/download)

### Inferences
- **Uchida ratios in nats (computed).** I used a two-phase model with equal phase durations (my assumption).

  | Rate ratio | Information gain | Multiplicative gain |
  |---|---|---|
  | 6.2x (raw offshore) | 0.29 nats | 1.34x |
  | 3.3x (raw near-shore) | 0.15 nats | 1.16x |
  | 2.0-2.8x (declustered offshore) | 0.06-0.12 nats | 1.06-1.12x |
  | 1.2x (declustered near-shore) | 0.004 nats | ~1.00x |

  ETAS already captures clustering, so the declustered values bound the increment over ETAS. That is about 2-3% of the 3.9-nat target, in the best-instrumented zone on Earth.
- **Bayona IGs as gains (computed).** +0.5 nats = 1.65x (GEAR1 over NZ long-term models). -1.0 nats means GEAR1 was 2.72x worse than HKJ in California. These are long-term spatial gains against other long-term maps, not gains over ETAS. Geodesy helped where catalogs are short or sparse (NZ) and lost where a dense M2+ catalog exists (California).
- **Mancini IGs as gains (computed).** The <=0.9 IG-unit losses are factors of up to 0.41x. Relocation-only effects were 0.78x to 1.42x, which shows how sensitive scores are to the choice of validation catalog.
- **Where vs when.** Geodesy has shown information about where large ruptures go and how big they get (GEAR1, Kamchatka). No stream has shown prospective information about when.

### Gaps
- No published prospective information gain over ETAS was found for any slow-slip, tremor, GNSS-transient, TEC, GRACE, dv/v, InSAR or b-value covariate.
- The original Gulia & Wiemer 2019 classification counts were not retrieved (the Nature page failed to load), and the EGU24 abstract on 2016-2024 FTLS performance gives no numbers.
- Obara & Kato 2016, Kato & Ben-Zion 2021 and Masci et al. (TEC critiques) were not retrieved in this pass. Kamogawa & Kakinami 2013 is known only through Heki & Enomoto's description.
- **Full text read (through fetch summaries):**
  - Bletery & Nocquet 2025 Seismica
  - Uchida et al. 2016
  - Heki & Enomoto 2013
  - Wang & Bürgmann 2019
  - Gulia & Wiemer 2021 comment
  - Bayona et al. 2023
  - Chaves & Schwartz 2016
  - Bradley & Hubbard blog post (not peer reviewed)
- **Partial full text:**
  - Mancini et al. 2022 (~82% of the text)
  - Cruz-Atienza et al. 2025 (~54%)
  - Mizrahi et al. 2024 (~52%: characters 0-100k and 250k-350k)
- **Abstract, landing page or press release only:**
  - Bletery & Nocquet 2023 (and EGU24-9961)
  - Hirose et al. 2024
  - Wang et al. 2026
  - Trugman & Ross 2019
  - van den Ende & Ampuero 2020
  - Moutote et al. 2021
  - Dascher-Cousineau et al. 2020 and their reply
  - Strader et al. 2018
  - Bayona EGU21
  - Gulia et al. EGU24
  - ICEF 2011
  - Cullen et al. 2024
  - Lasocki et al. 2026
  - Periollat & Funning 2026
  - Oryan et al. 2026
  - Bedford et al. 2020
  - All data portals
- **Title only:**
  - Gulia & Wiemer 2019
  - Panet et al. 2018
  - Eisenbeis & Occhipinti
  - Rivet et al. 2011
  - GEAR1 (Bird et al. 2015)

## 2. Which precursor claims failed to replicate, and why (multiple testing, retrospective selection, noise)?

### Takeaway
None of the headline geophysical precursors has replicated prospectively.
- **TEC (Heki 2011) and GRACE (Panet et al. 2018):** each has a specific published artifact explanation. For TEC it is the choice of reference curve under geomagnetic activity. For GRACE it is correlated errors plus a selection step that kept only anomalies overlapping the coseismic signal. Similar anomalies also occur at random times and places.
- **GNSS 2-hour precursor (Bletery & Nocquet 2023):** unresolved rather than refuted.
  - It vanishes under common-mode filtering, and three events carry 39% of its weight.
  - Tilt data at Tohoku put an upper bound on it.
  - A Kahramanmaraş test attributed a similar signal to processing, but that article is marked retracted.
  - The authors' 2025 update with 109 events strengthens the stack statistic but concedes the signal is not robust.
- **Foreshocks in enhanced catalogs:** "prevalence" shrinks from 72% of mainshocks to 3 of 53 once ETAS clustering is modeled.
- **b-value traffic light:** outcomes flip with analyst choices.

### Cited Findings

#### GNSS 2-hour precursor (Bletery & Nocquet 2023)
- **Bradley & Hubbard (Earthquake Insights blog, 26 Jul 2023, not peer reviewed).** They reran the original code with each earthquake's common-mode noise (the mean of sites >200 km away) in place of the data. That reproduced the "hockey stick," an M6.4-equivalent rise in the global stack. They attribute the apparent precursor to the three largest-amplitude common-mode series happening to rise before their mainshocks. An earlier post showed that removing common-mode noise eliminates the signal. [Earthquake Insights](https://earthquakeinsights.substack.com/p/update-on-apparent-gps-detection)
- **Bletery & Nocquet 2025, the formal response (Seismica 3(2), doi:10.26443/seismica.v3i2.1383, published 2 Jan 2025).** Data: NGL 5-min series within 500 km of each event, 48 h windows.
  - The weights are concentrated: 2010 Baja California 18.9%, Tohoku 7.3%. Removing the three heaviest events removes 28% of observations and 39.3% of the weight, and the signal "strongly weakens."
  - On 31 events with >=10 stations beyond 200 km, removing the translational common mode makes the signal vanish, and the common mode alone gives a similar exponential-like shape.
  - They argue that common-mode filtering also removes real signal, citing a synthetic test in which it performed poorly.
  
  [Seismica PDF](https://seismica.library.mcgill.ca/article/download/1383/1746/12939)
- **Same paper, significance and robustness tests.**
  - The observed stack statistic r = 1.82 is reached in 0.3% of random noise windows. A second statistic, n = 23, is reached in 0.8%. Both together occur in 0.03% (100,000 draws each).
  - Shuffling Green's functions gives r >= 1.79 in 6.5% of permutations (8% when Tohoku is excluded).
  - r peaks at the true source location, with no comparable signal for sources shifted 100 km. It stays >= 1.5 only for rake perturbations within 30 degrees.
  - Foreshocks would need to sum to about Mw 6.3 (or 5.6) in the final 2 h to explain the signal.
  - The authors withdraw an earlier Tohoku-specific periodicity claim.
  
  [Seismica PDF](https://seismica.library.mcgill.ca/article/download/1383/1746/12939)
- **Same paper, update and stated limits.**
  - Extending the stack to 109 events and 5,015 stations (adding 2021 Honshu, 2023 Kahramanmaraş and 2024 Noto) gives r = 2.1, or 2.46 with a 3 h window.
  - The 1 h 50 min moving window is "arbitrary."
  - Only one GNSS solution (NGL) was used; independent processing is needed. The stack cannot resolve individual events, and the authors call the question open.
  - Their abstract puts the chance that common-mode noise alone produces the signal at "well below 1%."
  
  [Seismica PDF](https://seismica.library.mcgill.ca/article/download/1383/1746/12939); [Seismica landing page](https://seismica.library.mcgill.ca/article/view/1383)
- **Hirose et al. 2024 (GRL, June 2024).** Stacked tiltmeter records, independent of GNSS, show no acceleration-like deformation in the 2 h before Tohoku. Any preslip was below 5.0 x 10^18 N m. [DOAJ record](https://doaj.org/article/27f70f2e575d4c4b90c788ddcc716c52)
- **Wang et al. 2026 (Earthquake Research Advances 6(1), 100392), 2023 Kahramanmaraş, 24 high-rate GNSS stations.** Single-day kinematic processing produced a several-hour accelerating signal that vanished with continuous multi-day processing. The authors argue that concatenating daily solutions creates day-boundary artifacts. **Caution:** the journal page's change history says the article "has been retracted" and also mentions a correction, so check its status before citing. [HEP journal page](https://journal.hep.com.cn/era/EN/10.1016/j.eqrea.2025.100392)
- Mizrahi et al. 2024 call the claim controversial and say follow-up work suggests common-mode GPS errors may explain it. [Massey PDF](https://mro.massey.ac.nz/bitstreams/de753755-3a46-4783-bda8-cef42d60bd47/download)
- **Attribution correction.** The suggested source "Bradley and Hubbard 2024, Seismica" does not appear to exist as such. The Seismica paper on this question is the Bletery & Nocquet 2025 reply, and its page describes the criticisms (Bradley & Hubbard 2023a,b blog posts; Bürgmann 2023; Voosen 2023) as informal rather than published peer-reviewed rebuttals. [Seismica landing page](https://seismica.library.mcgill.ca/article/view/1383)

#### Ionospheric TEC (Heki 2011)
- Kamogawa & Kakinami 2013, as summarized by Heki & Enomoto, argue that assuming a tsunami-generated ionospheric hole and fitting a reference curve to day-long TEC series under active geomagnetic conditions creates false precursors. Astafyeva et al. 2013 read the post-quake drops as the negative phase of N-waves. Heki & Enomoto respond with vertical TEC, an ionosonde, and geomagnetic declination records that also change about 40 min before, but they concede the variability problem. [Hokkaido eprints PDF](https://eprints.lib.hokudai.ac.jp/repo/huscap/all/54787/jgra50578.pdf)
- Eisenbeis & Occhipinti, "The TEC Enhancement Before Seismic Events Is an Artifact" (HAL insu-03590069): title only, because the full text was blocked. A search listing suggests JGR Space Physics, doi:10.1029/2020JA028733 (unverified). [BVB catalog record](https://bvbvf1.bib-bvb.de/vufind/PrimoRecord/cdi_hal_primary_oai_HAL_insu_03590069v1)
- A global test of 2000-2020 data found no consistent anomaly (Cullen et al. 2024, preprint). [arXiv](https://arxiv.org/abs/2401.01773)

#### GRACE gravity (Panet et al. 2018)
- Wang & Bürgmann 2019 ran significance tests on the GRACE gradients:
  - At the claimed point P1 a preseismic change is significant at 99.8%, against 12.3% at control point P2.
  - But transients are also more than 98% significant at all six Japanese test points, and more than 99% significant at eight distant points worldwide (residuals above 2x the RMS).
  - Sliding the window month by month gives equally significant anomalies at random times and places.
  - Another processing center's solution (CSR RL06) gives a different pattern.
  - The original wavelet analysis kept only anomalies that overlapped coseismic offsets, which likely produced the apparent uniqueness. Correlated GRACE errors, or hydrological, atmospheric or oceanic signals, are the likely sources.
  
  [eScholarship PDF](https://escholarship.org/content/qt425458jq/qt425458jq.pdf)

#### b-value Foreshock Traffic Light System
- **Dascher-Cousineau, Lay & Brodsky 2020 (SRL 91(5):2843-2850).**
  - Ridgecrest showed elevated risk during the Mw 6.4 sequence, but the onset of the Mw 7.1 sequence was ambiguous. The result "depends strongly on expert judgment," and Monte Carlo sampling of reasonable choices "most often results in ambiguous warning levels."
  - Puerto Rico had significant b drops both before and after its Mw 6.4 that had not recovered by 12 Feb 2020.
  
  [NSF PAR](https://par.nsf.gov/biblio/10197709)
- **Gulia & Wiemer 2021 comment (SRL 92(5):3251-3258).** With their settings, Ridgecrest after the M7.1 is green (+26%) rather than orange (about -10%), and Puerto Rico is green (+30%) rather than red. The differences come from the completeness offsets (+0.4 vs +0.2) and the window used to select the fault plane (1 h vs 24 h). They call for fully prospective, CSEP-style testing. The reply (SRL 92(5):3259-3264) argues that 4 of the 6 deviations Gulia & Wiemer claimed did in fact conform to the 2019 criteria. [Author draft (unibo)](https://cris.unibo.it/bitstream/11585/854900/4/Text_Gulia_WIemer_final_draft_with_figures.pdf); [NSF PAR (reply)](https://par.nsf.gov/biblio/10323501)

#### Foreshocks in enhanced catalogs
- The share shrinks as clustering is modeled. Trugman & Ross 2019 find 72% of mainshocks preceded by foreshocks. van den Ende & Ampuero 2020 find 33% with elevated rates and 18% of sequences unexplained. Moutote et al. 2021 find 10 of 53 above ETAS and only 3 of 53 mainshock-specific with high predictive power. [Eos](https://eos.org/editor-highlights/most-southern-california-mainshocks-follow-foreshocks); [KAB record](https://library.kab.ac.ug/Record/doaj-art-df5cf03d888e4bab80f60fb61a1d5307/Description); [DHI record](https://katalog.dhi-paris.fr/vufind/Record/NLM327664924/Description)

#### Months-scale claims resting on n = 2-3
- Bedford et al. 2020 (2 events) and Cruz-Atienza et al. 2025 (3 events) have not been tested out of sample. [GFZ](https://www.gfz.de/en/press/news/details/does-accelerated-subduction-precede-great-earthquakes); [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC12422193)
- Retrospective "preparatory process" narratives are still being written after the 2025 Kamchatka Mw 8.8. Lasocki et al. 2026 (arXiv 2610.13696, preprint) track catalog-based damage indices over seven 2014-2025 episodes and make no forecasting claim. [arXiv](https://arxiv.org/abs/2610.13696)

### Inferences
- The failures share five modes:
  1. **Coherent noise that stacking amplifies** instead of averaging out (GNSS common mode, possible day-boundary jumps).
  2. **Analyst degrees of freedom:** the GNSS window length, the TEC reference curve, the FTLS Mc offsets and fault-plane window, GRACE wavelet filtering, and Uchida's best-fit period.
  3. **No measured base rate** of "anomalies" in non-earthquake windows (TEC, and GRACE until Wang & Bürgmann).
  4. **Tiny samples and heavy-tailed weights:** 2-6 events in several claims, and 3 events carrying 39% of the GNSS stack weight.
  5. **Retrospective selection** of events and windows.
- **Tilt bound vs claimed moment (computed).** Hirose's Tohoku tilt bound of 5.0 x 10^18 N m is Mw 6.40. The ~Mw 6.3 that Bletery & Nocquet associate with the stacked signal is 3.5 x 10^18 N m, just below the bound. The tilt test therefore cannot exclude a precursor of that size at Tohoku. The decisive tests are still independent processing and new events.
- Our null result for slow slip in Sumatra fits this literature. Links between slow slip and later mainshocks are documented case by case, retrospectively, in dense networks (NE Japan repeaters, Guerrero seafloor geodesy). None has shown general, transferable lead times.

### Gaps
- As of Dec 2026, no independent, peer-reviewed reprocessing of the full 90- or 109-event GNSS stack with a non-NGL solution was found.
- It is unclear whether the retraction notice on Wang et al. 2026 covers the whole article.
- The Masci et al. TEC critiques and Kamogawa & Kakinami 2013 were not read directly.

## 3. What global coverage and public access exist for each stream, and what would it cost to assemble them for 57 subduction zones?

### Takeaway
Every stream is free to download, but only GNSS (NGL), global-ionosphere-map TEC and GRACE are global, and the coverage that matters (near the megathrust, offshore) is concentrated in Japan, Cascadia, Mexico, Chile and New Zealand, plus a few others. Curated coupling models exist for 21 margins, so roughly 36 of the 57 zones would need new inversions or proxies. Effort and volume:
- **Days to weeks, GB scale:** daily GNSS and coupling models.
- **Under 1 TB:** 5-min GNSS.
- **Tens to hundreds of TB and months of processing:** ambient noise and InSAR, for streams with no shown forecasting value.

### Cited Findings
- **Nevada Geodetic Laboratory (NGL).** It asks users to cite Blewitt, Hammond & Kreemer 2018 (Eos). Products:
  - 24 h solutions with final orbits (2-week latency) and with rapid orbits (24 h latency).
  - Rapid 5-min solutions (24 h latency).
  - .tenv3 time series and MIDAS velocities in IGS20 and plate frames.
  - A database of potential step discontinuities.
  
  Solutions go back to 1999, and IGS14 solutions were frozen at 24 Aug 2024. The fetched page states no total station count (it mentions 12,552 stations in a 2020 water-vapour dataset and >6,000 global stations in a 2026 study) and no license. [NGL](http://geodesy.unr.edu/)
- **Station density near large events.** The 2025 stack update used 5,015 NGL stations within 500 km of 109 Mw>=7 events: 695 for Noto 2024 and 355 for Tohoku. Weights were dominated by Baja California 2010 (18.9%) and Tohoku (7.3%). [Seismica PDF](https://seismica.library.mcgill.ca/article/download/1383/1746/12939)
- **Coupling Cloud (Oryan et al. 2026, Seismica 5(1), doi:10.26443/seismica.v5i1.2314).**
  - Holds >96 kinematic coupling models from 55 publications across 21 subduction margins.
  - Formats: surface coupling as NetCDF, interface geometry as VTU, metadata as YAML, with uncertainty estimates; all downloadable.
  - The models differ in method and inputs. Combining eight full-margin Cascadia models reveals along-strike patterns that no single model shows.
  
  [Seismica](https://seismica.library.mcgill.ca/article/view/2314); [Coupling Cloud portal](https://couplingcloud.ucsd.edu/)
- **COMET LiCSAR (Sentinel-1).**
  - Coverage started with the Alpine-Himalayan belt and is being extended to tectonic and volcanic areas globally.
  - New interferograms are available "within 2 weeks of acquisition," with bulk download through CEDA.
  - Processing capacity is limited, and COMET projects get priority. Copernicus data terms apply.
  - Storage moved to a new system in Oct 2025.
  
  [COMET-LiCS portal](https://comet.nerc.ac.uk/comet-lics-portal/)
- **PNSN tremor.** A continuously updated tremor map with downloads, covering episodic tremor and slip from British Columbia to northern California. [PNSN](https://pnsn.org/tremor)
- **Slow Earthquake Database (Univ. of Tokyo project).** Covers slow earthquakes plus related swarms and repeating earthquakes. The old page is no longer maintained and points to eqdb.sakura.ne.jp. Terms: non-commercial use, no redistribution. Downloads are capped at about 60,000 events in the simplest format or 10,000 with full details. [Slow earthquake DB page](http://www-solid.eps.s.u-tokyo.ac.jp/~sloweq/)
- **Seafloor and borehole observables.** Mexican ocean-bottom tilt and pressure (Cruz-Atienza et al. 2025) and Japanese tiltmeters (Hirose et al. 2024) exist only in specific regions. [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC12422193); [DOAJ](https://doaj.org/article/27f70f2e575d4c4b90c788ddcc716c52)
- **GRACE.** Results depend on the processing center (CNES/GRGS RL03-v1 vs CSR RL06). [eScholarship PDF](https://escholarship.org/content/qt425458jq/qt425458jq.pdf)
- **ML catalogs.** The enhanced Italian catalogs came out years after the sequence. Real-time production is expected through cloud workflows such as QuakeFlow. [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC9787792)

### Inferences
- **Coverage by stream across the 57 zones (my assessment, not sourced zone by zone).**
  - *Daily GNSS:* nominally global. Useful near-trench resolution exists in perhaps a third of the zones, with the dense networks in Japan, Cascadia, Mexico, Chile and New Zealand. The stack weights above support this concentration.
  - *5-min GNSS:* the same stations. NGL's 24 h latency means hours-scale signals can only be tested after the fact, never used at our 1 h reporting delay.
  - *Coupling:* 21 margins are curated. The others need inversions from MIDAS velocities, which is feasible where there is onshore GNSS. Island arcs without forearc land (for example Tonga-Kermadec and the Marianas) are poorly constrained.
  - *SSE and tremor catalogs:* a handful of zones.
  - *InSAR:* onshore only, so it mostly misses the offshore megathrust.
  - *Global-ionosphere-map TEC:* global but coarse.
  - *GRACE:* global but monthly, with resolution of hundreds of km.
- **Order-of-magnitude volumes (computed).** My assumptions: about 5,000 GNSS stations with 12 yr records each; 570 broadband stations (10 per zone) over 10 yr; about 300 Sentinel-1 frames over 10 yr at ~4 GB per SLC.
  - NGL daily tenv3: ~4 GB.
  - NGL 5-min series: ~0.6 TB.
  - 30 s RINEX for slant TEC (5,000 stations, 20 yr): ~55 TB.
  - Global ionosphere maps (20 yr): ~4 GB.
  - Continuous waveforms for dv/v: ~16 TB at 20 samples/s, ~80 TB at 100 samples/s.
  - Sentinel-1 SLC archive: ~360 TB. LiCSAR products are far smaller where they exist.
- **Effort ranking (my estimate).**
  - Days to weeks: Coupling Cloud ingest plus NGL daily series plus MIDAS velocities.
  - Days, where catalogs exist: SSE and tremor catalogs.
  - Weeks: replicating the 5-min GNSS stack (published code was rerun by critics).
  - Weeks to months: new coupling inversions for the remaining zones.
  - Months plus cluster compute: dv/v and InSAR time series.

### Gaps
- NGL's total station count and per-zone counts were not obtained.
- NISAR (L-band, launched 2025) and Sentinel-1C/D status were not checked in this pass.
- No single global slow-slip catalog was found, and the World Tremor Database was not checked.
- "Megathrust locking encoded in subduction landscapes" (2024) may offer a geomorphic proxy for locking where geodesy is sparse. Title only, not read. [PMC](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11051668/)

## 4. Which streams could plausibly add the most information per target quake, and how would they be fed into a rate model?

### Takeaway
Ranked by plausible information per M6+ target:
1. **Coupling and slip deficit** as a background (and magnitude) covariate. Perhaps a few tenths of a nat where good models exist, but it can hurt if the map is over-localized.
2. **Slow-transient covariates** (GNSS transients, slow-slip moment rate, tremor rate, repeater slip rate) in instrumented zones. Roughly 0.05-0.3 nats on those zones' targets, by analogy with Uchida.
3. **Lower-Mc regional or ML catalogs** in dense zones: small.
4. **Hours-scale GNSS:** unknown, and not detectable event by event.
5. **TEC, GRACE and dv/v:** essentially zero on current evidence.

A magnitude-mix argument explains the ceiling: M7+ events are only ~10% of M6+ targets, so even a perfect 2 h warning for every M7+ adds only ~0.84 nats when averaged over all M6+ targets.

### Cited Findings
- GEAR1's log-linear, multiplicative combination of strain-rate and smoothed-seismicity forecasts is the tested template for covariate-weighted backgrounds. Tectonic forecasts alone were over-localized. [Bristol](https://research-information.bris.ac.uk/en/publications/prospective-evaluation-of-global-earthquake-forecast-models-two-y/)
- Uchida et al. recommend accounting for cyclic loading-rate changes and monitoring slow slip in real time. [Uchida PDF](https://www.aob.gp.tohoku.ac.jp/~uchida/paper/2016Science.pdf)
- Mancini et al.: IG rises as the minimum triggering magnitude falls to about M2, then plateaus. Grids finer than 2 km (~500 m) may be needed to use tiny events. [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC9787792)
- Mizrahi et al.:
  - Neural point processes can use small, incomplete events from ML catalogs and adapt to catalog nonstationarity.
  - Coulomb rate-and-state models show skill comparable to ETAS but remain clustering models that do not encode the next earthquake's magnitude.
  
  [Massey PDF](https://mro.massey.ac.nz/bitstreams/de753755-3a46-4783-bda8-cef42d60bd47/download)
- In Kamchatka, the slip-deficit moment accumulated since 1952 is comparable to the 2025 Mw 8.8 moment. [eScholarship](https://escholarship.org/uc/item/98p1b899)
- Cruz-Atienza et al. say continuous seafloor tilt monitoring "could prove invaluable" for identifying precursory processes. [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC12422193)
- If the stacked GNSS signal is real, it carries spatial and mechanism information: it peaks at the true location and at rakes within 30 degrees. [Seismica PDF](https://seismica.library.mcgill.ca/article/download/1383/1746/12939)

### Inferences
- **Magnitude-mix dilution (computed, b = 1 assumed).**
  - M>=7 events are 10% of M6+ targets, M>=8 are 1%, and M>=8.5 are 0.3%.
  - To average 3.91 nats per M6+ target while M6-7 events get only the catalog's 0.18 nats, each M>=7 event would need 37.5 nats (each M>=8 event, 373 nats).
  - A perfect 2 h warning for every M7+, against a constant annual rate, is worth 8.4 nats on those events but only 0.84 nats (2.3x) averaged over all M6+.
  - A perfect 40 min TEC-style warning for M>=8.5 averages 0.03 nats (1.03x).
  - Precursors claimed only for great earthquakes therefore cannot move this metric much. It is dominated by M6-7 events, for which no non-catalog precursor has been claimed.
- **Alarm equivalence (computed).** I used IG = h ln(h/tau) + (1-h) ln((1-h)/(1-tau)), where h is the share of targets caught and tau is the share of time under alarm, assuming the alarm is independent of what ETAS already knows.

  | Hit rate h | Alarm time share tau | Alarm hours per zone-year | Gain |
  |---|---|---|---|
  | 0.95 | 1.3% | ~116 | 50x |
  | 0.8 | 0.4% | ~35 | 50x |
  | 0.5 | 0.01% | ~0.9 | 50x |
  | 0.5 | 1% | ~88 | 5x |
  | 0.3 | 1% | ~88 | 2.2x |

  No stream has shown anything close to the 50x rows.
- **How to feed each stream into the model (my recommendations; fit on training years and score on our held-out years).**
  1. *Coupling and slip deficit (Coupling Cloud where available, otherwise own inversions).* Use a GEAR1-style background: mu(x) proportional to mu_smooth(x)^(1-w) * [coupling(x) * v_plate(x)]^w, normalized, with w fitted. Smooth the coupling map to avoid over-localization. Add the slip-deficit moment accumulated since the last great earthquake as a covariate on the magnitude distribution (for example the corner magnitude of a tapered Gutenberg-Richter law) for M7+.
  2. *GNSS transients (NGL daily).* For each zone, compute trailing-window (7, 30, 90 d) transient strain or interface-projected displacement after removing the MIDAS trend, steps and seasonal terms. Compute it both with and without common-mode filtering, since that choice is contested. Enter it as mu(x,t) = mu(x) * exp(gamma * s(x,t)) and fit gamma by maximum likelihood.
  3. *Slow-slip, tremor and repeater catalogs.* Either treat aseismic moment rate as an extra triggering source (its own productivity and lag kernel inside ETAS), or use a cycle-phase covariate where slow slip is periodic (Uchida).
  4. *ML or regional catalogs.* Lower the triggering magnitude to about M2 where they exist. Mancini's plateau suggests no benefit below that.
  5. *b-value and foreshock features.* Add as covariates in the conditional intensity. Expect a small effect.
  6. *5-min GNSS stack statistic.* Use only in pseudo-prospective, pre-registered tests, because of NGL's 24 h latency. Even with real-time GNSS, a 2 h lead leaves at most about 1 h at our 1 h reporting delay.
  7. *TEC, GRACE and dv/v.* Test only as low-prior nulls, with base-rate controls in non-earthquake windows.

### Gaps
- No published study was found that feeds slow-slip or tremor rates into ETAS and scores held-out likelihood. The Uchida-based numbers above are my conversions, not measurements.
- How much ETAS's background already absorbs coupling-like spatial structure in each zone is unknown until tested.

## 5. What is the strongest realistic path toward much larger gains, given this evidence?

### Takeaway
The published evidence does not support 50x (3.9 nats) per M6+ target from any public non-catalog stream. Coupling-weighted backgrounds, slow-transient covariates and better regional catalogs, stacked together, plausibly give something like 1.2-2x over ETAS, concentrated in a few instrumented zones. Gains much larger than that would need a nucleation signal detectable for individual M6-7 events, and that would take near-source, low-latency instruments (seafloor geodesy, borehole strain and tilt) that are neither public nor global. With public data, the highest-value bet is a pre-registered test of the GNSS stack signal using independent processing, extended down to M6-7.

### Cited Findings
- The ICEF report says no diagnostic precursor has produced a successful short-term prediction scheme, and short-term probabilities typically stay below 1% per day. [Annals of Geophysics](https://www.annalsofgeophysics.eu/index.php/annals/article/view/5350)
- Mizrahi et al. note that current models fail to forecast large earthquakes with high probability, which is why physics, precursors and ML are being explored, and that only prospective evaluation is rigorous. They recommend open data and code so an ETAS benchmark can be standardized. [Massey PDF](https://mro.massey.ac.nz/bitstreams/de753755-3a46-4783-bda8-cef42d60bd47/download)
- Bletery & Nocquet list what is needed to settle their claim: independent GNSS processing, ICA or variational Bayesian ICA filtering, regular stack updates, tests on smaller events, and micro-seismicity analysis near the sources. Their 2023 abstract adds that better measurement precision and station density could make the phase detectable and monitorable. [Seismica PDF](https://seismica.library.mcgill.ca/article/download/1383/1746/12939); [IRD](https://www.documentation.ird.fr/hor/fdi:010090123)
- Two processing-independent checks already exist: the tilt bound at Tohoku (no signal, preslip < 5.0 x 10^18 N m) and the Kahramanmaraş processing-artifact result, whose retraction status is unclear. [DOAJ](https://doaj.org/article/27f70f2e575d4c4b90c788ddcc716c52); [HEP](https://journal.hep.com.cn/era/EN/10.1016/j.eqrea.2025.100392)
- Dense regional catalogs beat the geodetic hybrid in California (by about 1.0 nats per earthquake), and geodesy won only in New Zealand (by about 0.5). [GFZ PDF](https://gfzpublic.gfz-potsdam.de/pubman/item/item_5022638_1/component/file_5022659/5022638.pdf)
- Seafloor tilt and pressure offer the most direct view of shallow slow slip near the trench, but the published evidence covers 3 events in one region. [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC12422193)

### Inferences
- **A realistic program, in order of expected value per effort.**
  - (a) Build "ETAS + X" with X = coupling-weighted background + GNSS transient index + slow-slip and tremor terms. Keep the parameter count small to avoid the overfitting we already saw (6x on training years, 1.05x on unseen years). Score per zone on held-out years. Expect about 1.1-1.5x overall, more in Japan, Cascadia, Mexico and New Zealand.
  - (b) Run a pre-registered GNSS stack test.
    - Freeze the window, weights and common-mode handling before looking at new data.
    - Use a second GNSS solution, not only NGL.
    - Add events from 2024-2026 (for example the 2025 Mw 8.8 Kamchatka earthquake).
    - Extend to M6-7 to see whether the signal scales.
    
    A positive result would still be a stack-level signal, not usable event by event, until signal-to-noise improves severalfold.
  - (c) Where physics allows large gains, measure them separately rather than averaging them away. Examples: zone-specific conditional gains during active slow-slip transients, spatial and magnitude targeting of M7+ by slip deficit, and alarm-type scores.
- **The ceiling.** The 50x per M6+ target is out of reach on present evidence. M6-7 events dominate the metric, and no non-catalog stream has shown information about their timing. A credible stretch goal is about 2x over ETAS overall, with larger gains in a few zones during active transients.

### Gaps
- No published estimate was found of the combined gain from several non-catalog covariates in one model.
- No public, real-time, high-rate GNSS product covering all subduction zones was identified; NGL's 5-min product has 24 h latency.
- Recent work on ML applied to continuous seismic or geodetic data to infer slow-slip state (for example Rouet-Leduc-type studies) was not retrieved in this pass.
