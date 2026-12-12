# Forecasting volcanic eruptions, landslides and material failure as analogues for earthquake forecasting

Tags used below: [FT] = read in full or nearly in full via fetch; [AB] = abstract or abstract-level summary only (several abstracts were read through the OpenAlex API and are cited by DOI); [SEC] = secondary source (journalism or Wikipedia), use with caution. All nats and "x" conversions in the Inferences sections are my own arithmetic from the cited numbers, not numbers stated in the sources. Web search returned links only (no snippets), so every claim below comes from a fetched page.

## Q1. What forecasting skill do volcano and landslide early-warning systems achieve (hit rate, false alarms, lead time, probability gain)?

### Takeaway
The best-quantified eruption forecasts are short-term machine-learning (ML) systems at Whakaari, New Zealand. They catch 5 to 6 of 7 eruptions while in alert 4 to 8.5% of the time, with an 8 to 15% chance of eruption per 48-h alert. Converted to our metric, that is only about 3 to 11x per eruption over a flat background, from 7 eruptions and with designer bias the authors acknowledge. Successful forecasts made by observatory staff rather than models (Pinatubo 1991, Mount St Helens 1980-82, Kilauea 2018, Axial 2015) relied on escalating, directly observed unrest, with days to weeks of lead time. Landslide inverse-velocity forecasts work during accelerating (tertiary) creep, with minutes to days of lead time, but they are rarely issued before the event.

### Cited Findings
**Whakaari ML: Dempsey et al. 2020, Nature Communications, doi:10.1038/s41467-020-17375-2 [FT]**
- Data: one broadband station (WIZ), about 1 km from the vents, 1 Jan 2011 to 1 Jan 2020. Four 10-min series: RSAM, DSAR, MF (4.5-8 Hz) and HF (8-16 Hz). Automated tsfresh features over 48-h windows; the paper is internally inconsistent on the count (Results say 706, Methods say 759). Five eruptive episodes containing 7 eruptions. - [Dempsey et al. 2020](https://pmc.ncbi.nlm.nih.gov/articles/PMC7367339)
- Model: an ensemble of 100 decision trees trained on undersampled data with a 48-h look-forward window. An alert is raised when at least 80 of 100 trees vote "eruption"; the forecast updates every 10 min. - [Dempsey et al. 2020](https://pmc.ncbi.nlm.nih.gov/articles/PMC7367339)
- Validation: each eruptive period is left out in turn (pseudo-prospective), with one month either side held out. The authors say this is "strictly speaking, hindcasting". A separate retraining test emulated operation from 2013 onward. - [Dempsey et al. 2020](https://pmc.ncbi.nlm.nih.gov/articles/PMC7367339)
- Results at threshold 0.8:
  - 5 of 7 eruptions anticipated (4 of 5 episodes); missed: 27 Apr 2016 and 8 Oct 2013.
  - Lead times: 16 h (Aug 2012), 75 h (Aug 2013), 7 h (3 Oct 2013), 70 h (11 Oct 2013) and 17 h (9 Dec 2019). The abstract says "at least four hours" for 2019, so the two figures differ.
  - 58 alerts covering 8.5% of the 9 years; 5 of the 58 contained eruptions, so the eruption probability during an alert was 8.6%.
  - MCC 0.2-0.4 depending on threshold.
  - [Dempsey et al. 2020](https://pmc.ncbi.nlm.nih.gov/articles/PMC7367339)
- Results at threshold 0.93: 26 alerts covering 2.5% of the time, about 15% eruption probability per alert; the 3 Oct 2013 eruption is also missed. - [Dempsey et al. 2020](https://pmc.ncbi.nlm.nih.gov/articles/PMC7367339)
- Random alert allocation would need about 70% of the time in alert to match the ensemble's success rate. - [Dempsey et al. 2020](https://pmc.ncbi.nlm.nih.gov/articles/PMC7367339)
- Overfitting example: a hand-picked two-feature model looked far better in-sample (12 alerts over 55 days, 50% eruption probability during alert, 6 of 7 eruptions caught). The authors say its prospective performance is "likely to be very poor". - [Dempsey et al. 2020](https://pmc.ncbi.nlm.nih.gov/articles/PMC7367339)
- Expert elicitation for comparison: 8-14% probability of eruption in the four weeks from 2 Dec 2019 (50th-84th percentile range). This is not the same quantity as a 48-h alert probability. - [Dempsey et al. 2020](https://pmc.ncbi.nlm.nih.gov/articles/PMC7367339)
- Failure modes stated by the authors:
  - The 2016 event was a hydrothermal explosion with no clear precursors, and data-driven models detect only precursors similar to past ones.
  - Designer bias: the classifier, data source and 48-h windows were optimized on the available data.
  - Dependence on a single station, and possible data leakage.
  - [Dempsey et al. 2020](https://pmc.ncbi.nlm.nih.gov/articles/PMC7367339)

**Whakaari follow-ups (2022-2025)**
- Dempsey et al. 2022, Bull. Volcanol. [AB]:
  - An optimized warning system anticipated 6 of 7 eruptions with 14 warning days per year. The probability of eruption was about 8% in 48 h during a warning, described as about 126x background.
  - A second model with isotonic calibration, applied pseudo-prospectively to the 48 h before the December 2019 eruption, reached up to about 400x background.
  - Skill was benchmarked against the 2011-2019 average rate.
  - [Dempsey et al. 2022](https://doi.org/10.1007/s00445-022-01600-5)
- Ardid et al. 2022, Nature Communications [AB]: a seismic amplitude-ratio precursor (DSAR-type) rises for days before eruptions across 18 well-recorded eruptions. For Whakaari 2019 it appears about a week before the eruption. The abstract's exact timing wording was ambiguous in the summary I read. - [Ardid et al. 2022](https://doi.org/10.1038/s41467-022-29681-y)
- Stix et al. 2024, Volcanica [AB]: banded tremor sequences that began weeks before the 9 Dec 2019 eruption "hindcast" it to within 10.2 h (95% range 2.8 days), at least a week ahead. A similar sequence hindcast the 27 Apr 2016 eruption to within 2.61 h (2.2-day range). Both are retrospective. - [Stix et al. 2024](https://doi.org/10.30909/vol.07.01.153164)
- Behr et al. 2025, GRL [AB]: a Bayesian network combining tremor, earthquake rate, CO2, SO2 and H2S. Probabilities rose months to weeks before three explosive eruptions (2013-2019), and the network tolerates sensor outages. - [Behr et al. 2025](https://doi.org/10.1029/2024GL112029)

**Multi-volcano ML: Ardid et al. 2025, Nature Communications, doi:10.1038/s41467-025-56689-x [FT, about 95% of text]**
- Data and method:
  - 41 eruptions at 24 volcanoes, about 73 years of combined seismic record.
  - About 164 pre-eruptive 48-h windows against more than 50,000 non-eruptive windows, balanced by downsampling.
  - Features: RSAM (2-5 Hz), MF, HF and DSAR, with over 700 tsfresh features per stream, selected by Mann-Whitney U tests with a 5% false-discovery-rate cut (Benjamini-Yekutieli).
  - Random forest with up to 200 trees.
  - Validation: leave-one-volcano-out for "generalized" models and leave-one-eruption-out for "tailored" models. Pseudo-prospective only.
  - [Ardid et al. 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC11861682/)
- Results (AUC, area under the ROC curve):

  | Model | Whakaari | Bezymianny | Copahue | Mean |
  |---|---|---|---|---|
  | Tailored | 0.89 | 0.77 | 0.96 | 0.87 |
  | Generalized | 0.96 | 0.75 | 0.93 | 0.84 |
  | RSAM-6h benchmark | | | | 0.69 |

  Pooled generalized models (magmatic, phreatic, world) reached 0.80-0.81. - [Ardid et al. 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC11861682/)
- Data scarcity: models trained on 1-2 volcanoes gave AUC 0.35-0.65. Performance saturates at AUC above 0.8 beyond about 8 volcanoes (figure caption) or about 12 (text); the paper is internally inconsistent. - [Ardid et al. 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC11861682/)
- Failures and caveats:
  - The 2011 Cordón Caulle eruption was missed entirely, and Ontake had "a high rate of false positives".
  - "it would be premature to claim such a model is good enough for operational use."
  - Generalized models "can only complement, not replace" monitoring.
  - No lead times, false-alarm rates or fractions of time in alert are reported.
  - [Ardid et al. 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC11861682/)

**Named volcano cases forecast by observatory staff**
- Pinatubo 1991 [FT, USGS/PHIVOLCS "Fire and Mud" chapter on hazard assessments and warnings]:
  - Unrest: rumbling and steaming in Aug 1990; explosions and new steaming vents on 2 Apr 1991.
  - 3 Apr: precautionary evacuation within 10 km (about 5,000 Aetas).
  - Five-level alert scheme from 13 May.
  - Level 3 on 5 Jun ("possible within 2 weeks"); Level 4 on 7 Jun ("possible within 24 hours"); Level 5 on 9 Jun, raised after a false pyroclastic-flow sighting.
  - 14,500 US personnel moved from Clark Air Base on 10 Jun. Large explosive eruptions from 12 Jun; climactic eruption 15 Jun.
  - Lead times before the climax: about 10 days (Level 3), 8 days (Level 4) and 6 days (Level 5).
  - "More than 60,000 people heeded warnings ... more than 20,000 escaped certain death". Eruption deaths were 200-300, about 180 of them from roofs collapsing.
  - Criteria: SO2 rose from about 500 t/d on 13 May tenfold over two weeks, then dropped suddenly on 5 Jun, which was cited as a reason to raise the alert. Also shallow and long-period seismicity, tremor, and "accelerating ground deformation".
  - [USGS Fire and Mud chapter](https://pubs.usgs.gov/pinatubo/punong2/)
- Pinatubo, different scope [SEC]: Quanta (May 2026) gives more than 800 deaths, mostly from roofs collapsing under wet ash. It quotes Mike Poland: the warnings were "more like educated guesses than weather forecasts". - [Quanta Magazine 2026](https://www.quantamagazine.org/will-we-ever-be-able-to-forecast-volcanic-eruptions-like-weather-20260508/)
- Mount St Helens 1980-82, Swanson et al. 1983, Science, doi:10.1126/science.221.4618.1369 [AB]:
  - 13 eruptions predicted between June 1980 and Dec 1982.
  - Most were predicted tens of minutes to a few hours ahead; the last seven (from mid-April 1981) 3 days to 3 weeks ahead.
  - Precursors: seismicity, deformation of the crater floor and lava dome, and gas emissions to a lesser extent.
  - The abstract reports no false alarms either way.
  - [USGS Pubs record](https://pubs.usgs.gov/publication/70011192)
- Kilauea 2018, Neal et al. 2019, Science [AB]:
  - Timeline: Pu'u 'O'o collapsed 30 Apr; lower East Rift Zone fissures opened 3 May; M6.9 earthquake 4 May.
  - Scale: about 6.8 km of fissures, effusion above 100 m3/s, 35.5 km2 of lava; summit collapse energy equivalent to Mw 4.7-5.4 events.
  - "careful monitoring and historical observation enabled successful forecasting of the hazardous events". No hit or false-alarm statistics are given.
  - [Neal et al. 2019](https://doi.org/10.1126/science.aav7046)
- Axial Seamount 2015, Nooner & Chadwick 2016, Science [AB]: eruptions are "inflation-predictable", triggered at a critical magmatic pressure. The 2015 eruption was forecast from the inflation pattern; magma supply rose fourfold over 2011-2015. - [Nooner & Chadwick 2016](https://doi.org/10.1126/science.aah4666)
- Biggs et al. 2014, Nature Communications [FT] (InSAR survey of 540 volcanoes; 198 with an 18-year record, 1992-2010):
  - 18-year record: 25 of 54 deforming volcanoes (46%) erupted, and about 6% of non-deforming volcanoes erupted. PPV 0.46, NPV 0.94, positive likelihood ratio about 4 ("strong" evidence).
  - Pre-eruptive deformation only: PPV 0.31, NPV 0.92.
  - 3-year window: PPV 0.28 (95% CI 0.20-0.36), NPV 0.95.
  - PPV is lower for rhyolite/dacite (0.17) and rift settings (0.13).
  - The paper says "deformation alone... should not be considered a strong diagnostic of imminent eruption".
  - [Biggs et al. 2014](https://pmc.ncbi.nlm.nih.gov/articles/PMC4409635)
- Acocella et al. 2024, Nature Reviews Earth & Environment [AB]:
  - Closed-conduit eruptions give stronger signals, "often detected months in advance".
  - Open-conduit eruptions give signals "often detected only minutes in advance"; semi-open conduits potentially "days in advance".
  - The way forward is "merging physics-based models with real-time data assimilation".
  - [Acocella et al. 2024](https://www.nature.com/articles/s43017-023-00492-z)
- Quanta 2026 [SEC]:
  - J. Johnson: "Only 50% of volcanic unrest that looks like it's going to be an eruption ends up in an eruption."
  - M. Ripepe: Stromboli and Etna can be forecast to erupt within hours.
  - Kilauea and Reykjanes teams can track magma well enough to predict where lava will emerge; T. Winder calls such precision "relatively unusual".
  - Most volcanoes erupt only once every few decades.
  - [Quanta 2026](https://www.quantamagazine.org/will-we-ever-be-able-to-forecast-volcanic-eruptions-like-weather-20260508/)

**Landslides**
- Intrieri, Carlà & Gigli 2019, Earth-Science Reviews [FT, about 86% of text]: Table 2 compiles roughly 50 applications of empirical time-of-failure methods. Fukuzono's inverse-velocity method is "by far the most used and simple approach". "seldom applications involved predictions that were made before the event". No prospective success rate is reported. - [Intrieri et al. 2019 (PDF)](https://flore.unifi.it/retrieve/e398c37e-4b5f-179a-e053-3705fe0a4cff/Intrieri%20et%20al%20ESR%202019.pdf)
- Same review, method behaviour:
  - Voight's exponent alpha is "usually close to 2", while the constant A "spans over 4 orders of magnitude".
  - Inverse velocity is sensitive to noise at small velocities.
  - The methods assume tertiary creep, and "abrupt decelerations can disturb predictions".
  - A straight inverse-velocity trend (alpha = 2) is associated with brittle first-time failures.
  - [Intrieri et al. 2019](https://flore.unifi.it/retrieve/e398c37e-4b5f-179a-e053-3705fe0a4cff/Intrieri%20et%20al%20ESR%202019.pdf)
- Same review, cases:
  - Preonzo (Switzerland): forecasts applied before the event (Loew et al. 2017; Sättele et al. 2016).
  - Ruinon: alert thresholds set at 30, 15 and 7 days before failure.
  - Marano 2018: ground-based InSAR inverse-velocity fit with R2 = 0.95.
  - Xinmo/Maoxian 2017 (more than 100 casualties): not forecast; only claimed retrospectively to have been forecastable from satellite data.
  - Vajont: used for alpha values only, not forecast prospectively.
  - [Intrieri et al. 2019](https://flore.unifi.it/retrieve/e398c37e-4b5f-179a-e053-3705fe0a4cff/Intrieri%20et%20al%20ESR%202019.pdf)
- Same review, lead times and empirical rules:
  - Small rock failures were predicted "minutes or tens of minutes in advance" (Carlà et al. 2017a).
  - In a coal-mine dataset of 40 failures, an acceleration ratio a3h/a24h of about 7 signalled failure within about 3 h, but the cases "likely shared similar geological conditions".
  - Zavodni & Broadbent K = 7.21 (SD 2.11), from 6 failures.
  - [Intrieri et al. 2019](https://flore.unifi.it/retrieve/e398c37e-4b5f-179a-e053-3705fe0a4cff/Intrieri%20et%20al%20ESR%202019.pdf)
- Same review, false alarms:
  - Threshold approaches are "generally more conservative" and "more prone to false alarms".
  - Use "more than one method" and decide on "the average or safest prediction".
  - Manconi & Giordan: issue forecasts only when "CCORR > 75%".
  - Strain thresholds of 0.1%, 0.6% and 1% (Brox & Newcomen).
  - [Intrieri et al. 2019](https://flore.unifi.it/retrieve/e398c37e-4b5f-179a-e053-3705fe0a4cff/Intrieri%20et%20al%20ESR%202019.pdf)
- Blatten 2025 timeline [SEC, Wikipedia citing Swiss authorities and media]:
  - Signs of instability 14 May; 92 people evacuated 17 May; about 300 residents of Blatten and Ried ordered out 19 May.
  - Glacier flow 0.5-0.8 m/day (22 May), 4-4.5 m/day (24 May), about 10 m/day (27 May).
  - Main collapse 28 May at 15:24 (seismic equivalent M3.1).
  - One death, a shepherd outside the evacuation zone; about 90% of the village buried.
  - No failure-time forecast was published; the area was not on the Valais hazard map; press argued the evacuation zone was too small.
  - [Wikipedia: 2025 Blatten glacier collapse](https://en.wikipedia.org/wiki/2025_Blatten_glacier_collapse)
- Blatten 2025, peer-reviewed analyses (2026) [AB]:
  - GRL: unsupervised ML on 20 days of continuous seismic data separates three event clusters (rockfall versus sliding); seismic activity accelerated over the final about 2 days; retrospective, with no inverse-rate forecast. First author Esfahani per Wikipedia. - [GRL 2026](https://doi.org/10.1029/2025GL121175)
  - Communications Earth & Environment: accelerating rockfalls and minor glacier collapses over about two weeks before failure; total volume about 9.3 million m3. - [CEE 2026](https://doi.org/10.1038/s43247-026-03983-1)
  - JRMGE: a domino-style cascade, with a rock collapse of about 5.5e6 m3 followed by a release of about 8.3e6 m3 of ice and debris; speeds above 50 m/s; 4.2 km runout. - [JRMGE 2026](https://doi.org/10.1016/j.jrmge.2026.05.005)
- Brienz/Brinzauls 2023 [SEC, Wikipedia citing NYT, BBC, SRF and others]:
  - The slope moves about 1.5 m/yr, with upper parts at 3-10 m/yr.
  - Fewer than 100 residents were evacuated on 9 May 2023, when geologists expected about 2 million m3 to collapse. A Cambridge researcher expected the collapse "within a week to 24 days"; the date and basis of that forecast are not stated.
  - A rockfall on the night of 15-16 June 2023 stopped just before the village, with no building damage.
  - Re-evacuation was ordered in Nov 2024 (91 residents) over fear of about 5 million m3.
  - [Wikipedia: Brienz/Brinzauls](https://en.wikipedia.org/wiki/Brienz/Brinzauls)

### Inferences
- **Binary-alarm results in our metric.** The metric is the exp of the mean log-likelihood gain per target event, here against a constant-rate background. With h = fraction of events inside alarms and tau = fraction of time in alarm, mean gain = h ln(h/tau) + (1-h) ln((1-h)/(1-tau)).

  | System | h | tau | Mean gain (nats) | Gain (x) |
  |---|---|---|---|---|
  | Dempsey 2020, threshold 0.8 | 5/7 | 0.085 | 1.19 | 3.3 |
  | Dempsey 2020, threshold 0.93 (assuming 4/7 caught) | 4/7 | 0.025 | 1.44 | 4.2 |
  | Dempsey 2022 optimized system | 6/7 | 14/365 | 2.39 | 10.9 |
  | Biggs 2014 deformation as a binary indicator, 18 yr (approx. counts: 25/54 deforming and ~9/144 non-deforming erupted) | | | 0.48 | 1.6 (per erupting volcano) |

  For the threshold-0.8 row, the rate inside alarms is 8.4x background and outside alarms 0.31x.
- **Reference points from our setup.** ETAS versus the smoothed map is ln 6 = 1.79 nats. The 50x target over ETAS is 3.91 nats, which is about 5.7 nats (about 300x) over the smoothed map. The best documented ML eruption forecaster therefore gains, per eruption over a flat background, about what ETAS already gains over the map (3-11x). That figure comes from 7 eruptions with designer bias the authors acknowledge.
- **Headline gains are peaks, not averages.** "126x" and "400x" in Dempsey 2022 are probability ratios inside alarms (peaks), not mean per-event gains, and should not be compared with our per-quake gain.
- **Base-rate check on Dempsey 2022 (flag for the writer).** 7 eruptions in 9 years is about 0.43% per 48 h, so 8% / 0.43% is about 19x, not 126x. The paper's background must be defined differently, or the abstract summary is off; the full text is needed.
- **The volcano baselines ignore clustering.** Whakaari eruptions cluster (three in Oct 2013, six events in April 2016 per Dempsey 2020), so a self-exciting baseline would capture part of the reported skill. I found no volcano study that benchmarks against a Hawkes/ETAS-type eruption model.
- **What the staff-led successes share.** Long, escalating, directly observed unrest (SO2, shallow seismicity, deformation); staged alert levels with explicit time windows; and cheap protective action relative to the loss. Pinatubo's Level 4 "within 24 hours" (7 Jun) was exceeded by about 5 days before the large eruptions (12 Jun). Strict time-window scoring would call that a miss, but it was a success for the decision.
- **Landslides.** Prospective landslide forecasts are mostly made at slope scale with direct displacement measurement (radar, ground-based InSAR), and lead times run from minutes to weeks. Blatten 2025 shows that an evacuation days ahead worked without any failure-time forecast; the remaining error was in the footprint (runout), not the timing.

### Gaps
- Poland & Anderson 2020 (JGR review): the full text could not be fetched (site errors), so its compilation of successes and failures is not used. USGS listing: https://pubs.usgs.gov/publication/70211342
- No numbers retrieved for classic false alarms (Guadeloupe 1976, Rabaul 1983-85, Campi Flegrei 1982-84) or failures (Nevado del Ruiz 1985, Ontake 2014). No global statistics on alert-level hit and false-alarm rates were retrieved (for example Winson et al. 2014).
- Kilauea 2018 forecast performance is not quantified beyond the abstract's claim. For Etna and Stromboli early warning, only the journalistic claim "within hours" is available.
- Bingham Canyon 2013, Xintan 1985 and Preonzo 2012: no outcome details retrieved beyond table entries in Intrieri et al.
- The outcome of later Axial Seamount forecasts was not checked.
- The background definition behind Dempsey 2022's "126x" is unresolved.

## Q2. Why are volcanoes and slopes more forecastable than earthquakes? When have accelerating precursors been seen before earthquakes, and how robust is that?

### Takeaway
Volcanoes and slopes expose their loading, or the failing body itself, to direct measurement: inflation, gas, tremor, slope displacement. Failure is usually preceded by a long, escalating, observable acceleration. Earthquakes lack an observable driver, and their nucleation zone may be under 1 m. Accelerating seismicity before large quakes has been reported retrospectively in stacked data (Bouchon 2013: 67% of interplate M≥6.5 events), but cascade triggering can largely reproduce it. Against ETAS, only 10 of 53 Southern California mainshocks show anomalous foreshocks, and only 3 of those are specific to the mainshock. Accelerating moment release (AMR) failed rigorous tests. No precursor has passed prospective testing (ICEF 2011).

### Cited Findings
- Observable driver at volcanoes: Axial's eruptions trigger at a critical inflation level, which made a 2015 forecast possible [AB]. - [Nooner & Chadwick 2016](https://doi.org/10.1126/science.aah4666)
- Closed-conduit systems give signals months in advance; open-conduit systems only minutes [AB]. - [Acocella et al. 2024](https://www.nature.com/articles/s43017-023-00492-z)
- Limits even at volcanoes: what triggers magma reservoir failure is still not understood, and the governing equations apply only once an eruption has begun [SEC]. - [Quanta 2026](https://www.quantamagazine.org/will-we-ever-be-able-to-forecast-volcanic-eruptions-like-weather-20260508/)
- Deformation is not a strong diagnostic of eruption (PPV 0.46). - [Biggs et al. 2014](https://pmc.ncbi.nlm.nih.gov/articles/PMC4409635)
- Slopes: methods need tertiary creep, and abrupt decelerations disturb them. - [Intrieri et al. 2019](https://flore.unifi.it/retrieve/e398c37e-4b5f-179a-e053-3705fe0a4cff/Intrieri%20et%20al%20ESR%202019.pdf)
- Bouchon et al. 2013, Nature Geoscience, doi:10.1038/ngeo1770 [FT]:
  - Data: North Pacific catalogs (southern Taiwan to northern Japan; western Alaska to northern Mexico), completeness about M2.5, 1999-2011, M≥6.5 mainshocks shallower than 50 km.
  - 62 mainshocks: 31 interplate (22 subduction, 9 transform) and 31 intraplate.
  - 67% of interplate sequences versus 23% of intraplate show accelerating seismicity with a probability above 70% that it is not due to chance. Seismic moment release increases before 25 of 31 interplate events.
  - In the last 4 days, the largest event falls within the final 8 h in 42% of interplate versus 16% of intraplate sequences.
  - Control window (1 year to 6 months before): only 23% of interplate sequences reach the threshold.
  - Stacked curves: a small increase about 2 months before, a more pronounced one about 20 days before, then acceleration about 2 days and again a few hours before.
  - The authors' ETAS Monte Carlo concluded that clustering "contributes little".
  - Caveats: six interplate sequences without a trend are not shown; some contamination by aftershocks; detection depends on network density; and whether such accelerations also occur without a large mainshock is unresolved.
  - [Bouchon et al. 2013 (PDF)](https://www.isterre.fr/IMG/pdf/ngeo1770.pdf)
- Felzer, Page & Michael 2015, Nature Geoscience 8:82-83, doi:10.1038/ngeo2358 [AB]: they agree the interplate data contain more foreshocks. They argue the cascade model explains the stacked acceleration: time lags follow the inverse power law common to all aftershock sequences, which produces "an apparent acceleration when stacked". - [USGS record](https://pubs.usgs.gov/publication/70192297)
- Trugman & Ross 2019, GRL [AB]: in a high-resolution Southern California catalog (2008-2017), 72% of M≥4 mainshocks were preceded by seismicity significantly elevated over the local background. Foreshock sequences lasted days to weeks, median 16.6 days. - [Trugman & Ross 2019](https://doi.org/10.1029/2019GL083725)
- Moutote et al. 2021, GRL [AB]: tested against an ETAS model, only "10/53 mainshocks" show significantly elevated foreshock activity. "3/10" of those anomalies are mainshock-specific "with high predictive power". The authors conclude that non-cascading anomalies are relatively uncommon. - [Moutote et al. 2021](https://doi.org/10.1029/2020GL091757)
- Hardebeck, Felzer & Michael 2008, JGR [AB]:
  - With improved tests (California and Nevada M≥6.5, 1950-2006; Sumatra 2004), the AMR hypothesis is statistically insignificant.
  - "Spurious cases of AMR can arise from fitting data" when the time window, area or magnitude range is optimized.
  - "future AMR-like observations must include complete tests against synthetic catalogs".
  - [Hardebeck et al. 2008](https://doi.org/10.1029/2007JB005410)
- ICEF (Jordan et al. 2011), Annals of Geophysics 54(4) [AB]: "The search for diagnostic precursors has not yet produced a successful short-term prediction scheme". Short-term probabilities "may vary over orders of magnitude" but "typically remain low in an absolute sense (< 1% per day)". - [ICEF report](https://www.annalsofgeophysics.eu/index.php/annals/article/view/5350)
- Bletery & Nocquet 2025, Seismica 3(2), doi:10.26443/seismica.v3i2.1383 [AB]:
  - A defence of their 2023 Science claim of accelerating slow slip in stacked GPS data before M≥7 quakes.
  - They acknowledge that correcting for network common-mode noise makes the signal vanish, but argue the filter may remove a tectonic signal.
  - They put the chance that common-mode noise produces the signal "well below 1 %". The signal is strongest near the upcoming epicentres, with rake close to that of the events.
  - Their tests "do not irrefutably demonstrate" a precursory phase but "do support its existence".
  - [Bletery & Nocquet 2025](https://seismica.library.mcgill.ca/article/view/1383)
- McLaskey 2019, JGR [AB]: lab review plus new experiments on a 3-m rock sample. Proposes a rate-dependent "cascade-up" model linking foreshocks to nucleation. Critical nucleation length is below 1 m in slip-limited settings and above 10 km in ignition-limited settings. - [McLaskey 2019](https://doi.org/10.1029/2019JB018363)

### Inferences
- **Arithmetic for the 50x target.** If a fraction f of target quakes carries a precursor that multiplies the rate by G, and the rest are roughly unchanged, the mean gain is about f ln G nats. Reaching 3.9 nats needs:
  - G of about 50 if f is about 1;
  - G of about 2,400 if f = 0.5;
  - G of about 6e6 if f = 0.25.

  So 50x over ETAS needs a precursor present before nearly every M6+ quake. A rare but striking precursor cannot get there.
- **Moutote-type numbers cap catalog foreshock gains.** 3 of 53 (about 6%) mainshocks have specific anomalies. Even with G = 1000 that gives about 0.39 nats (about 1.5x), consistent with our measured ~1.2x from the catalog on top of ETAS. ComCat's global completeness in subduction zones is much coarser than the Southern California catalogs above, so even fewer foreshocks should be detectable. This is my inference; I did not retrieve ComCat completeness figures.
- **Bouchon's control window gives a crude false-positive rate.** 23% of interplate sequences pass the threshold 1 year to 6 months before, versus 67% in the final 6 months: a likelihood ratio of about 2.9. As a binary feature that is about 0.44 nats (about 1.5x) per mainshock, before removing what ETAS already explains. The false-alarm rate for accelerations not followed by a large quake was never measured.
- **Why the two cases differ physically.**
  - Volcanoes and slopes have an observable load or displacement, a single monitored failure surface or reservoir, and a long escalation.
  - Faults have unobservable stress and possibly sub-metre nucleation (McLaskey's range), and triggering cascades look the same as preparation.

  What has to transfer is therefore the observability of the precursors, not the algorithms.

### Gaps
- Kato & Ben-Zion 2021 (Nature Reviews Earth & Environment) could not be fetched (site error), so its synthesis of earthquake preparation is not used.
- Not retrieved: Ben-Zion & Zaliapin 2020 (localization of seismicity), van den Ende & Ampuero 2020, the Bradley & Hubbard critique of Bletery & Nocquet, Kato et al. 2012 (Tohoku), Ruiz et al. 2014 (Iquique).
- I found no prospective test of an M6+ forecast based on foreshocks or acceleration.

## Q3. How do these fields combine many weak precursors (Bayesian networks, ML on tremor features) and handle false alarms and overfitting to a few events?

### Takeaway
Volcanology combines weak precursors in three ways: ML ensembles over thousands of automated features from continuous seismic signals; Bayesian networks or event trees (often with expert elicitation) that fuse seismic, gas and deformation streams; and staged alert levels. They fight overfitting with leave-one-eruption-out and leave-one-volcano-out testing, false-discovery-rate feature selection, pooling across volcanoes, calibrated probabilities, and explicit warnings about designer bias. None of this has yet produced a long prospective track record.

### Cited Findings
- Alarm trade-off and benchmarks (Dempsey 2020):
  - The ensemble vote threshold sets the trade-off between time in alert and hits: 8.5% of the time catches 5 of 7 eruptions; 2.5% catches 4 of 7, with in-alert probability rising from 8.6% to about 15%.
  - The authors benchmark against random alarms (70% of the time in alert would be needed) and warn that a two-feature hand-tuned model would perform "very poor" prospectively.
  - [Dempsey et al. 2020](https://pmc.ncbi.nlm.nih.gov/articles/PMC7367339)
- Calibration: isotonic calibration of model outputs into probabilities, benchmarked against the 2011-2019 average eruption rate. - [Dempsey et al. 2022](https://doi.org/10.1007/s00445-022-01600-5)
- Pooling (Ardid 2025):
  - Small-data problem: about 164 pre-eruptive windows against more than 50,000 non-eruptive ones.
  - Remedies: false-discovery-rate feature selection, leave-one-volcano-out testing, and pooling across 24 volcanoes. Models from 1-2 volcanoes perform near chance (AUC 0.35-0.65); pooled models saturate at AUC above 0.8.
  - The authors stress that pseudo-prospective performance "is not guaranteed to replicate real-time prospective performance".
  - [Ardid et al. 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC11861682/)
- Transferable precursor: a single physically motivated ratio (DSAR) is transferable across 18 eruptions. - [Ardid et al. 2022](https://doi.org/10.1038/s41467-022-29681-y)
- Multi-sensor Bayesian network (tremor, earthquake rate, CO2, SO2, H2S): its probabilities rose months to weeks before three eruptions, and it handles sensor outages. - [Behr et al. 2025](https://doi.org/10.1029/2024GL112029)
- Pilot Bayesian network for Whakaari: 30 variables, built with eleven experts [AB]; no performance numbers in the abstract. - [Christophersen et al. 2018](https://doi.org/10.3389/feart.2018.00211)
- Expert elicitation output before the 9 Dec 2019 eruption: 8-14% probability of eruption in four weeks (50th-84th percentile). - [Dempsey et al. 2020](https://pmc.ncbi.nlm.nih.gov/articles/PMC7367339)
- Reporting uncertainty in forecast-failure methods: the inverse-rate linearization of the failure forecast method (FFM) gives biased, imprecise forecasts. A generalized linear model with an appropriate error structure gives more accurate forecasts and honest uncertainty. - [Bell et al. 2011](https://doi.org/10.1029/2011GL048155)
- Real-time Bayesian FFM: Bayesian classification of seismic events, then forecasts updated as data arrive. It works for single-phase accelerations; multi-phase accelerations are harder. - [Boué et al. 2015](https://doi.org/10.1002/2014JB011637)
- Landslides: use multiple methods and take the average or safest prediction. Thresholds are "more prone to false alarms"; one rule is to issue forecasts only when "CCORR > 75%". - [Intrieri et al. 2019](https://flore.unifi.it/retrieve/e398c37e-4b5f-179a-e053-3705fe0a4cff/Intrieri%20et%20al%20ESR%202019.pdf)
- Evidential weight: report PPV, NPV and likelihood ratio (deformation LR+ about 4). The authors note that the high NPV (0.94) is what is valuable for hazard decisions. - [Biggs et al. 2014](https://pmc.ncbi.nlm.nih.gov/articles/PMC4409635)
- Staged alerts with time windows (Level 3 "within 2 weeks", Level 4 "within 24 hours"). Level 5 was triggered by a false pyroclastic-flow sighting, an example of tolerating false alarms when protective action is cheap relative to the loss. - [USGS Fire and Mud chapter](https://pubs.usgs.gov/pinatubo/punong2/)
- Earthquakes: Hardebeck et al. require "complete tests against synthetic catalogs" for any AMR-like claim. - [Hardebeck et al. 2008](https://doi.org/10.1029/2007JB005410)

### Inferences
- **Same sample-size regime.** Single-volcano ML (7 eruptions) and pooled ML (41 eruptions) are in the same regime as M6+ quakes in one subduction zone. The volcano result that 1-2 systems give chance-level AUC while 8-12 or more systems saturate supports training only pooled, zone-agnostic features across the 57 zones, with leave-one-zone-out and leave-later-years-out validation.
- **AUC does not map to gain.** AUC values of about 0.8 do not translate directly into likelihood gain, and they do not tell you how a model compares with a clustering baseline. Our metric (mean per-event log gain relative to ETAS), plus alarm-fraction versus hit-fraction curves, is stricter and should stay the primary metric.
- **Combining features.** Independent features add in nats. Reaching 3.9 nats would take about 8 independent features of Biggs-deformation quality (about 0.48 nats each), or 2-3 of Whakaari-ML quality (1.2-2.4 nats each, but measured over a flat background). Independence is unlikely, because most catalog features co-vary with recent seismicity that ETAS already uses.
- **Bayesian network and event-tree structure.** Treat ETAS as the prior or base node, and add each non-catalog stream (geodetic transient, tremor, waveform-derived feature) as a likelihood-ratio node. This mirrors the volcano Bayesian networks and handles data outages. It only helps if those streams carry information independent of the catalog.
- **Designer-bias controls the volcano papers name explicitly.**
  - Fix windows, features and thresholds before testing.
  - Report the number of model variants tried.
  - Benchmark against random alarms.
  - For earthquakes, the equivalent is testing every candidate feature on ETAS-simulated catalogs (the Hardebeck and Moutote approach) before trusting any gain.

### Gaps
- Not retrieved: BET_EF (Marzocchi et al. 2008), the Hincks et al. 2014 Bayesian belief network for Guadeloupe 1975-77, and the Aspinall/Montserrat elicitation track record.
- I found no multi-year prospective scoring of an operational Bayesian network or elicitation forecast.
- The ambiguous Boué 2015 "about 80%" figure is unresolved (see Q4).

## Q4. What do lab rock-failure and acoustic-emission experiments show about precursory acceleration, and does it scale to natural faults?

### Takeaway
In the lab, failure is forecastable when the material is heterogeneous and the precursory acoustic-emission (AE) sequence is recorded nearly completely, especially its final 10-20%. Homogeneous materials fail without usable warning. ML on the continuous acoustic signal predicts time-to-failure throughout repeating lab stick-slip cycles. Scaling to nature is unresolved: lab AE frequencies (3e4-1e6 Hz) are about 3.5 to 6 orders of magnitude above volcanic VT events (1-10 Hz), and nucleation lengths could range from below 1 m to above 10 km.

### Cited Findings
- Heterogeneity: forecast accuracy (FFM) improves drastically with heterogeneity, in synthetic samples with controlled heterogeneity (varying gas volume fraction) [AB]. - [Vasseur et al. 2015, Sci. Rep.](https://doi.org/10.1038/srep13259)
- Vasseur, Wadsworth & Dingwell 2018, Frontiers in Earth Science [FT, about 86%]:
  - "homogeneous systems are inherently unpredictable".
  - "the final portion of the sequence is the most important, while uncertainty on the start of the sequence is less important". Fits stay stable down to a critical fraction of about 0.8 of the sequence (glass beads) or 0.9 (Mt Meager rock); below that, errors grow.
  - High-porosity samples were "fully predictable with near-zero error"; low-porosity samples were poorly predictable.
  - Retrospective FFM relative errors on published eruption data range from 0.002 (Redoubt 1989-90) to 0.36 (Pinatubo 1991).
  - Lab AE frequencies are about 3e4-1e6 Hz versus 1-10 Hz for volcanic VT events; the authors call lab-to-field scaling "a frontier topic".
  - [Vasseur et al. 2018](https://frontiersin.org/articles/10.3389/feart.2018.00132/full)
- Statistical basis of FFM [AB]: power-law accelerations before failure are widely reported, but the routine FFM had "never been formally evaluated". Its assumptions conflict with the error structure, giving biased and imprecise forecasts. A generalized linear model is proposed, tested on synthetic and real (lab and volcanic) data. - [Bell et al. 2011, GRL](https://doi.org/10.1029/2011GL048155)
- Real-time FFM [AB]: most earlier FFM forecasts were retrospective. A Bayesian real-time FFM applied to long-period seismicity before Vulcanian explosions at Volcán de Colima gave accurate forecasts for explosions preceded by a single-phase acceleration; the summary mentions "about 80% of the sequence" in that context. Multiple-phase accelerations were harder. - [Boué et al. 2015, JGR](https://doi.org/10.1002/2014JB011637)
- Field confirmation of the failure law: for landslides, Voight's alpha is "usually close to 2", but the constant A spans more than 4 orders of magnitude. - [Intrieri et al. 2019](https://flore.unifi.it/retrieve/e398c37e-4b5f-179a-e053-3705fe0a4cff/Intrieri%20et%20al%20ESR%202019.pdf)
- Lab ML [AB]: ML predicts the time remaining before a lab fault fails from the instantaneous acoustic signal alone, throughout the cycle. The signal comes from grain motion in the fault gouge. No accuracy number is in the abstract. - [Rouet-Leduc et al. 2017, GRL](https://doi.org/10.1002/2017GL074677)
- Lab forecasting competition [AB]: more than 4,500 teams and more than 400 shared programs predicted time-to-failure on lab quake data. - [Johnson et al. 2021, PNAS](https://doi.org/10.1073/pnas.2011362118)
- Nucleation and scale [AB]: a "cascade-up" model links foreshocks to nucleation; critical length is below 1 m (slip-limited) to above 10 km (ignition-limited). - [McLaskey 2019, JGR](https://doi.org/10.1029/2019JB018363)
- Field analogue of lab AE monitoring: at Blatten 2025, unsupervised clustering of continuous seismic data separated rockfall from sliding signals and showed acceleration over the final about 2 days. This was retrospective [AB]. - [GRL 2026](https://doi.org/10.1029/2025GL121175)

### Inferences
- **Why the lab works.** Lab predictability rests on three conditions: (a) one fault loaded at constant rate, so cycles repeat; (b) a near-complete record of tiny events or continuous emissions; (c) heterogeneity that spreads damage before failure. Subduction-zone M6+ forecasting from ComCat has none of these: cycles are irregular across many faults, the catalog is very incomplete at small magnitudes, and only the largest-event end of the process is seen.
- **FFM leaves little lead time.** FFM-type forecasts need most of the precursory sequence (the last 10-20% is decisive), so lead time is a small fraction of the precursor's duration. Applied to foreshock sequences with a median duration of 16.6 days (Trugman & Ross), that would mean roughly 2-3 days at best, for the minority of M6+ events with detectable, non-cascade foreshocks.
- **What carries over from lab ML.** The success of lab ML on continuous signals argues for features from continuous seismic or geodetic records rather than catalogs. It shows that such signals carry stress-state information in repeating lab systems, not in natural M6+ sequences.
- **Speculative.** Strongly heterogeneous interface segments might be more predictable, by the Vasseur argument. I found no test of this on natural faults.

### Gaps
- Not verified: Rouet-Leduc 2017's R2 value (not in the abstract).
- Not retrieved: Rouet-Leduc et al. 2019 (Cascadia tremor and slow slip), Karimpouli et al. 2023 (catalog-only lab ML), Lockner et al. 1991, the Anifrani et al. 1995 AE pressure-tank rupture forecasts, and Kilburn 2003 and 2018.
- Whether the ~80% in Boué 2015 refers to the success rate or to the fraction of the sequence needed is unresolved from the abstract.

## Q5. What transfers to earthquake forecasting with public data, and how plausible is each transfer?

### Takeaway
What transfers well is methodological: pooling across systems, leave-one-system-out testing, calibrated probabilities scored with alarm-fraction versus hit-fraction curves, synthetic-catalog null tests, and Bayesian-network fusion of independent data streams. These can stop our 6x-in-sample versus 1.05x-held-out gap, but they do not create information. What would add information is precursors observed outside the catalog (continuous waveforms, GNSS/InSAR transients), and for M6+ earthquakes their evidence is retrospective, contested and, where tested against ETAS, small. No documented system in volcano, landslide or lab forecasting reaches the equivalent of 50x over a clustering baseline on unseen natural events.

### Cited Findings
- Pooling across systems is what made volcano ML generalize: AUC was near chance from 1-2 volcanoes and above 0.8 from 8-12 or more. - [Ardid et al. 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC11861682/)
- Calibrated probabilities and alarm benchmarks: random alerts would need about 70% time in alert to match; isotonic calibration was benchmarked against the average rate. - [Dempsey et al. 2020](https://pmc.ncbi.nlm.nih.gov/articles/PMC7367339); [Dempsey et al. 2022](https://doi.org/10.1007/s00445-022-01600-5)
- Fusing seismic and gas streams in a Bayesian network, tolerant of outages. - [Behr et al. 2025](https://doi.org/10.1029/2024GL112029)
- An observable loading variable allows time-predictable eruption forecasts. - [Nooner & Chadwick 2016](https://doi.org/10.1126/science.aah4666)
- Geodetic evidence for precursory slow slip before M≥7 quakes is contested: it vanishes after common-mode correction. - [Bletery & Nocquet 2025](https://seismica.library.mcgill.ca/article/view/1383)
- Foreshock specificity beyond ETAS is rare: 3 specific anomalies among 53 mainshocks. - [Moutote et al. 2021](https://doi.org/10.1029/2020GL091757)
- AMR-type pattern searches produce spurious success. - [Hardebeck et al. 2008](https://doi.org/10.1029/2007JB005410)
- Stacked accelerations can be a cascade artifact. - [Felzer et al. 2015](https://pubs.usgs.gov/publication/70192297)
- No successful short-term prediction scheme from diagnostic precursors; absolute daily probabilities stay below 1%. - [ICEF 2011](https://www.annalsofgeophysics.eu/index.php/annals/article/view/5350)
- Lab predictability needs heterogeneity and the final part of the precursory sequence. - [Vasseur et al. 2018](https://frontiersin.org/articles/10.3389/feart.2018.00132/full)
- Lab ML works on continuous acoustic signals in repeating cycles. - [Rouet-Leduc et al. 2017](https://doi.org/10.1002/2017GL074677)

### Inferences
Transfer assessment (my judgement; "gain" means per-M6+ gain over ETAS on held-out years):

| # | Idea from volcano/landslide/lab work | Earthquake version with public data | Plausibility | Expected effect on gain over ETAS |
|---|---|---|---|---|
| 1 | Leave-one-eruption-out and leave-one-volcano-out testing, FDR feature selection, random-alarm benchmark, designer-bias accounting (Dempsey 2020; Ardid 2025) | Leave-one-zone-out plus later-years holdout; FDR control over candidate features; every feature tested on ETAS-simulated catalogs (Hardebeck 2008; Moutote 2021) | High | None directly; protects against the 6x versus 1.05x overfitting gap |
| 2 | Pooled, "ergodic" models across systems (Ardid 2025) | One model across 57 zones on zone-normalized features (rates relative to the zone's ETAS expectation, not raw counts) | High as a method | Small; helps realize the ~1.2x catalog ceiling held-out |
| 3 | Calibrated probabilities plus alarm curves (Dempsey 2022) | Isotonic or Platt calibration of the ETAS residual model; Molchan-style alarm curves alongside log-likelihood gain | High | None directly; makes the gains honest and decision-useful |
| 4 | Continuous-waveform features (RSAM, DSAR, tremor; tsfresh features) instead of catalogs (Dempsey 2020; Ardid 2022/2025; lab ML) | Features from public continuous seismic data near subduction interfaces (tremor, amplitude ratios, noise-based velocity changes); requires waveform archives, not ComCat (not sourced here) | Moderate for slow-slip and tremor regions; unproven for ordinary M6+ | Unknown; no published M6+ test against ETAS found; lab success is for repeating cycles |
| 5 | Observable loading (Axial inflation-predictable; Biggs deformation LR+ about 4) | GNSS/InSAR transients and slip-deficit changes (public GNSS time series exist; not sourced here); stacked pre-quake GPS signal contested (Bletery & Nocquet 2025) | Low to moderate | At best present before a minority of events; by the f ln G arithmetic, likely well under 1 nat on average |
| 6 | Failure forecast method / inverse rate (Voight; Fukuzono; Bell 2011; Boué 2015) | Inverse-rate fits to foreshock or seismicity-rate acceleration | Low | Needs the last 10-20% of a sequence and heterogeneity; AMR failed; cascades mimic acceleration; few M6+ events in ComCat have rich foreshock sequences (inference) |
| 7 | Bayesian networks, event trees and elicitation fusing weak streams (Behr 2025; Christophersen 2018) | ETAS as the base node, with independent likelihood-ratio nodes per non-catalog stream | Moderate as an architecture | Additive in nats only if streams are independent of the catalog; reaching 3.9 nats needs about 8 Biggs-quality or 2-3 Whakaari-quality independent streams (inference) |
| 8 | Staged alert levels with time windows, tolerating false alarms (Pinatubo) | Operational communication of ETAS-plus probabilities | High for use | No change in gain; changes the value of modest gains |
| 9 | Unsupervised clustering of continuous seismicity to separate processes (Blatten 2026; Whakaari) | Unsupervised separation of cascade-type from non-cascade (slow-slip-related, repeater, swarm) seismicity in high-resolution regional catalogs | Moderate as research | Could raise the specific-anomaly fraction above Moutote's ~6%; untested for M6+ |

- **Bottom line for 50x.**
  - The strongest per-event results in these fields are about 3-11x over a flat background (Whakaari ML; semi-in-sample, 7 eruptions), equal to or below ETAS's own 6x over the smoothed map.
  - Landslide and lab successes rely on directly observing the failing body during accelerating creep, which has no catalog-observable equivalent for M6+ quakes.
  - By the f ln G arithmetic, 3.9 nats over ETAS requires a precursor present before nearly all M6+ quakes with about 50x specificity, or several mutually independent precursors. The volcano, landslide and lab literature gives no example of either for natural earthquakes.
  - More realistic goals from these transfers: (a) hold the full ~1.2x catalog gain on held-out years via pooling and regularization; (b) test non-catalog streams (waveform tremor features, GNSS transients) for independent information, expecting fractions of a nat; (c) report alarm-curve skill, which may be decision-relevant even with modest average gains.
- **Analogy between baselines.** Volcano "background" baselines play the role of our smoothed long-term map. Volcano forecasting has no equivalent of ETAS, so its reported gains are inflated relative to our harder baseline.

### Gaps
- Not quantified with sources: public data availability (FDSN waveform archives, GNSS time-series products) and ComCat completeness in the 57 zones. These are needed to judge transfers 4 and 5.
- No published test found of volcano-style tsfresh/random-forest pipelines on continuous seismic data for forecasting M6+ subduction earthquakes against an ETAS baseline.
- Rouet-Leduc et al. 2019 (Cascadia) was not retrieved, so transfer 4 is not tied to its field evidence.

#### Source access log
- **Read in full or nearly full (via fetch):**
  - Dempsey et al. 2020 (PMC)
  - Ardid et al. 2025 (PMC, first ~95%)
  - Bouchon et al. 2013 (author PDF)
  - Biggs et al. 2014 (PMC)
  - Intrieri et al. 2019 (repository PDF, first ~86%)
  - USGS/PHIVOLCS Fire and Mud chapter on Pinatubo warnings (pubs.usgs.gov/pinatubo/punong2; authorship assumed to be Punongbayan et al. 1996, not shown on the fetched page)
  - Vasseur et al. 2018 (Frontiers, first ~86%)
- **Abstract or abstract-level only:**
  - Volcano: Dempsey et al. 2022; Ardid et al. 2022; Stix et al. 2024; Behr et al. 2025; Christophersen et al. 2018; Swanson et al. 1983; Neal et al. 2019; Nooner & Chadwick 2016; Acocella et al. 2024
  - FFM: Bell et al. 2011; Boué et al. 2015
  - Earthquakes: Felzer et al. 2015; Trugman & Ross 2019; Moutote et al. 2021; Hardebeck et al. 2008; ICEF 2011; Bletery & Nocquet 2025
  - Lab: Rouet-Leduc et al. 2017; Vasseur et al. 2015; McLaskey 2019; Johnson et al. 2021
  - Blatten 2026 papers: GRL; CEE; JRMGE; an EGU26 conference abstract and an ESSOAr preprint were seen in search results but not used for claims (preprint/abstract status)
- **Secondary:** Quanta Magazine (May 2026); Wikipedia pages for Blatten 2025 and Brienz/Brinzauls.
- **Could not access:**
  - Poland & Anderson 2020 (fetch failed)
  - Kato & Ben-Zion 2021 (fetch failed)
  - USGS Pinatubo Fact Sheet 113-97 (only the abstract-level page loaded)
  - Moutote et al. 2021 PMC full text (rate-limited; abstract via OpenAlex used)
  - HAL copies of Bell 2011 and Boué 2015 (access-denied pages)
  - Kilburn 2003/2018 (not retrieved)
- **Preprint status:** no claims above rest on preprints. Bletery & Nocquet 2025 (Seismica) and all journal items are peer-reviewed. The 2026 Blatten items cited are journal articles; an EGU26 conference abstract and an ESSOAr preprint on Blatten exist but were not used for claims.
