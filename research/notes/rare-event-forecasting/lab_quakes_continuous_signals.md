# ML on continuous seismic and geodetic signals for fault-slip prediction (lab to nature) and ML-enhanced catalogs: what transfers to global M6+ forecasting

Reading-depth tags: [FT] = full text read (values printed only in figures were usually not legible); [Abs] = abstract or landing page only; [PR] = press release or news; [Blog] = not peer reviewed; [Preprint] = not peer reviewed. "nats" are natural-log units of information gain per target event; "Nx" = exp(nats). User reference points: ETAS vs smoothed map 6x = 1.79 nats; catalog-learnable extra 1.2x = 0.18 nats; M4.0+ triggers 1.09x = 0.086 nats; held-out big models 1.05x = 0.049 nats; goal 50x = 3.91 nats.

## Q1. How much predictive skill did continuous-signal ML achieve in the lab (R², time-to-failure error), and why?

### Takeaway
In quasi-periodic lab stick-slip, statistics of the continuous acoustic emission (AE) predict time to failure (TTF) with R² of about 0.88 to 0.89 on contiguous held-out data, against 0.3 for a periodicity-only baseline. Shear stress reaches R² of about 0.92. Event size is much harder (R² 0.42 to 0.73), and in the 4,521-team Kaggle competition the top error roughly doubled from the public to the private leaderboard (MAE about 1.08 to about 2.27 s). Skill exists because AE power is a near-instantaneous proxy for the fault's shear stress (friction state), and lab faults fail at a repeatable stress over hundreds of cycles. So knowing the state gives the timing.

### Cited Findings
- Rouet-Leduc et al. 2017, GRL 44(18) [FT]: a random forest (1,000 trees) on about 100 statistical features of moving windows of the continuous AE signal predicted TTF with **R² = 0.89** on independent test data. A naive model based only on event periodicity reached **R² = 0.3**. — [arXiv PDF](https://arxiv.org/pdf/1702.05774); [OSTI record](https://www.osti.gov/servlets/purl/1460625)
- Same paper: predictions use only instantaneous signal characteristics, not the signal's history. Variance is the strongest feature early in the cycle; higher moments (kurtosis) and threshold counts become predictive near failure. The "noise" previously thought to be low-amplitude is attributed to continuous grain motions in the gouge. In the example, the model trained on about 150 s of data (about 10 slip events) and tested on the following 150 s. It still predicted failure time when a shorter recurrence broke periodicity, which the authors read as generalizing to aperiodic cycles. — [arXiv PDF](https://arxiv.org/pdf/1702.05774); [OSTI](https://www.osti.gov/servlets/purl/1460625)
- Hulbert et al. 2019, Nature Geoscience, doi:10.1038/s41561-018-0272-8 [FT, accepted manuscript]:
  - Model and split: gradient-boosted trees (XGBoost) on about 100 features, with a contiguous split (first half of each experiment trains, second half tests).
  - TTF: **R² = 0.88** on experiment p4679 (fast and slow events).
  - Event amplitude (magnitude proxy): **R² = 0.73** on p4679 (about 50 events) and **0.42** on p4678 (about 30 slow events), averaged over 50 models trained on the first 70% of the data. The authors say amplitude prediction "is more difficult than the failure time prediction."
  - The most important feature is variance (acoustic power) in the current window. Stress estimates are noisier and overestimate just after failure.
  - Slow and fast slip share a common precursor pattern, with larger AE before fast events. Normal stress was 1 to 10 MPa.
  - Other R² labels appear in figures (about 0.6 to 0.89), but which variable each belongs to could not be read reliably.
  - Sources: [NSF PAR full text](https://par.nsf.gov/servlets/purl/10191502); [PSU abstract](https://pure.psu.edu/en/publications/similarity-of-fast-and-slow-earthquakes-illuminated-by-machine-le/)
- Lubbers et al. 2018, GRL (arXiv 1810.11539) [FT]:
  - Data: a catalog of about **3.8×10^5 AE events** (lab magnitudes about 1.0 to 4.2), recorded at 4 MHz with the sensor about 22 mm from the gouge.
  - Catalog-feature R² (count features / amplitude features): **shear stress 0.898 / 0.848**, against **0.922** for the continuous-signal method of Rouet-Leduc et al. 2018a (settings not identical); **TTF only 0.551 / 0.612**; time since failure 0.842 / 0.882.
  - Completeness: raising the cut magnitude to about 2.0 (discarding about 80% of events) only slightly reduces R². R² then drops sharply and plateaus at a non-zero level near 3.0.
  - Lab magnitudes 2 to 3 carry the key information; the smallest events contribute little.
  - Conclusion: "the continuous acoustic waveform is not needed if a catalog with sufficient completeness is available."
  - Field caveats from the authors: tectonic faults have many sub-faults, precursors are less reliable, and slow natural cycles give few training cycles.
  - Source: [ar5iv full text](https://ar5iv.arxiv.org/html/1810.11539)
- Johnson et al. 2021, PNAS, Kaggle "LANL Earthquake Prediction" competition [FT]:
  - Scale: 4,521 teams, more than 5,450 competitors, more than 59,890 entries.
  - Task and data: the target was TTF from continuous AE. Training data was one continuous segment; test data were separate small segments from the same experiment.
  - Errors: the top public-leaderboard MAE (13% of test) was 1.396 six days in and **1.080** the day before closing. On the private set, the top MAE "increased to **2.2650**" (another top team scored 2.3273).
  - No R² was reported.
  - Several top teams added noise, or kept only features whose distribution matched the test set (Kolmogorov-Smirnov tests). The authors call this "a form of data snooping."
  - Authors: "we are a long way from earthquake prediction and forecasting."
  - Source: [PMC full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC7865129)
- Norisugi, Kaneko & Rouet-Leduc 2025, Nature Communications 16:9593, doi:10.1038/s41467-025-64542-4 [PR only]:
  - ML trained only on foreshock (AE) data detects subtle signals before meter-scale lab earthquakes. Earlier work used centimeter-scale samples.
  - Comparison with physics-based simulations points to shear-stress change on creeping (slowly slipping) fault patches as the key predictive factor, more diagnostic than average stress.
  - The work is framed as a step toward natural forecasting, not a method. The release gives no accuracy numbers.
  - Source: [Kyoto University release](https://www.kyoto-u.ac.jp/en/research-news/2025-11-20)

### Inferences
- **State vs future.** In the lab, ML recovers the current state (shear stress R² ≈ 0.9) better than the future (TTF R² 0.55 to 0.89 depending on features). TTF follows from state only because lab failure occurs at a reproducible stress in quasi-periodic cycles. Natural faults have variable strength thresholds and aperiodic cycles, which break this link.
- **Converting R² to our metric** (my back-of-envelope, with stated assumptions):
  - Assumptions: TTF is uniform over a cycle of length T (sawtooth), and residuals are Gaussian with constant σ. Then σ = T·sqrt((1−R²)/12), and the gain per event against a Poisson model with the same rate is ≈ ln(T/σ) − 0.42 nats.
  - Lab results: R² 0.89 gives ≈1.9 nats (≈7x). The periodicity-only R² 0.3 gives ≈1.0 nat (≈2.7x). So even in the lab, ML added only ≈0.9 nats (≈2.5x) over a naive periodic renewal model.
  - Catalog-based lab TTF (R² 0.55 to 0.61) gives ≈1.2 to 1.3 nats (≈3.4 to 3.7x vs Poisson).
  - Reaching 3.9 nats from timing alone needs T/σ ≈ 76 (R² ≈ 0.998), beyond any lab result.
  - Spatial localization adds ln(k) nats when probability is concentrated into 1/k of a zone, so timing plus localization is the only arithmetic route to 50x.
- **Overfitting analog.** The ~2x Kaggle degradation from public to private leaderboard mirrors our collapse from 6x on training years to 1.05x on held-out years. Small, autocorrelated test sets plus distribution-matching tricks overfit. Chronological, untouched test periods are essential.
- **Possible catalog analog (speculative).** Lubbers shows catalog information saturating once events about 1 to 2 lab magnitude units below the largest AE events are included. By analogy, for M6+ targets, ComCat M4 to M5 events may already hold most of the catalog-accessible state information, which fits our 1.09x from M4.0+ triggers. The analogy is weak: lab AE events are not the stick-slip mainshocks.

### Gaps
- The Rouet-Leduc et al. 2018 GRL friction paper (stress R² 0.922, cited via Lubbers) was not read directly.
- The Kaggle paper gives no baseline MAE or R², so its MAE cannot be converted to variance explained.
- Some DOIs are from memory and were not verified on fetched pages: Rouet-Leduc 2017 (believed 10.1002/2017GL074677), Lubbers 2018 (believed 10.1029/2018GL079712), Johnson 2021 (believed 10.1073/pnas.2011362118).
- Not reviewed here: other lab ML work such as Laurenti et al. 2022 (active-source ultrasonics, autoregressive stress forecasting), Shreedharan et al. 2021, Borate et al. 2023 (physics-informed neural network), and Wang et al. 2021/2022 (transfer learning from simulations, transformers).
- No skill numbers for Norisugi et al. 2025; only the press release was read.

## Q2. What has been shown in nature: which slow-slip or earthquake predictions succeeded, at what lead times and with what validation? What failed to replicate?

### Takeaway
Transfer to nature has produced three kinds of result:
- **Nowcasts of slow-slip state.** Tremor-band continuous seismic power tracks GPS slip rate in Cascadia, and deep learning detects slow slip events (SSEs) down to about Mw 6.2 to 6.4 in raw multi-station GNSS.
- **A retrospective "time to next SSE" estimate.** Seismic power rises exponentially about 100 days before Cascadia SSEs, validated on a chronological 50/50 split but never tested prospectively.
- **One strong forecast, in a volcano.** Kīlauea's 2018 caldera collapses were forecast with R² 0.93 from 1 day of GPS and tilt input, on 10 chronologically held-out cycles.

No peer-reviewed, prospectively validated ML forecast of regular tectonic earthquakes from continuous signals was found. The hours-scale GPS precursor of Bletery & Nocquet (2023) remains contested. A peer-reviewed 2026 test traced an apparent Kahramanmaraş precursor to GNSS processing artifacts. The UT Austin "70%" trial claim is press-release level and internally inconsistent.

### Cited Findings
**Cascadia continuous seismic (nowcast and slow-slip timing)**
- Rouet-Leduc, Hulbert & Johnson 2019, Nature Geoscience 12:75-79, doi:10.1038/s41561-018-0274-6 [Abs]: the Cascadia megathrust appears to continuously emit a low-amplitude, tremor-like signal that tracks fault displacement rate through the slow slip cycle. The ML method was carried over from the lab and applied to raw Vancouver Island seismic data (CNSN), with GPS targets from the Western Canada Deformation Array. It gives real-time, indirect access to the current displacement rate: a nowcast, not a forecast. The abstract page gives no skill numbers. — [Nature](https://www.nature.com/articles/s41561-018-0274-6); [arXiv](https://arxiv.org/abs/1805.06689)
- Hulbert et al. 2020, Nature Communications [FT]:
  - Data: seismic records from 2005 to 2018 at nine PBO stations. B001 was the most useful, and borehole stations were more robust than surface ones. Features come from 8 to 13 Hz in 1-Hz bands.
  - Signal: seismic power follows the roughly 14-month SSE cycle and rises exponentially toward failure. Stacks show the rise beginning about **100 days** before failure (in the lab, 5 to 7 s).
  - Method: the model estimates TTF from the previous 90 days of data. The first 50% of the record trains and the last 50% tests, in time order.
  - Results: estimates approach zero in the weeks before most events, and a model trained on past data still recognized the signature years later.
  - Caveats: estimates far from failure are noisy, with a long early plateau. The 2018 SSE is an exception. Station B004, outside the SSE area, shows no rise. Seasonal signals were ruled out.
  - The authors claim predictability of slow slip, not operational forecasts. They used Pearson correlation, but no value was found on the page.
  - Sources: [PMC full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC7435189); venue [DOAJ, Nat. Commun. Aug 2020](https://doaj.org/article/8dfc33bd42444932a3fc0b89d1510941)
- A single-author reproduction report (arXiv 2304.08316) [Preprint, FT]:
  - Data: 6 Vancouver Island stations, 2010 to 2020; 120 features in 8 to 13 Hz with 60-day smoothing; GPS displacement-rate targets.
  - It reported no skill metrics, and the author suspected the close fit came from his own data-assembly error (possible leakage). Not peer reviewed; inconclusive as a replication.
  - Source: [ar5iv](https://ar5iv.labs.arxiv.org/html/2304.08316)

**GNSS and InSAR deep-learning detection**
- Costantino et al. 2023, Communications Earth & Environment 4:435, doi:10.1038/s43247-023-01107-7 [FT]:
  - Input: raw multi-station GNSS (135 of the 550 MAGNET stations, two horizontal components).
  - Training: 60,000 synthetic 60-day samples (SSEs of Mw 6 to 7, lasting 10 to 30 days).
  - Detections: **78 SSEs from 2007 to 2022** (the Discussion says 87, an internal inconsistency). It recovered **35 of 40 (87.5%)** SSEs in the Michel et al. 2019 catalog and found 43 new ones.
  - Synthetic detection limit: about **Mw 6.4 (north) and 6.2 (south)**.
  - Tremor check: correlation with daily tremor counts peaks at about **0.58** at a 1 to 2 day lag, which suggests slip may precede tremor by about 2 days.
  - Limitations: no location or magnitude estimates, Cascadia-specific (retraining needed elsewhere), harder where earthquakes or postseismic signals are common.
  - Source: [Nature](https://doi.org/10.1038/s43247-023-01107-7)
- Rouet-Leduc et al. 2021, Nature Communications 12:6480, doi:10.1038/s41467-021-26254-3 [FT]:
  - Method: a convolutional autoencoder trained only on 2.5×10^7 synthetic InSAR time series.
  - Detection: **about 2 mm** on real data. It found about 1 cm of line-of-sight slow slip on the North Anatolian Fault (COSMO-SkyMed data) and 5 to 7 mm of transient subsidence at Coso (Sentinel-1).
  - Limitations: wavelengths longer than about 1 km are treated as noise, which limits detection of broad or deep slip. Ionospheric noise is not modeled. Global monitoring is projected, not demonstrated.
  - Source: [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC8581022/)

**Predictability limits**
- Gualandi et al. 2020, Science Advances 6:eaaz5548 [Abs]:
  - Data: a Cascadia slip model for 2007 to 2017. Slow-slip dynamics are low-dimensional (<5) deterministic chaos.
  - Predictability horizon: **days to weeks**. High instantaneous dimension can forecast the onset of large slip events on well-resolved segments.
  - Longer-term deterministic prediction appears "intrinsically impossible." Regular earthquakes might be predictable only over a horizon on the order of their durations.
  - Source: [Caltech record](https://authors.library.caltech.edu/records/awvsa-zcc40)

**Volcanic analog: Kīlauea 2018**
- McBrearty & Segall 2024, GRL (arXiv 2404.19351) [FT]:
  - Model and inputs: a graph neural network (about 32,000 parameters) using 5 GPS stations, 1 tiltmeter, and cumulative seismicity counts. These are geodetic and catalog inputs, not raw continuous seismic waveforms.
  - Events: the last 39 of more than 60 collapses, with inter-event times of 0.84 to 2.23 days. The first 29 trained and the last 10 validated, in time order.
  - Skill: RMS residual **3.89 h** with 0.5 day of input and **1.75 h** with 1.0 day; **R² 0.65 and 0.93**. Within the last 24 h before collapse, residuals are under 1.5 h and R² exceeds 0.95. The null model's RMS is about 14.1 h.
  - Leakage check: a random split lowered residuals by about 40%, which the authors attribute to long-term drift.
  - Authors' cautions: the training set is tiny (29 cycles); the model may track stress change as a proxy; tectonic faults will be harder because geodetic strain over many cycles is rarely available.
  - Sources: [arXiv](https://arxiv.org/html/2404.19351v2); venue [DOAJ, GRL Jun 2024](https://doaj.org/article/ae4d96640b7744b69250a8e1aedb1916); [Eos highlight](https://eos.org/editor-highlights/forecasting-caldera-collapse-using-deep-learning)

**Regular earthquakes: the hours-scale GPS precursor debate**
- Bletery & Nocquet, EGU24-9961 [Abs]: they summed **3,026 high-rate (5-min) GPS time series** over the **48 h before 90 Mw≥7 earthquakes**, projected onto the displacement expected from slip at the hypocenter, and report a **≈2-hour exponential acceleration** of slip. — [EGU24](https://meetingorganizer.copernicus.org/EGU24/EGU24-9961.html)
- Bradley & Hubbard, July 26 2023, Earthquake Insights [Blog, not peer reviewed]:
  - Test: they replaced each event's GPS data with common-mode noise from sites more than 200 km away and re-ran the authors' code.
  - Result: a similar "hockey stick" (exponential fit equivalent to M6.4), dominated by the 2014 Mw 7 offshore Northern California event, 2011 Tohoku-Oki, 2010 El Mayor-Cucapah, and the 2011 Tohoku foreshock.
  - Conclusion: the signal is a coincidence of correlated noise in three regional networks.
  - Source: [Substack](https://earthquakeinsights.substack.com/p/update-on-apparent-gps-detection)
- Bletery & Nocquet 2024, Seismica 3(2), doi:10.26443/seismica.v3i2.1383 (online 2025-01-02) [landing page]:
  - Removing network common-mode noise makes the signal vanish, but they argue this filtering also removes real tectonic motion.
  - They put the chance that common-mode noise produces the signal at "well below 1 %." The signal peaks at the impending earthquake locations and at a rake near that of the upcoming events.
  - The tests "do not irrefutably demonstrate" a precursory phase. They state that no peer-reviewed comment had formally contradicted the result.
  - Source: [Seismica](https://seismica.library.mcgill.ca/article/view/1383)
- Wang, Guo, Xu & Sun 2026, Earthquake Research Advances 6:100392, doi:10.1016/j.eqrea.2025.100392 (peer reviewed; accepted May 2025) [FT]:
  - Setup: Bletery & Nocquet's stacking applied to 24 TUSAGA-Active stations before the 2023 Mw 7.8 Kahramanmaraş earthquake.
  - Single-day processing (PPP-AR 5-min solutions stitched from daily batches): an apparent precursor appears, with τ ≈ 0.8 h and cumulative moment about 3.2×10^19 N·m (≈Mw 7.0). The last-point to prior-maximum ratio was 3.67, above all 192 fake origin times. Subtracting common-mode error did not remove it.
  - **Continuous multi-day processing: the acceleration vanished**, with or without common-mode removal. Stations ANTE and KLS1 dominated the stack and showed steps at day boundaries.
  - Conclusion: no significant preseismic slip above GNSS noise. They recommend continuous processing and common-mode removal before stacking.
  - Source: [ERA PDF](https://journal.hep.com.cn/era/EN/PDF/10.1016/j.eqrea.2025.100392)

**Regular earthquakes: other claims**
- UT Austin trial (press release Oct 5 2023; BSSA doi:10.1785/0120230031) [PR]:
  - A 7-month (30-week) real-time trial in China. The release claims **70% of earthquakes were predicted a week ahead**.
  - Counts: 14 earthquakes predicted within about **200 miles** at nearly the calculated strength, **1 missed, 8 false warnings**. The entry ranked first of 600 designs in a competition.
  - The researchers say they are not close to predicting earthquakes anywhere. The release's counts do not obviously reconcile with 70%.
  - Source: [UT News](https://news.utexas.edu/2023/10/05/ai-driven-earthquake-forecasting-shows-promise-in-trials/)
- Zhuang & Sornette, July 30 2026 (arXiv 2607.26918) [Preprint, FT]: non-seismic precursors' "predictive skill has not yet been consistently validated." They recommend adding high-dimensional pre-event observations only if they carry positive conditional information beyond the catalog and incumbent models. — [arXiv](https://arxiv.org/pdf/2607.26918)

### Inferences
- **The common pattern.** Every success is either a nowcast of the current slip state or a forecast in a system with many fast, quasi-periodic cycles and dense near-field instruments: hundreds of lab cycles; 39 Kīlauea cycles in about 2 months; roughly 11 Cascadia SSE cycles over 2005 to 2018 at about 14 months each. An M6+ subduction segment offers 0 to a few cycles in the instrumental era.
- **Kīlauea in user units.** With the Q1 assumptions, R² 0.93 gives about 2.2 nats (≈9x) over Poisson. That is the best natural ML forecast found, but it is for a volcanic collapse sequence with geodetic inputs, not a tectonic fault.
- **The Bletery & Nocquet signal**, if real, appears only in a stack of 90 events, so per-event signal-to-noise and per-event forecast gain would be small. It also needs real-time 5-min GNSS: public NGL rapid 5-min products have 24-h latency (Q4), so they cannot drive a 1-hour-delay forecast.
- **Replication hazard.** The day-boundary artifact found by Wang et al. 2026 directly threatens any replication built from stitched single-day 5-min kinematic solutions. Continuous multi-day processing, common-mode handling, and fake-origin-time nulls should be standard.
- **Time scale.** Gualandi's days-to-weeks horizon for SSEs suggests SSE-state covariates could modulate earthquake rates over days to weeks. That fits a rate forecast, but there is no deterministic horizon beyond that.

### Gaps
- No R² or correlation value for Rouet-Leduc 2019 or Hulbert 2020 could be extracted from the fetched pages.
- The Bletery & Nocquet 2023 Science paper itself was not read (believed Science 381:297, doi:10.1126/science.adg2565, from memory). The BSSA paper behind the UT Austin claim was not read either. Its sensor network (AETA electromagnetic and geoacoustic sensors, per my recollection) is unverified; the release says "seismic data."
- No study found that quantifies information gain for M6+ forecasts from ML-detected SSEs or tremor-band seismic power, and no prospective test was found.
- No LANL continuous-seismic Kīlauea paper was found; the Kīlauea result above uses GPS, tilt, and seismicity counts.
- No independent peer-reviewed replication of Hulbert 2020's pre-SSE build-up in other subduction zones (Mexico, Japan, New Zealand) was found.
- Coverage of 2025 to 2026 ML forecasts of natural earthquakes beyond the items above was limited.

## Q3. Have 10x to 100x richer ML catalogs improved forecast skill measurably (Stockman 2023, EarthquakeNPP, Mancini 2022, Herrmann and Marzocchi, Trugman and Ross 2019)? By how much?

### Takeaway
Enhanced catalogs reliably contain at least 10x more events (Central Italy: 900,058 vs 73,009; Mc 0.2 vs 2.3), but measured forecast gains are small and often not significant:
- Mancini et al. 2022 found "no clear boost" for M3+ targets, with differences mostly under 1 IG unit per earthquake.
- EarthquakeNPP found that no neural point process (NPP) beats ETAS.
- The NPP advantage in Stockman 2023 appears mainly because ETAS degrades when very small, incomplete events are fed in.
- Smaller triggers do help small targets when incompleteness is modeled (California, M≥3.1: 0.97 information gain per 30-day period), but the gain fades for M3.5 to M5 targets.
- Foreshock "prevalence" rises with catalog depth (72% at about M1 completeness) but is largely reproduced by ETAS clustering.

### Cited Findings
- Beroza, Segou & Mousavi 2021, Nature Communications 12:4761, doi:10.1038/s41467-021-24952-6 [FT]:
  - "These more complete catalogs typically feature at least a factor of ten more earthquakes." Amatrice example: Mc 2.2 (real-time catalog) vs 0.5 (ML catalog). Four next-generation Ridgecrest catalogs existed within 2 years.
  - They argue potential rather than demonstrated skill: Coulomb models are "beginning to outperform" statistical models and "benefit particularly from deeper catalogs."
  - Short-term deterministic prediction "remains elusive and is perhaps impossible."
  - Source: [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC8346575)
- Mancini et al. 2022, JGR Solid Earth [FT, first 100k of 122k characters]:
  - Catalogs: CAT0 (INGV real-time) has **73,009 events, Mc 2.3**. CAT5 (Tan et al. deep learning) has **900,058 events, Mc 0.2**. Intermediate catalogs: CAT3, 440,727 events (Mc 0.6); relocated CAT4, 390,336 events (Mc 0.5).
  - Models: ETAS and Coulomb rate-and-state (CRS).
  - Test: 6-month forecasts of M3+ (3 months for CAT5). CRS stress sources: 1,067 (CAT0) vs 148,211 (CAT5).
  - CRS: no model significantly beats CRS-CAT0; losses are "no greater than 0.9 IG units."
  - ETAS: models from enhanced catalogs beat ETAS-CAT0 when scored against CAT4 targets, but rank slightly worse when scored against CAT5.
  - IG rises as the minimum triggering magnitude drops from 5 to 2, then **plateaus at 2 and below**. Relocation shifts IG by only −0.25 to +0.35. Magnitudes are inconsistent across catalogs.
  - Verdict: "no clear boost in their predictive skills"; the models "do not significantly outperform their respective near real-time benchmarks"; differences mostly under one IG unit and largely non-significant.
  - Source: [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC9787792)
- Stockman, Lawson & Werner 2023, Earth's Future (arXiv 2301.09948) [FT; figure values not legible]:
  - Catalogs: the enhanced Central Apennines catalog has about 900,000 events (Mc 0.2), against about 82,000 (Mc 2.3) in the INGV catalog. Targets are M≥3.
  - Temporal term: "neither model is significantly better." ETAS degrades as the input threshold Mcut drops below 3, while the NPP stays flat or improves. The NPP's magnitude term is generally worse.
  - Information gain (NPP minus ETAS, trained up to Norcia) is about **0.75** for Mcut 1.2 (Fig. 8c; per-event normalization not confirmed). The largest temporal gain falls in the first 2 h after the Norcia mainshock.
  - Cost: NPP is O(N) and ETAS O(N²). On synthetic data, ETAS could only be pushed down to Mcut 1.7 because of training time.
  - Sources: [arXiv PDF](https://pdf.arxiv.org/pdf/2301.09948); [abstract](https://arxiv.org/abs/2301.09948v3); venue [DOAJ, Earth's Future Sep 2023](https://doaj.org/article/308df04e26d945678dbcc20a25c56153)
- EarthquakeNPP (Stockman, Lawson & Werner; arXiv 2410.08226 v3; "reviewed on OpenReview," venue not stated) [Preprint, FT first 100k of 116k characters]:
  - Datasets: ComCat California, Mc 2.5 (79,037 train / 23,059 test); SCEDC at Mc 2.0, 2.5, and 3.0; White et al. San Jacinto, Mc 0.6 (38,556 / 26,914); QTM San Jacinto and Salton Sea, Mc 1.0 (2008 to 2018).
  - Models: five NPPs (NSTPP, DeepSTPP, AutoSTPP, DSTPP, SMASH) against ETAS.
  - Result: **none outperform ETAS**. ETAS has the highest temporal log-likelihood overall and the best spatial log-likelihood. DeepSTPP beat ETAS temporally only during the 2017 Brawley swarm. ETAS had the best CSEP pass rates on the White and QTM datasets.
  - NPPs gained most, relative to ETAS, when the SCEDC threshold dropped from 3.0 to 2.0. NPPs struggle in active periods after large earthquakes. Authors: "not yet suitable for operational earthquake forecasting."
  - Source: [arXiv](https://arxiv.org/html/2410.08226v3)
- Dascher-Cousineau et al. 2023, GRL 50(17), RECAST [Abs]: a neural temporal point process that improved fit and forecast accuracy over temporal ETAS on Southern California catalogs when trained on more than 10^4 events. The abstract gives no numbers. — [NSF PAR](https://par.nsf.gov/biblio/10473631-using-deep-learning-flexible-scalable-earthquake-forecasting); venue [DOAJ, GRL Sep 2023](https://doaj.org/article/53b80c1350c746f3a8f36a36abe77dcf)
- Mizrahi, Nandan & Wiemer 2021, JGR Solid Earth (arXiv 2105.00888) [FT first 100k of 110k characters]:
  - Setup: ComCat California, 1970 to 2019. PETAI is an ETAS variant that models short-term aftershock incompleteness with a rate-dependent detection probability (reference magnitude 2.5). The null is constant-Mc ETAS (Mc 3.1).
  - Result: mean information gain of **0.97 per 30-day testing period** (p ≈ 0) for M≥3.1 targets. Adding M2.5 to 3.1 events without modeling incompleteness was not significantly better.
  - The benefit shrinks for M3.5 to M5.0 targets, where almost no ETAS variant significantly beats another.
  - Context: the null's gain per earthquake over a homogeneous Poisson model is 5.62.
  - Source: [arXiv PDF](https://arxiv.org/pdf/2105.00888)
- Nandan et al. 2021, EPJ Special Topics, doi:10.1140/epjst/e2020-000259-3 [Abs]: global 30-day pseudo-prospective forecasts of M≥5 and M≥6 for 1981 to 2019. Lowering the auxiliary-catalog cutoff from M5 to M4 significantly improved skill, and a magnitude-dependent Omori kernel beat an exponentially tapered one. — [EPJ ST](https://epjst.epj.org/articles/epjst/abs/2021/01/epjst2000259/epjst2000259.html)
- Trugman & Ross 2019, GRL, doi:10.1029/2019GL083725 [Abs]: **72%** of M4+ southern California mainshocks (2008 to 2017) were preceded by foreshock activity significantly elevated over the local background. Median foreshock duration was 16.6 days. — [OSTI](https://www.osti.gov/pages/servlets/purl/1565870)
- Wetzler et al. 2023, SRL 94(1), doi:10.1785/0220220122 [FT]:
  - With the SCEDC catalog (1985 to 2020, Mc 3.0), about **48% (ZnBZ) and 44% (TMC)** of southern California mainshocks have at least one foreshock, about 25% below the 72% figure.
  - They attribute the gap mostly to Trugman & Ross's roughly M1.0 completeness from template matching and to their Poisson, one-year background.
  - They note that van den Ende & Ampuero 2020 argued for a downward revision once background fluctuations are accounted for.
  - Source: [NSF PAR](https://par.nsf.gov/servlets/purl/10412022)
- Zhuang & Sornette 2026 [Preprint]: ETAS largely reproduces observed foreshock statistics. Reported b-value changes are often explained by sampling or incompleteness. ETAS-type models were top performers in RELM and CSEP. The paper gives no numeric gains for ML vs ETAS. — [arXiv](https://arxiv.org/pdf/2607.26918)

### Inferences
- **Conversions to user units.**
  - Mancini: differences under 1 nat per earthquake mean less than 2.7x in either direction, and are mostly non-significant.
  - Stockman: about 0.75 nats (if per event) is about 2.1x, but it is measured against an ETAS degraded by incompleteness at low Mcut, not against ETAS at its best input threshold. At M3+ the two models are similar.
  - Mizrahi's 0.97 is per 30-day period, not per event, so it is not directly comparable.
- **Where the gains sit.** The observed gains concentrate in the hours after large events (Stockman: first 2 h after Norcia; Mizrahi: short-term aftershock incompleteness; EarthquakeNPP: NPPs fail after large events). A 1-hour reporting delay and ComCat's coarse completeness erase much of that window.
- **Scaling to M6+ (speculative).** Mancini's IG plateaus once triggers go about 1 unit below the M3 target. Nandan's global M4 vs M5 auxiliary cutoff helps M5 and M6 targets. Mizrahi's gain fades for M3.5 to M5 targets. Together these suggest that, for M6+ targets, the triggering information sits mostly in M≥4 to 5 events already in ComCat, consistent with our 1.09x.
- No source shows an enhanced catalog or an NPP giving anything close to 3.9 nats (50x) over ETAS at any target magnitude.

### Gaps
- Ross et al. 2019 (Science) QTM catalog statistics were not verified here. They are commonly cited as about 1.8 million events, about 10x the SCSN catalog, for 2008 to 2017.
- van den Ende & Ampuero 2020 could not be read (HAL blocked automated access). Moutote et al. 2021 and Herrmann & Marzocchi 2021 (magnitude-frequency inconsistencies in high-resolution catalogs) were not read, so neither has a verified number here.
- RECAST log-likelihood gains and EarthquakeNPP per-event values appear only in figures and were not extracted.
- No study was found that tests ML-enhanced catalogs for M6+ targets or across global subduction zones.

## Q4. What public continuous data exist globally (FDSN waveforms, NGL GNSS, LiCSAR InSAR), and how practical is processing them for 57 subduction zones?

### Takeaway
Two public geodetic sources are practical across 57 zones for daily-to-weekly slow-slip and strain covariates:
- **GNSS from NGL:** 24-h final, 24-h rapid, and 5-min rapid solutions in IGS20; the rapid products have 24-h latency.
- **InSAR from LiCSAR:** free Sentinel-1 interferograms with about 12-day revisit and mm/yr-level velocities, limited by atmospheric noise. In 2020 its systematic coverage focused on the Alpine-Himalayan belt and East Africa.

Continuous seismic waveforms via FDSN exist but are heavy: tens of terabytes at 40 to 100 samples per second for modest station sets (my estimate). Most megathrusts are offshore, where land stations and InSAR see little.

### Cited Findings
- Nevada Geodetic Laboratory [landing page]:
  - Solutions: 24-h with final orbits (2-week latency), 24-h with rapid orbits (24-h latency), and 5-minute rapid (24-h latency).
  - Frame: IGS20 (IGS14 is legacy, with finals through Aug 24 2024). MIDAS velocities are provided, station lists are updated daily, and users are asked to cite Blewitt et al. 2018 (Eos).
  - The page does not state a station count.
  - Source: [NGL about](https://geodesy.unr.edu/about.php)
- LiCSAR, Lazecký et al. 2020, Remote Sensing 12:2430, doi:10.3390/rs12152430 [FT first 100k of 159k characters]:
  - Scale (May 2020): 1,507 frames; about 88,000 Sentinel-1 acquisitions; more than 270,000 interferograms (about 18 TB).
  - Coverage: tectonic work focuses on the Alpine-Himalayan Belt (572 frames) and the East African Rift; more than 80% of 1,331 on-land Holocene volcanoes are covered.
  - Revisit: about 12 days globally and 6 days in Europe (with Sentinel-1B, from 2016). Products are free via the COMET LiCS portal.
  - Accuracy: atmospheric variability is a major limit. GACOS correction cut phase standard deviation by 20 to 30% in an Anatolia test. Line-of-sight velocity uncertainty is about 2 to 3 mm/yr for mosaicked Anatolian frames.
  - Earthquake response: interferograms within about 1 to 3 h of the data becoming available.
  - Source: [MDPI](https://mdpi.com/2072-4292/12/15/2430)
- Deep-learning InSAR denoising detects about 2 mm signals but treats wavelengths longer than about 1 km as noise, which handicaps the broad, deep slow slip typical of subduction zones. — [Rouet-Leduc et al. 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC8581022/)
- The Bletery & Nocquet stack used 3,026 5-min GPS series for 90 M≥7 events. — [EGU24](https://meetingorganizer.copernicus.org/EGU24/EGU24-9961.html)
- Deep-learning SSE detection in Cascadia used 135 of 550 stations, reached about Mw 6.2 to 6.4, and needs retraining per region. — [Costantino et al. 2023](https://doi.org/10.1038/s43247-023-01107-7)
- The GNSS processing choice (stitched single-day vs continuous multi-day) decides whether an hours-scale "precursor" appears. — [Wang et al. 2026](https://journal.hep.com.cn/era/EN/PDF/10.1016/j.eqrea.2025.100392)
- Borehole stations give more robust 8 to 13 Hz "chatter" features than surface stations. — [Hulbert et al. 2020](https://pmc.ncbi.nlm.nih.gov/articles/PMC7435189)

### Inferences
- **GNSS is cheap.** Daily time series for every station in 57 zones are small text files, so computation is trivial. The real limits are station density and the roughly Mw 6+ detection threshold for SSEs seen from land. Station counts per zone should be checked against NGL holdings.
- **Continuous seismic is heavy** (my arithmetic, assumptions flagged):
  - A 3-component station produces about 9.5×10^9 samples/yr at 100 sps, or 3.8×10^9 at 40 sps.
  - At an assumed 1 to 2 bytes per sample after compression, that is about 4 to 19 GB per station-year.
  - 57 zones × 10 stations × 20 years ≈ 11,400 station-years ≈ 45 to 220 TB.
  - Computing band-power features while streaming reduces storage to MBs. Pre-computed noise spectra (e.g., EarthScope MUSTANG power-spectral-density metrics) might supply 8 to 13 Hz band power without raw downloads; this is an unverified idea.
- **Latency.** NGL rapid products arrive with 24-h latency, so hours-scale precursors cannot drive a real-time 1-hour-delay forecast from public data. Daily or weekly SSE covariates can.
- **InSAR limits.** 12-day sampling, atmospheric noise, and offshore megathrusts restrict InSAR to slow, onshore, down-dip transients. LiCSAR's 2020 focus was not the circum-Pacific; current coverage needs checking.

### Gaps
- EarthScope/IRIS FDSN archive size, rate limits, and per-station volumes were not verified; no source was fetched.
- The NGL station count (often cited as about 20,000) was not verified.
- Current (2026) LiCSAR coverage of subduction zones and Sentinel-1 constellation status were not verified.
- No cost or runtime benchmark was found for running PhaseNet or EQTransformer over decades of global continuous data.

## Q5. What transfers to earthquake forecasting with public data, and how plausible is each transfer?

### Takeaway
Nothing in the literature approaches 50x (3.9 nats per event) over ETAS for tectonic earthquakes. The most plausible transfers are:
- **GNSS slow-slip and transient-strain covariates** that modulate ETAS rates in zones with SSEs. Plausible, small to moderate, and unquantified in the literature.
- **Incompleteness-aware ETAS** with smaller triggers and magnitude-dependent kernels. Proven, but the gain is small and fades with target magnitude.
- **Methodology:** chronological splits, CSEP-style tests, and leakage control.

Lab-style time-to-failure prediction, ML-enhanced catalogs, neural point processes, and hours-scale GPS precursors all have low plausibility of delivering large gains for global M6+ forecasting.

### Cited Findings
- Best lab skill: TTF R² 0.88 to 0.89 vs a periodicity baseline of 0.3; magnitude R² 0.42 to 0.73. — [Rouet-Leduc 2017](https://arxiv.org/pdf/1702.05774); [Hulbert 2019](https://par.nsf.gov/servlets/purl/10191502)
- Catalog-based lab TTF reaches only R² 0.55 to 0.61, even with about 3.8×10^5 events recorded 22 mm from the fault. — [Lubbers 2018](https://ar5iv.arxiv.org/html/1810.11539)
- Kaggle top MAE rose from 1.080 (public) to 2.2650 (private) after distribution-matching "data snooping." — [Johnson 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC7865129)
- Kīlauea: R² 0.93 on 10 chronologically held-out cycles; a random split looked about 40% better than it should have. — [McBrearty & Segall 2024](https://arxiv.org/html/2404.19351v2)
- The slow-slip predictability horizon is days to weeks; regular earthquakes are predictable at most over their durations. — [Gualandi 2020](https://authors.library.caltech.edu/records/awvsa-zcc40)
- Enhanced catalogs gave "no clear boost" (under 1 IG unit, non-significant). — [Mancini 2022](https://pmc.ncbi.nlm.nih.gov/articles/PMC9787792)
- No NPP beats ETAS on the benchmark. — [EarthquakeNPP](https://arxiv.org/html/2410.08226v3)
- Small-trigger gains fade for M3.5 to M5 targets. — [Mizrahi 2021](https://arxiv.org/pdf/2105.00888)
- Globally, M4 auxiliary triggers improve M5/M6 forecasts. — [Nandan 2021](https://epjst.epj.org/articles/epjst/abs/2021/01/epjst2000259/epjst2000259.html)
- The hours-scale GPS precursor is contested and was shown to be an artifact for Kahramanmaraş. — [Bletery & Nocquet 2024](https://seismica.library.mcgill.ca/article/view/1383); [Wang 2026](https://journal.hep.com.cn/era/EN/PDF/10.1016/j.eqrea.2025.100392); [Bradley & Hubbard](https://earthquakeinsights.substack.com/p/update-on-apparent-gps-detection)
- Deep-learning GNSS SSE detection works in Cascadia (78 SSEs; 35 of 40 known ones recovered; Mw 6.2 to 6.4 limit) but needs regional retraining. — [Costantino 2023](https://doi.org/10.1038/s43247-023-01107-7)
- Non-seismic precursors are not consistently validated. Add new observations only if they carry conditional information beyond the catalog and incumbent models, and test prospectively on common benchmarks. — [Zhuang & Sornette 2026](https://arxiv.org/pdf/2607.26918)

### Inferences
Ranked by plausibility, with my rough expectations:
1. **Methodology transfer (high plausibility, enabling rather than a gain).**
   - Use strictly chronological train/validation/test splits. Never tune features to match the test distribution (the Kaggle case).
   - Report random-split vs time-split gaps (Kīlauea: about 40%).
   - Use fake-origin-time nulls and continuous processing for any precursor stack (Wang 2026).
2. **ETAS refinements on ComCat (high plausibility, small gain).** Incompleteness-aware triggering (PETAI-style), magnitude-dependent Omori kernels, and M4 auxiliary triggers. The evidence points to tens of percent at most for M6+, in line with our 1.09x and 1.2x.
3. **GNSS transient covariates (moderate plausibility where SSEs occur; gain unquantified).**
   - Detect SSEs or strain transients from NGL daily series with a Costantino-style detector retrained per zone, or simpler trajectory-model residuals.
   - Feed the detections as time-varying background or productivity covariates in ETAS.
   - Expected effect: limited to zones with dense GNSS and SSEs, and to the days-to-weeks horizon (Gualandi). Aggregate gain over 57 zones is likely modest because few M6+ events coincide with detectable transients. No published information gain exists.
4. **Continuous tremor-band seismic power as an SSE nowcast (low to moderate plausibility).**
   - Works where tremor and borehole stations exist (the Cascadia experience). It adds SSE timing roughly 1 to 2 days before GNSS confirms it, a lead suggested by the tremor correlation lag.
   - Relevance to M6+ forecasting depends on unquantified coupling between SSEs and large earthquakes. Data cost is high (tens of TB raw, or MUSTANG-type spectral shortcuts).
5. **ML-enhanced catalogs (PhaseNet/EQTransformer/template matching from FDSN) for M6+ (low plausibility of more than ~1.2x).**
   - Mancini, EarthquakeNPP, and Mizrahi show small or non-significant gains even for M3 targets.
   - Offshore megathrusts lack near-field stations. Magnitude consistency across catalogs is a known pitfall.
6. **Neural point processes on ComCat (low).** They beat ETAS only with more than 10^4 training events and in limited regimes, and they overfit in exactly our observed pattern.
7. **Hours-scale GPS precursors (low).** The signal is contested and shown to be an artifact in one case. Even if real, it is only stack-detectable. Public 5-min products carry 24-h latency, so it cannot feed a real-time forecast.
8. **Lab-style time-to-failure prediction for M6+ (very low).** 50x from timing alone needs R² ≈ 0.998 (T/σ ≈ 76). The best lab result (R² 0.89) is about 7x over Poisson and about 2.5x over a periodic baseline. Natural faults supply too few cycles to train on.
9. **The only arithmetic route to 3.9 nats** combines temporal concentration (for example T/σ ≈ 10, about 1.9 nats) with spatial localization within a zone (for example 1/8 of ETAS's spatial mass, about 2.1 nats). This would require a validated observable that localizes the next M6+ to a segment and times it to about 10% of its recurrence. Nothing published demonstrates either piece for tectonic M6+.

### Gaps
- No published study quantifies information gain for M6+ forecasts from GNSS, InSAR, or continuous-seismic covariates added to ETAS. This is the key missing number for our decision.
- No study was found of ML on continuous signals across many subduction zones (a global "chatter" survey).
- How often M6+ subduction earthquakes are preceded by detectable SSEs (e.g., cases often cited for Tohoku 2011 and Iquique 2014) was not researched here, so no rate can be given.
- Not read here: the Mousavi & Beroza ML-seismology reviews (Science 2022 and Annual Review 2023) and the Bletery & Nocquet 2023 Science paper itself.
