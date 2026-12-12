# Seizure forecasting and clinical early-warning systems as analogues for earthquake forecasting

Notes for the report writer. Each source carries a reading-depth tag:
- [FT] full text read (very long pages were cut off at about 100k characters)
- [ABS] abstract or abstract-level repository record only
- [NEWS] press release or news coverage only
- [REV] review article
- [PRE] preprint, not peer reviewed

"My calc" marks numbers I derived; the formula and inputs are shown so they can be checked. Only WebSearch and WebFetch were used, no MCP connectors. The web-search budget ran out before a dedicated 2025 to 2026 sweep, so the newest items here are from 2024 to 2025 (see Gaps).

**How seizure numbers are converted to our metric (my calc, used throughout).**
- Suppose a forecast splits time into states s. Let t_s be the fraction of time in state s and f_s the fraction of events that fall in it.
- The per-event log-likelihood gain of a piecewise-constant rate model over a constant rate is then I = Σ f_s ln(f_s / t_s) nats. This is a KL divergence, and our "gain per event" is exp(I).
- For a two-state alarm with sensitivity S and time in warning τ: I = S ln(S/τ) + (1−S) ln((1−S)/(1−τ)).
- Caveat 1: the formula treats each state's rate as calibrated to the realized fractions, so it is optimistic for that partition.
- Caveat 2: collapsing a continuous forecast into 2 or 3 states loses information, so it understates the full forecast.
- Caveat 3: seizure baselines are a constant rate or time of day, not a clustering model like ETAS. These gains are therefore over a weaker reference than our.
- Our target, 3.9 nats over ETAS, means every target event falls inside about 2% of ETAS-weighted space-time (ln(1/0.02) = 3.9), or 80% of events fall inside about 0.4%.

## How much skill did cycle-based seizure forecasting achieve, versus chance and versus earlier precursor-based approaches?

### Takeaway
For two decades, precursor-based "prediction" (minutes ahead, from EEG features) failed rigorous testing. The first implanted-device trial (Cook 2013) worked in a subset of patients, with a huge spread: best 100% sensitivity at 3% time in warning, worst 17% at 41%. Cycle-based forecasting made above-chance skill common: daily forecasts from multi-day cycles of interictal epileptiform activity (IEA) beat chance in 66 to 83% of patients, with median AUC 0.70 to 0.74 and Brier skill 0.13 to 0.23 (Proix 2021). Converted to nats, though, cohort-level information is only about 0.2 to 0.75 nats per seizure (1.2x to 2.1x over a constant rate). Gains over simple baselines (time of day, moving average) were small or zero once tested on held-out or prospective data.

### Cited Findings

**Earlier "prediction" era and the first prospective device**
- Early EEG work and the 2002 Bonn workshop:
  - From the 1980s, chaos and nonlinear-systems theory were applied to scalp and intracranial EEG, and prediction "seemed within reach."
  - At the 2002 Bonn seizure prediction workshop, participants tried to predict 51 seizures from 5 patients, and "None of the participants was able to predict seizures above chance."
  - [Baud et al. 2022, Epilepsia 64(S4):S78–S98, "Seizure forecasting: bifurcations in the long and winding road", DOI 10.1111/epi.17311 [REV][FT, truncated]](https://pmc.ncbi.nlm.nih.gov/articles/PMC9681938)
- The 2000s claims and their collapse (Andrzejak et al. 2009):
  - Around 2000, "a number of studies reported" that nonlinear and linear EEG measures "allowed to reliably predict impending epileptic seizures."
  - Later studies with "more rigorous methodological concepts" found performance "far too low to be considered for clinical application." These include De Clercq 2003, Winterhalder 2003, Lai 2004 and Harrison 2005.
  - Mormann 2005 tested 30 measures on 5 patients and reported some rejections of the null without multiple-comparison correction.
  - Chaovalitwongse 2005 reported 8 of 10 patients beating the mean surrogate, but showed only one patient's full surrogate distribution.
  - The authors conclude that many earlier "better than chance" claims may reflect violated null assumptions, optimization bias or flawed surrogate reporting.
  - [Andrzejak et al. 2009, Clin Neurophysiol, methods paper on alarm-time surrogates [FT]](https://upf.edu/documents/229517819/232450661/Andrzejak_ClinNeurophysio2009/6c6622e2-a905-d7d9-c6f4-7845392959d2)
- Cook et al. 2013 (Lancet Neurol, DOI 10.1016/S1474-4422(13)70075-9), the NeuroVista implanted seizure advisory system:
  - 15 adults were implanted at three Melbourne centres (2010–2011). Each had 2–12 disabling partial-onset seizures per month.
  - Prespecified criteria: high-likelihood warning sensitivity above 65%, and performance better than chance.
  - After data collection, 11 patients met the criteria, with high-likelihood sensitivities of 65–100%. Three did not meet them, and one was explanted after an adverse event before enough training data were collected.
  - 11 device-related adverse events occurred in the first 4 months (2 serious).
  - At 4 months there was no significant change in anxiety, depression, seizure severity or quality of life.
  - [USC repository record of Cook et al. 2013 [ABS]](https://research.usc.edu.au/esploro/outputs/journalArticle/Prediction-of-seizure-likelihood-with-a/99449271002621)
- Across trial patients, the original NeuroVista algorithm ranged from a best case of 100% sensitivity at 3% time in warning, down to sensitivity as low as 17% with time in warning as high as 41%. [Kuhlmann et al. 2018, Brain 141:2619–2630, DOI 10.1093/brain/awy210 [FT]](https://pmc.ncbi.nlm.nih.gov/articles/PMC6136083)
- A later review summarizes the NeuroVista trial as follows. [Baud et al. 2022 [REV]](https://pmc.ncbi.nlm.nih.gov/articles/PMC9681938)
  - Above-chance warnings in 9 of 15 participants, and a clinical benefit that "could not be formally established."
  - It remains the only prospective trial of its kind, and the authors note that no study has yet shown patient benefit.
  - Conflict: 9/15 here vs 11/15 meeting criteria in the repository record. The phases or denominators probably differ, and I could not read the original abstract.

**Forecasting competitions**
- 2014 AES Kaggle contest. [Brinkmann et al. 2016, Brain, DOI 10.1093/brain/aww045 [ABS]](https://experts.umn.edu/en/publications/crowdsourcing-reproducible-seizure-forecasting-in-human-and-canin/)
  - 654 participants submitted 17,856 classifications.
  - Data were 10-min interictal and preictal clips from 5 dogs and 2 humans.
  - Top AUC was 0.84.
  - On new unseen clips, the top 10 entries lost on average 6.54 ± 2.45% of AUC (range 0.30–20.2%), but stayed well above chance.
- 2016 Melbourne University AES/MathWorks/NIH Kaggle contest. [Kuhlmann et al. 2018 [FT]](https://pmc.ncbi.nlm.nih.gov/articles/PMC6136083)
  - 646 individuals in 478 teams submitted 10,082 entries.
  - Data came from the three NeuroVista patients with the *lowest* trial performance: 374–559 recording days and 186–231 lead seizures each.
  - Each preictal sample was six 10-min clips from the 66 min before a lead seizure. Interictal clips were at least 3 h before and 4 h after any seizure.
  - Leaderboard split: 30% public, 70% private.
  - Winner's AUC fell from 0.853 (public) to 0.807 (private) to 0.753 on later held-out data via epilepsyecosystem.org, a 6.7% drop. Second place went from 0.799 to 0.734 (−8.2%).
  - 6 of 8 teams stayed within 10% of their contest AUC on held-out data.
  - At matched time in warning, the algorithms averaged 1.9x the original trial algorithm's sensitivity.
- A standalone circadian (time-of-day) predictor did nearly as well as the winners on held-out data. [Kuhlmann et al. 2018 [FT]](https://pmc.ncbi.nlm.nih.gov/articles/PMC6136083)
  - It gave one seizure probability per hour of day, updated as seizures occurred.
  - It scored held-out AUC 0.743.
  - Only 2 of the 8 contest teams beat it on held-out data (0.766 and 0.753), and the paper does not report that the winner beat it significantly.

**Cycle-based forecasts from implanted EEG**
- Baud et al. 2018 combined circadian and multi-day IEA phase. [Baud et al. 2018, Nat Commun 9:88, DOI 10.1038/s41467-017-02577-y [FT]](https://pmc.ncbi.nlm.nih.gov/articles/PMC5758806)
  - Seizure risk ratio was 6.8 (95% CI 3.1–15.1, unweighted across subjects).
  - It was 1.2 (1.1–1.3) in high-seizure-rate subjects and 24.5 (3.4–175.9) in low-rate subjects.
  - The study is retrospective, and the authors frame the result as risk associated with phase, not a validated predictor.
- Proix et al. 2021 (Lancet Neurol 20(2):127–135, DOI 10.1016/S1474-4422(20)30396-3) studied 175 adults with responsive neurostimulation (RNS) devices. [Proix et al. 2021 [FT]](https://pmc.ncbi.nlm.nih.gov/articles/PMC7968722)
  - Cohorts: 18 in development (electrographic seizures) and 157 in validation (self-reported seizures, from the RNS long-term trial). Mean recording was 1,484 days per subject.
  - Chronological split: training was the shorter of 480 days or 60% of the data. Testing was at least 40% of each subject's data, 73% overall (211,005 days).
  - IoC means "informative": AUC above surrogate chance.
  - Daily forecasts, share of subjects informative (development / validation):
    - multi-day IEA phases: 15/18 (83%) / 104/157 (66%)
    - recent seizures: 2/18 (11%) / 43/157 (27%)
    - recent IEA level: 0/18 / 51/157 (32%)
    - weekly seizure distribution: 0/18 / 0/157
  - Daily skill among informative subjects (development / validation):
    - median AUC: 0.74 (IQR 0.70–0.79) / 0.70 (0.65–0.75)
    - median Brier skill score (BSS): 0.23 (0.18–0.30) / 0.13 (0.05–0.20)
  - Hourly forecasts (development cohort only):
    - multivariate models were informative in 18/18, with AUC 0.75 but BSS of only 0.036
    - circadian IEA phase was informative in 8/18, and the circadian seizure distribution in 11/18
    - with the horizon extended to 14 h, 8/18 remained informative
  - Relative risk of the pro-ictal state vs the low-risk state was 9.4 (4.5–14.9) for self-reported seizures and 3.7 (2.8–4.7) for electrographic seizures.
  - Pro-ictal states lasted 3–9 days on average. Multi-day-only forecasts kept skill out to 3 days ahead in 2/18 and 61/157 subjects.
  - Calibration was "good but imperfect": probabilities above 25% were overconfident.
- Karoly et al. 2020, "Forecasting cycles of seizure likelihood", used pseudo-prospective forecasts from circadian and multi-day cycles. Numbers are from the medRxiv version. [medRxiv 10.1101/2019.12.19.19015453 [PRE][FT]](https://www.medrxiv.org/content/10.1101/2019.12.19.19015453.full.pdf)
  - Diary cohort: 33 Seer app users with at least 30 seizures over a mean of 42 weeks.
    - On average, 16.6% of time was high risk and held 64.5% of seizures; 62.8% of time was low risk and held 9.7%.
    - Mean AUC was 0.85 (range 0.69–0.94), and all 33 users were significantly better than chance.
  - NeuroVista intracranial EEG (iEEG), electrographic seizures: 20.5% of time was high risk and held 59.5% of seizures; 55.6% was low risk and held 13.0%.

**Wearables and smartphone diaries**
- Stirling et al. 2021 used a Fitbit plus a diary in 11 participants over a mean of 14.6 months. Seven authors had Seer Medical interests. [Stirling et al. 2021, Front Neurol 12:704060, DOI 10.3389/fneur.2021.704060 [FT]](https://pmc.ncbi.nlm.nih.gov/articles/PMC8320020/)
  - Retrospective testing: hourly AUC 0.74 ± 0.10 (11/11 above chance); daily 0.66 ± 0.11 (10/11).
  - Held-out evaluation (Feb–Apr 2021, 8 participants): hourly 0.68 ± 0.18 (7/8 above chance); daily about 0.59 (4/8).
  - Median time in high risk was 14% for hourly and 18% for daily forecasts.
  - Best participant (P4) spent 7% of time in high risk, which held 83% of their seizures.
  - Cyclic features were the strongest predictors.
- A prospective pilot in EBioMedicine (2023), "Forecasting seizure likelihood from cycles of self-reported events and heart rate: a prospective pilot study" (DOI 10.1016/j.ebiom.2023.104656; first author not shown on the fetched page). [PMC10300292 [FT]](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10300292/)
  - 13 people enrolled and 6 were evaluated prospectively; 7 were lost to follow-up.
  - Data were Fitbit heart rate plus the Seer diary. Training ended at each person's 10th seizure.
  - AUC, testing vs prospective:
    - hourly: 0.73 (9/13 above chance) vs 0.77 (4/6)
    - daily: 0.73 (11/13) vs 0.78 (5/6)
  - BSS was 0.05 testing / 0.04 prospective (hourly) and 0.23 / 0.20 (daily).
  - Among above-chance participants, time in high risk was 22% (testing) and 14% (prospective).
  - Sensitivity was 56% in testing (the text says 61%) and 52% prospectively (the text says 56%).
  - Cycle forecasts vs a time-of-day baseline: AUC 0.71 vs 0.66 in testing and 0.76 vs 0.69 prospectively. The hourly gain was marginal (p = 0.047).
- A 2024 prospective validation of a previously published deep-learning diary forecaster: "Prospective validation of a seizure diary forecasting falls short." The fetched page lacked metadata. PMID 38606580 is from a search listing; the medRxiv version is 10.1101/2024.01.11.24301175. [PMC11166505 [FT]](https://pmc.ncbi.nlm.nih.gov/articles/PMC11166505)
  - Design: Seizure Tracker e-diaries, 24-h horizon, model frozen. 46 recruited, 25 analyzable over a median of 5 months.
  - Group AUC was 0.82 (0.72–0.90), vs 0.86 retrospectively.
  - BSS was 0.53 vs random, but −0.01 (−0.04 to 0.02) vs a moving-average baseline. The AUCs did not differ (both 0.82).
  - Individual AUC was 0.43 ± 0.21. The AI beat random in 7/25 (28%) and beat the moving average in 9/25 (36%).
  - The authors say the AI "should be replaced" by the moving average, and that group pooling hides failing models.
- Wrist-worn wearable forecasting, from two reviews. [Miron et al., Epilepsia (online 2024; Suppl 2025), DOI 10.1111/epi.18034 [REV][FT, truncated]](https://pmc.ncbi.nlm.nih.gov/articles/PMC12489713/); [Baud et al. 2022 [REV]](https://pmc.ncbi.nlm.nih.gov/articles/PMC9681938)
  - Meisel et al. 2020 (Empatica, 69 pediatric patients, 452 seizures): sensitivity 75.6% at 47.2% time in warning. Average improvement over chance was 28.5% at a 31-min average horizon, in 30 of 69 patients (43%).
  - Nasseri et al. 2021 (6 patients, RNS as reference): mean AUC 0.75; Baud 2022 gives a range of 0.72–0.92.

### Inferences
Converting the reported results to nats per event (my calc; formula in the header):

| Case | Inputs | I (nats/event) | Gain exp(I) |
|---|---|---|---|
| Cook 2013 best patient (implanted iEEG) | S = 100%, τ = 3% | 3.51 | 33x |
| Karoly 2020 diary cycles, cohort means (pseudo-prospective) | high 16.6% time / 64.5% seizures; moderate 20.6% / 25.8%; low 62.8% / 9.7% | 0.75 | 2.1x |
| Karoly 2020 NeuroVista iEEG cycles, cohort means | 20.5% / 59.5%; 23.9% / 27.5%; 55.6% / 13.0% | 0.48 | 1.6x |
| Stirling 2021 best participant P4 (retrospective testing) | S = 83%, τ = 7% | 1.76 | 5.8x |
| EBioMedicine 2023 prospective, above-chance subset (4/6) | S = 52–56%, τ = 14% | 0.40–0.48 | 1.5–1.6x |
| Same study, retrospective testing | S = 56–61%, τ = 22% | 0.27–0.35 | 1.3–1.4x |
| Meisel 2020 wearable (assumes S and τ refer to the same patients) | S = 75.6%, τ = 47.2% | 0.17 | 1.18x |
| Proix 2021 RR 3.7 / 9.4, *assuming* the pro-ictal state covers 20% of time (not reported) | two-state | 0.20 / 0.59 | 1.2x / 1.8x |

What these numbers suggest:
- **Typical size of the gain.** At cohort level, clinically meaningful seizure forecasts carry about 0.2 to 0.75 nats per event over a constant rate. Only the best single patients, recorded directly from the brain, reach 1.8 to 3.5 nats.
- **Our target.** 3.9 nats over ETAS, itself a strong baseline, is larger than any cohort-level result found here. It is comparable only to the best single NeuroVista patient.
- **Large relative risks give modest information.** An RR of 3.7 to 9.4 between pro-ictal and low states yields only about 0.2 to 0.6 nats per event. The information is high only when the high-risk state is both rare and holds most of the events.
- **Strong simple baselines.** On held-out data, the time-of-day predictor nearly matched the Kaggle winners (0.743 vs 0.753). Prospectively, a moving average matched the deep-learning diary model (BSS −0.01). The seizure counterpart of "ETAS plus 1.2x" is roughly "cycles or moving average plus close to zero."
- **The information came from the state proxy, not the event record.** Event-history-only features (recent seizures, weekly distribution) were informative in far fewer patients than the IEA-cycle feature: 0 to 27% vs 66 to 83% for daily forecasts (Proix). The signal came from a densely sampled proxy of the hidden brain state.
- **Comparison with our numbers.** Our held-out catalog gain of 1.2x (0.18 nats) is in the same range as wearable-only forecasting (about 0.17 nats). It is below diary-cycle forecasting over a constant rate (about 0.75 nats), but our figure is measured over ETAS, not over a constant rate.

### Gaps
- I did not read the original Cook 2013 abstract (repository summary only). The 11/15 vs 9/15 discrepancy is unresolved, and per-patient time in warning in the advisory phase was not obtained.
- Per-patient sensitivity and time in warning for the 2016 contest algorithms appear only in figures (Kuhlmann 2018, Figs 4–5) that I could not read.
- The published Epilepsia 2020 version of Karoly 2020 was not read; its numbers come from the medRxiv version.
- No 2025–2026 prospective seizure-forecasting trial results were found before the search budget ran out.

## What was the key conceptual shift (from deterministic prediction to probabilistic risk from slow cycles; patient-specific models) and what evidence supports it?

### Takeaway
The field stopped trying to detect a deterministic "preictal state" minutes before a seizure. It now estimates a continuously varying seizure probability, driven largely by patient-specific cycles: daily (circadian) and multi-day, roughly weekly to monthly. These cycles in interictal activity occur in most patients and are stable over years, and seizures cluster on their rising phase. The pre-seizure window is days, not minutes, and models are built per patient.

### Cited Findings
- The workshop was renamed ICTALS in 2017 to "abandon the sole focus on prediction" in favor of a "science of seizure timing." Horizons moved "from minutes to days," and methods moved from deterministic to probabilistic. [Baud et al. 2022 [REV]](https://pmc.ncbi.nlm.nih.gov/articles/PMC9681938)
- The ICTALS 2022 summary ["Seizure forecasting: Where do we stand?", Epilepsia 64(S3):S62–S71, 2023, DOI 10.1111/epi.17546 [ABS]](https://pubmed.ncbi.nlm.nih.gov/36780237/):
  - The field moved from discrete predictions ("a seizure will occur within a set horizon") to probabilistic forecasts of continuously varying risk.
  - That shift requires additional metrics, compared against chance using "constrained stochastic null models."
  - Long-term devices confirmed that interictal epileptiform activity (IEA), seizure risk and seizures follow daily, multi-day and yearly cycles.
- Baud 2018 studied 37 RNS subjects recorded for 3 months to 9.9 years (median 2.3 years). [Baud et al. 2018 [FT]](https://pmc.ncbi.nlm.nih.gov/articles/PMC5758806)
  - Multi-day IEA rhythms appeared in most subjects, with periods mostly 5.5–33 days, stable within each subject over years.
  - The commonest periods were 26–30 days (18 subjects) and 20–22 days (16 subjects).
  - The multi-day amplitude exceeded the circadian amplitude in 27 subjects (median ratio 1.4).
  - The rhythms persisted with stimulation off. Similar rhythms in men argue against menstrual cycling as the cause.
  - In the 14 subjects with reliable seizure detection, seizures were phase-locked to the circadian rhythm in 12 and to the multi-day rhythm in 13, preferentially on the rising phase.
  - Multi-day phase-locking was tighter at lower seizure rates (r = −0.7).
  - The authors suggest the pre-seizure window may span days rather than hours, and that the findings challenge a direct, generalizable link between IEA and seizures.
- Leguia 2021 studied 222 adults from the RNS trial, followed up to 10 years. [Leguia et al. 2021, JAMA Neurol 78(4):454–463, DOI 10.1001/jamaneurol.2020.5370 [ABS]](https://pubmed.ncbi.nlm.nih.gov/33555292/)
  - Circadian seizure cycles were found in 89% (76/85), multi-day in 60% (112/186) and yearly in 12% (24/194).
  - Mean phase-locking value was 0.34 for both circadian and multi-day cycles, and 0.17 for yearly cycles.
  - Multi-day IEA periods peaked near 7, 15, 20 and 30 days.
  - Seizures occurred during the rising phase of multi-day IEA cycles regardless of cycle length.
- Karoly 2018 (Lancet Neurol 17(11):977–85), in 1,118 SeizureTracker users. [EurekAlert release [NEWS]](https://www.eurekalert.org/news-releases/510077)
  - Circadian cycles in 80%, weekly in 7–21%, and cycles longer than 3 weeks in 14–22%. 64% had more than one cycle.
  - 11/12 people with intracranial devices had circadian rhythms.
- Karoly 2021 used Fitbit heart rate in 31 people with epilepsy and 15 controls, over about a year. [Karoly et al. 2021, EBioMedicine, DOI 10.1016/j.ebiom.2021.103619 [FT]](https://lirias.kuleuven.be/retrieve/685664)
  - Multi-day heart-rate cycles appeared in 94% (29/31) of people with epilepsy, and also in 12/15 controls. About-weekly cycles were seen in 55% and about-monthly in 29%.
  - Of 19 people analyzed, seizures were locked to at least one heart-rate cycle in 17 and to a multi-day cycle in 10. Only 5 of those 10 were above surrogate expectations.
  - There was no single preferred multi-day phase.
  - The authors cannot establish whether brain and heart cycles are causally linked.
- Proix 2021 built per-subject models. [Proix et al. 2021 [FT]](https://pmc.ncbi.nlm.nih.gov/articles/PMC7968722)
  - Multi-day-phase features gave informative daily forecasts in most subjects; seizure-history features did not.
  - Pro-ictal states lasted about 3–9 days.
  - Phase-locking value correlated with AUC (r = 0.65).
- On patient specificity:
  - Kuhlmann 2018 recommends patient-specific algorithms and avoiding overfitting. [Kuhlmann et al. 2018 [FT]](https://pmc.ncbi.nlm.nih.gov/articles/PMC6136083)
  - A review notes that Stirling 2021's models were retrained weekly on personal data, so they are not an "out-of-the-box" result. [Miron et al. [REV]](https://pmc.ncbi.nlm.nih.gov/articles/PMC12489713/)

### Inferences
- The shift has three parts that map directly onto earthquakes:
  1. Forecast a rate density, not an alarm.
  2. Look for slow modulation of that rate by a hidden loading state (multi-day IEA corresponds to slow-slip or loading-rate cycles), rather than a short deterministic precursor.
  3. Expect periods and phases to differ across units (patients correspond to subduction zones).
- **How strong the evidence is.** The cycles themselves are robust: they appear in thousands of patients and in independent signals (iEEG, diaries, heart rate). Forecasting skill from them is mostly retrospective or pseudo-prospective. The prospective evidence is tiny (n = 6) and mixed, including the 2024 failure of the diary AI against a moving average.
- **A caution for rare events.** Phase-locking was strongest in low-seizure-rate subjects (RR 24.5), but the confidence interval spans 3.4 to 175.9. In the rare-event regime, apparent modulation can be large and almost unconstrained. M6+ analyses face the same problem.
- **Cycles alone may not be specific.** Healthy controls also show multi-day heart-rate cycles (12/15). A cycle in a proxy can be universal while risk modulation exists only in susceptible units, as with tides acting everywhere but mattering only on critically stressed faults.

### Gaps
- Not read: Kuhlmann et al. 2018 Nat Rev Neurol ("Seizure prediction — ready for a new era") and Karoly et al. 2021 Nat Rev Neurol ("Cycles in epilepsy").
- Karoly 2018 numbers come from a press release, not the paper.
- The mechanisms behind multi-day cycles (hormonal, sleep, medication adherence) were not covered.

## How did the field detect and avoid overfitting and hindsight bias (prospective trials, pseudo-prospective splits, surrogate predictors)? What happened to the Epic Sepsis Model in external validation?

### Takeaway
The seizure field's defences are:
- surrogate and randomized-predictor tests that respect the data's structure
- strictly chronological train/test splits with frozen models
- reporting the fraction of patients who beat chance
- calibration and Brier skill
- covert prospective testing

Applied properly, they shrank claims: held-out AUCs fell by about 7%, and a prospective diary AI was no better than a moving average.

The Epic Sepsis Model (ESM) shows the clinical version:
- The developer reported AUC 0.76 to 0.83.
- External validation found 0.63.
- Excluding predictions made after clinicians had already recognized sepsis, it was 0.47, worse than chance: the model's apparent skill came largely from clinicians' own actions.
- Across 9 hospitals it ranged from 0.55 to 0.73.

In a sepsis challenge, decision utility did not transfer to an unseen hospital at all. Prospective deployments (TREWS, Kaiser's Advance Alert Monitor) report mortality benefits, but from non-randomized designs.

### Cited Findings

**Seizure-forecasting defences**
- Surrogate methods and their pitfalls (Andrzejak et al. 2009):
  - Seizure-time surrogates (Andrzejak 2003) shuffle seizure times and keep the measure profile.
  - Measure-profile surrogates (Kreuz 2004) randomize the profile instead.
  - Alarm-time surrogates (2009) resample alarm times, with 19 surrogates per patient for a nominal 5% level.
  - Analytic bounds under a Poisson null come from Winterhalder 2003; random predictors use periodic or Poisson alarms.
  - In simulations, the analytic Poisson-null test was falsely rejected in 7.8% of cases (up to 10.5%) when the null was true.
  - A nonstationary predictor with *no* real power beat the analytic chance estimate in almost 80% of patients.
  - [Andrzejak et al. 2009 [FT]](https://upf.edu/documents/229517819/232450661/Andrzejak_ClinNeurophysio2009/6c6622e2-a905-d7d9-c6f4-7845392959d2)
- Proix 2021's safeguards. [Proix et al. 2021 [FT]](https://pmc.ncbi.nlm.nih.gov/articles/PMC7968722)
  - 200 surrogates per feature: seizure-time shuffling (a memoryless null) for seizure-based, circadian and weekly models, and cycle-phase randomization for IEA features.
  - False discovery rate α = 0.05 across subjects, and a strictly chronological split.
  - Stated limitation: phase estimation was non-causal and "not directly usable in real time." Self-report data are not public.
- Recommended practice (Baud 2022). [Baud et al. 2022 [REV]](https://pmc.ncbi.nlm.nih.gov/articles/PMC9681938)
  - Build surrogates by shuffling inter-seizure intervals, and assess performance over the whole clinical period.
  - Test covertly "for a year or more" before showing forecasts to patients.
  - Report the curve of sensitivity vs time in warning, plus sensitivity and time in warning at a chosen threshold.
  - Report reliability curves, calibration, resolution and Brier skill per individual, and the fraction of patients beating chance, not just averages.
  - Barriers: causal real-time phase estimation of multi-day rhythms is unsolved, and the one prospective trial showed no patient benefit.
- The 2016 Kaggle contest's design. [Kuhlmann et al. 2018 [FT]](https://pmc.ncbi.nlm.nih.gov/articles/PMC6136083)
  - Held-out data came after the test data in time, which came after the training data, to avoid in-sample testing.
  - Interictal clips excluded the 3 h before and 4 h after seizures.
  - The authors call the pseudo-prospective results "hypothesis generating."
- A review cites the ILAE/Beniczky–Ryvlin framework, which grades studies from phase 0 (exploratory) to phase 4 (large in-field validation). [Miron et al. [REV]](https://pmc.ncbi.nlm.nih.gov/articles/PMC12489713/)
  - Forecasting studies should state the chance baseline, the periods assessed, seizure definitions and rules for seizure clusters.
  - It calls for a shared benchmark dataset for out-of-sample validation.
- Label noise: a prospective subcutaneous EEG study (SUBER) compared diaries with EEG. [SUBER study, medRxiv 10.1101/2024.11.16.24317163 [PRE][FT]](https://medrxiv.org/content/10.1101/2024.11.16.24317163v1.full-text)
  - It recorded 10 patients for about 72,000 hours and 754 EEG-confirmed seizures.
  - Diary vs EEG agreement had a median F1 of 0.56.
  - It reports no forecasting metrics.
- In 4 of 8 NeuroVista subjects, high-risk forecasts trained on self-reported seizures were not significantly different from random. [Karoly et al. 2020, medRxiv [PRE]](https://www.medrxiv.org/content/10.1101/2019.12.19.19015453.full.pdf)
- From the 2024 prospective diary study: unverified pre-enrollment diaries "can skew forecasting metrics in favor of underperforming tools," and group pooling hides individual failures. [PMC11166505 [FT]](https://pmc.ncbi.nlm.nih.gov/articles/PMC11166505)

**Clinical early-warning systems**
- External validation of the Epic Sepsis Model (ESM) at Michigan Medicine. [Wong et al. 2021, JAMA Intern Med 181(8), DOI 10.1001/jamainternmed.2021.2626 [FT]](https://pmc.ncbi.nlm.nih.gov/articles/PMC8218233)
  - Cohort: 27,697 patients and 38,455 hospitalizations, Dec 2018 to Oct 2019. Sepsis occurred in 7%.
  - Hospitalization-level AUC was 0.63 (0.62–0.64), vs Epic's reported 0.76–0.83. Time-horizon AUCs were 0.72–0.76.
  - Including scores up to 3 h *after* onset raised the AUC to 0.80.
  - At score ≥6: sensitivity 33%, specificity 83%, PPV 12%, NPV 95%.
  - Alerts fired in 18% of all hospitalizations. Number needed to evaluate: 8 at first alert, and 109 at the 4-h horizon.
  - The model missed 67% of sepsis cases (1,709). It flagged only 183 (7%) septic patients who had not received timely antibiotics. Median lead time was 2.5 h.
- ESM evaluated relative to when clinicians recognized sepsis (University of Michigan). [NEJM AI 2024;1(3), "Evaluation of Sepsis Prediction Models before Onset of Treatment" (NSF PAR record) [ABS]](https://par.nsf.gov/biblio/10522981)
  - Cohort: 77,582 hospitalizations, 2018–2020; sepsis in 4.9%.
  - AUROC was 0.62 (0.61–0.63) using all predictions.
  - Excluding predictions made after clinical recognition (antibiotics, fluids, blood culture or lactate), it was 0.47 (0.46–0.48).
  - The University of Michigan news headline: ["Widely used AI tool for early sepsis detection may be cribbing doctors' suspicions" [NEWS, headline only]](https://cse.engin.umich.edu/stories/widely-used-ai-tool-for-early-sepsis-detection-may-be-cribbing-doctors-suspicions)
- ESM across 9 hospitals in one network. [Lyons et al. 2023, JAMA Intern Med, DOI 10.1001/jamainternmed.2022.7182 [FT]](https://pmc.ncbi.nlm.nih.gov/articles/PMC10071393)
  - 806,696 encounters, 2020–2022.
  - Discrimination (C-statistic) ranged from 0.55 at the largest hospital to 0.73.
  - It was worse where sepsis incidence (r −0.80), comorbidity burden (r −0.78) and cancer prevalence (r −0.86) were higher.
  - An Epic update recommends local training data and a revised sepsis-onset definition.
- PhysioNet/CinC 2019 sepsis challenge. [Reyna et al. 2020, Crit Care Med 48(2):210–217, DOI 10.1097/CCM.0000000000004145 [FT]](https://pmc.ncbi.nlm.nih.gov/articles/PMC6964870)
  - Training data: 40,336 patients from hospital systems A and B.
  - Hidden test set: 24,819 patients from A, B and a third system, C, for which no training data were given.
  - 104 teams submitted 853 entries.
  - Discrimination (AUROC) ranks correlated well across hospitals (ρ 0.94–0.97).
  - Utility-score ranks, which measure decision value, correlated about 0 between C and the others (−0.033 and 0.013), vs 0.949 between A and B.
  - Algorithms that encoded hospital-specific data-collection behavior underperformed on the hidden data.
- TREWS sepsis early-warning system, prospective but non-randomized, at 5 hospitals. [Adams et al. 2022, Nat Med, DOI 10.1038/s41591-022-01894-0 [FT]](https://www.nature.com/articles/s41591-022-01894-0)
  - 590,736 encounters were monitored. Alerts fired in 42,089 (7.1%), and 13,680 (2.3%) met sepsis criteria.
  - The primary cohort was 6,877 septic patients alerted before antibiotics. Confirming the alert within 3 h (61% of them) was associated with:
    - adjusted absolute mortality reduction of 3.3% (1.7–5.1%), and relative reduction of 18.7% (9.4–27.0%; the Results section gives 18.18%)
    - 0.26 points less organ-failure (SOFA) progression
    - 11.6 h shorter length of stay
  - A companion paper, as cited there, reports 82% of sepsis cases flagged and a 1.85-h shorter median time to first antibiotic order.
  - Stated limitations: residual confounding by provider factors, and a single region.
  - A commentary reports unadjusted mortality of 14.6% vs 19.2%. It notes that providers who respond to alerts may be more attentive care teams, and suggests step-wedge randomization. [Kennedy & Rudd 2022, Cell Rep Med, DOI 10.1016/j.xcrm.2022.100746 [FT]](https://pmc.ncbi.nlm.nih.gov/articles/PMC9512693)
- Kaiser Advance Alert Monitor (AAM), with staggered deployment across 19 hospitals, 2016–2019. Observational: hospital-level relative risks ranged from 0.9 to 1.5. [Escobar et al. 2020, NEJM 383:1951–1960, DOI 10.1056/NEJMsa2001090 [FT]](https://pmc.ncbi.nlm.nih.gov/articles/PMC7787261)
  - 548,838 hospitalizations.
  - The alert threshold was at least an 8% risk of deterioration within 12 h, producing about 1 alert per day per 35 patients. C-statistic 0.82, sensitivity 49%.
  - Adjusted 30-day mortality RR was 0.84 (0.78–0.90): about 3.0 fewer deaths per 1,000 eligible patients, or roughly 520 per year.

### Inferences
- The common failure modes:
  1. Skill is measured on the developer's own data and time period.
  2. Evaluation windows include information produced by the event process or by responders: post-recognition predictions in sepsis, non-causal phase estimation in seizures.
  3. Pooling across units hides that many units are at chance: the diary AI's group AUC was 0.82 while individual AUC was 0.43, and ESM ranged from 0.55 to 0.73 across hospitals.
  4. Naive Poisson nulls inflate false positives for nonstationary or clustered processes (Andrzejak).
- The fixes that worked: chronological splits with frozen models; surrogates that respect the data's structure; per-unit reporting; calibration and Brier skill; independent external sites; and pre-registered prospective periods.
- Typical shrinkage:
  - Kaggle, contest to held-out: about −6.5 to −6.7% of AUC.
  - ESM: 0.76–0.83 at the developer, 0.63 externally, 0.47 before clinical recognition.
  - Diary AI: group AUC 0.86 retrospectively, individual AUC 0.43 prospectively.
  - Our collapse from 6x on training years to 1.05x on unseen years fits this pattern for flexible models and small target counts.
- Even modest discrimination (C-statistic 0.82, sensitivity 49%) can be associated with mortality benefit when it triggers a cheap, well-defined action. Those outcome claims are observational and confounded, though, and say nothing about raw forecasting skill.

### Gaps
- The exact top utility scores of the PhysioNet 2019 challenge (Table 2, an image) were not extracted.
- Prospective validation of Epic's updated sepsis model: an OHSU record titled "Multicenter prospective validation of an updated proprietary sepsis model" exists, but the fetch failed.
- External validations of the Epic Deterioration Index were not retrieved.
- Early seizure-prediction claims (Lehnertz & Elger 1998, Martinerie 1998, Le Van Quyen 2001) were not read directly. Mormann 2005/2007 was seen only through Andrzejak 2009.

## Earthquake analogues: are there documented multi-day to multi-year cycles in seismicity (tidal modulation, seasonal hydrological loading, slow-slip recurrence, foreshock activity cycles) and how much do they modulate rates?

### Takeaway
Yes, but the modulation is small for tides and seasons and moderate only for slow-slip cycles:
- **Tides, globally:** about 0.5 to 1% excess for small shallow events, and not significant for M≥4 or deep events (Métivier 2009). The effect is stronger for shallow thrusts under large ocean tides (Cochran 2004).
- **Tides and event size:** tidal stress is reported to lower b-values (Ide 2016). This was replicated at a volcanic seamount and is mixed in a 2022 global study.
- **Seasonal hydrological loading:** "modest", with stress changes under 1 kPa.
- **Slow slip:** the strongest documented multi-year cycle is periodic slow slip off NE Japan (1 to 6 years). During its active phases, declustered M≥5 rates were 2.0 to 2.8x higher offshore Sanriku.
- **Foreshocks:** claims shrank from 72% of mainshocks to 33% significant and 18% unexplained once background variability was modeled.

### Cited Findings
- Ide, Yabe & Tanaka 2016 (Nat Geosci, DOI 10.1038/ngeo2796); primary paper not read.
  - From Nature's news coverage [Nature news 2016 [NEWS]](https://www.nature.com/articles/nature.2016.20551):
    - The study used Japanese, Californian and global catalogs, and asked whether more than 10,000 earthquakes of about M5.5 grew to M8+.
    - Tidal stress over the 15 days before each event was ranked from 1 to 15.
    - The fraction of large to small earthquakes rose with tidal stress amplitude. The 2010 Chile and 2011 Tohoku earthquakes occurred near maximum tidal strain.
    - Ide said the tidal effect is "too small to take some actions."
  - From an expert-reaction page [SciMex [NEWS]](https://www.scimex.org/newsfeed/large-earthquakes-may-be-associated-with-high-tides):
    - The 2004 Sumatra, 2010 Maule and 2011 Tohoku earthquakes all occurred during high tidal stress amplitude. Small earthquakes showed no clear correlation.
    - Critic Mark Quigley (Univ. Melbourne) noted that tidal shear stress on the Tohoku fault was below ±0.3 kPa, against MPa-level rupture stresses. He said tidal triggering has no "real practical utilization" for hazard.
  - A later paper summarizes the study as follows. [Tan et al., arXiv 1810.04333 [PRE][FT]](https://ar5iv.labs.arxiv.org/html/1810.04333)
    - b decreased with increasing tidal shear-stress ranking.
    - The relationship was unclear below Mw 6.5 in the Global CMT catalog.
    - Ide et al. attributed the effect to enhanced slow slip.
- Axial Seamount, a volcano with strong tides. [Tan, Waldhauser, Tolstoy & Wilcock, GRL; arXiv version 1810.04333 [PRE][FT]](https://ar5iv.labs.arxiv.org/html/1810.04333)
  - Tidal stress was ±20 kPa, with about 35,000 events above Mc 0.1 in the 3 months before the 2015 eruption.
  - Above about 5 kPa, b decreased by about 0.03 per kPa of vertical stress (about 0.09 per kPa of Coulomb stress).
  - The low-stress group had b = 1.46 ± 0.01 and the high-stress group 1.33 ± 0.01 (p < 1%).
- Zaccagnino, Telesca & Doglioni 2022, using USGS Mw≥6 events from 2001–2021. This partly conflicts with Ide 2016 on the largest events. [Sci Rep 12:7109, DOI 10.1038/s41598-022-11328-z [FT]](https://www.nature.com/articles/s41598-022-11328-z.pdf)
  - b is inversely related to tidal Coulomb stress.
  - Events above about Mw 8 "seem not to be significantly afected by tidal stress", and the tidal effect is "second order."
  - Per-sequence correlations ranged from 0.05 to 0.29, but declustered values were near zero (−0.03 to 0.07).
  - Mixing tectonic settings may explain a b-vs-tide anomaly at Mw < 6.5.
- Métivier et al. 2009 used 442,412 NEIC events from 1973–2007 (M2.5–9). [EPSL 278:370–375, DOI 10.1016/j.epsl.2008.12.024 [FT]](https://www.ipgp.fr/~lalmetiv/metivier_etal_epsl2009.pdf)
  - Small, shallow events were about 0.5–1.0% more probable at maximum tidal displacement.
  - Across the whole catalog, the anomaly is attributable to about 0.2–0.3% of events.
  - M≥4 or deep events were not significant (semi-diurnal significance 37.9%).
  - Tidal stresses are below about 4 kPa, vs stress drops of 0.1–10 MPa.
- Cochran, Vidale & Tanaka 2004 (Science) studied more than 2,000 M≥5.5 earthquakes worldwide from 1977–2000. [ScienceDaily 2004 [NEWS]](https://sciencedaily.com/releases/2004/10/041022103948.htm)
  - For very large tides (over 2 m), three-quarters of the earthquakes occurred when tidal stress encouraged failure. The chance of this being random is below 1 in 10,000.
  - In California, tides change rates "at most one or two percent."
- Tanaka & Asano (JpGU 2012) analyzed 2,330 Mw≥4.0 events off NE Japan from June 2003 to Oct 2011. The related GRL paper (10.1029/2012GL051179) was not read. [JpGU abstract [ABS]](https://www2.jpgu.org/meeting/2012/session/PDF/S-SS39/SSS39-03_e.pdf)
  - There was no significant tidal correlation overall.
  - In a 200-km region including the Tohoku epicenter, interplate Mw≥4.8 events reached p = 0.08%.
  - p stayed below 5% for "about a decade" before the mainshock, and rose to 50% afterwards.
- Seasonal hydrological loading, from 3,689 declustered M≥2 focal mechanisms in California, 2006–2014. [Johnson, Fu & Bürgmann 2017, Science, DOI 10.1126/science.aak9547 [FT]](https://escholarship.org/content/qt9g40m9mk/qt9g40m9mk.pdf?t=pgopn2)
  - Seasonal Coulomb stress changes are below 1 kPa on most San Andreas strike-slip faults.
  - The modulation slope (the paper's normalized excess, NEx) was 22.5 ± 18.2 NEx/kPa for strike-slip events, over a stress range of −1.1 to 1.6 kPa.
  - Dip-slip events respond to stressing rate instead (12.5 ± 5.9 NEx/kPa/yr).
  - Historic M≥5.5 events (N = 137, 1781–2012) give 14.5 ± 9.6 NEx/kPa.
  - The abstract calls the modulation "modest."
- Periodic slow slip off NE Japan. [Uchida et al. 2016, Science 351:488 [FT]](https://www.ncedc.org/ftp/outgoing/burgmann/REPRINTS/Uchida_Science2016.pdf)
  - Detection used 6,126 repeating earthquakes in 1,515 sequences over up to 28 years, checked against GPS.
  - Slow-slip periods were 1–6 years: 3.0 ± 0.1 years offshore Sanriku and 2.7 ± 0.6 years near-shore. Slip rate varied from 0 to 290% of the 7.4 cm/yr plate rate.
  - M≥5 earthquakes, 1984–2011: 6.2x (offshore) and 3.3x (near-shore) as many occurred in positive slip-rate phases.
  - After declustering, the ratios were 2.0–2.8x offshore and about 1.2x near-shore. Chance probability was about 0% (n = 194 offshore, 68 near-shore).
  - Back-extrapolated to 1956–1983, the ratio was about 2x.
  - The 2011 Tohoku earthquake occurred in a positive phase. Repeaters accelerated before M≥5, M≥6 and M≥7 mainshocks.
  - The authors say forecasts "can be improved" by considering cyclic loading-rate changes, but give no quantified gain.
- Foreshocks: Trugman & Ross 2019 estimated that 72% of southern California mainshocks have foreshock sequences. A reanalysis found otherwise. [van den Ende & Ampuero 2020, GRL, DOI 10.1029/2019GL086224 [ABS]](https://library.kab.ac.ug/Record/doaj-art-df5cf03d888e4bab80f60fb61a1d5307/Description)
  - Only 15/46 (33%) mainshocks had significantly elevated rates.
  - After accounting for fluctuations in background seismicity, 18% remained unexplained.
  - Even in a highly complete catalog, "most earthquakes show no detectable foreshock sequence."

### Inferences
- Converting these modulations to nats (my calc):
  - **Uchida, offshore Sanriku, declustered (RR 2.0–2.8):** 0.06–0.12 nats per event (1.06–1.12x). This assumes positive and negative phases each cover half the time, which I did not see stated.
  - **Uchida undeclustered (RR 6.2):** 0.29 nats (1.34x). Most of that is clustering that ETAS already models.
  - **Tidal timing at 0.5–1% modulation:** about ε²/4, i.e. 10^-5 to 10^-4 nats per event, which is negligible.
  - **Cochran's large-tide subset (75% vs 50% of events):** 0.13 nats per event, but only for the small fraction of events under the largest ocean tides.
- **The b-value route** (illustrative; my calc). A tide-linked drop Δb shifts the M6+ share of M≥Mc events by 10^(Δb·(6−Mc)). With Δb = 0.1 and Mc = 4.5, that is about 1.4x during high-tidal-stress windows. Δb for M6+ subduction events is not established, and Zaccagnino found little effect above about Mw 8.
- **The closest analogue to multi-day IEA is the slow-slip loading cycle (Uchida).** It has multi-year, zone-specific periods, modulates moderate-event rates, and a great earthquake fell in a positive phase. But the zone-level signal is weaker (about 2–3x declustered, vs RR 3.7–9.4 for seizures), and the phases come from repeaters and GNSS, not from an event catalog.
- **The two systems are structured in opposite ways.** In epilepsy, self-excitation (the recent-seizures feature) is weak and cycles carry most of the information. In earthquakes, self-excitation dominates (ETAS 6x, about 1.8 nats, over a smoothed map) and the known cycles are weak. Seizure-sized gains from cycles should not be expected for earthquakes.
- **Hindsight risk.** Tanaka & Asano and Ide 2016 look like hindsight-fitted seizure precursor claims: the region and magnitude threshold were chosen around a known mainshock, and I found no prospective test. Uchida's phases come from smoothed series over the full record, so it is unclear whether they could be estimated causally in real time. This is the same non-causal-phase problem Proix flagged.

### Gaps
- The Ide 2016 primary paper was not read, so its b-value numbers are not reported here.
- Not retrieved: Beeler & Lockner 2003 (the rate-and-state explanation of weak tidal correlation), Bollinger 2007 (Himalayan seasonality), and slow-slip recurrence and modulation for Cascadia, Hikurangi or Guerrero.
- What I read does not say what fraction of time Uchida's positive and negative phases each cover, nor whether the phase can be estimated causally.
- Bletery & Nocquet 2023 and its critiques were outside this assignment.

## What transfers to earthquake forecasting with public data, and how plausible is each transfer?

### Takeaway
The methodological lessons transfer strongly and can be used now:
- frozen chronological validation plus a covert prospective period
- surrogate nulls built on ETAS rather than Poisson
- per-zone reporting of how many of the 57 zones beat ETAS
- calibration and Brier skill
- leakage audits for real-time information
- leave-zone-out tests

The substantive lesson, slow cycles in a measured proxy of the hidden state, is plausible only where a dense proxy exists (GNSS, repeating earthquakes). By the seizure numbers it would add tenths of a nat, not 3.9. Seizure forecasting never approached 50x at population level, even with intracranial electrodes. Its roughly 33x cases are single patients with direct brain recordings.

### Cited Findings
- Event-history-only features vs the state-proxy cycle (Proix, daily forecasts): recent seizures were informative in only 11–27% of patients and the weekly distribution in 0%, vs 66–83% for multi-day IEA phase. [Proix et al. 2021 [FT]](https://pmc.ncbi.nlm.nih.gov/articles/PMC7968722)
- Simple baselines matched complex models on unseen data:
  - The circadian-only predictor scored held-out AUC 0.743, vs 0.753 for the contest winner. [Kuhlmann et al. 2018 [FT]](https://pmc.ncbi.nlm.nih.gov/articles/PMC6136083)
  - The moving average matched the deep-learning diary model prospectively (BSS −0.01). [PMC11166505 [FT]](https://pmc.ncbi.nlm.nih.gov/articles/PMC11166505)
  - The hourly gain of cycle forecasts over time of day was marginal (p = 0.047). [EBioMedicine 2023 pilot [FT]](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10300292/)
- Leakage from responders' actions: the Epic Sepsis Model's AUROC fell from 0.62 to 0.47 once predictions made after clinical recognition were excluded. [NEJM AI 2024 [ABS]](https://par.nsf.gov/biblio/10522981)
- Non-causal processing: Proix's phase estimation was non-causal. [Proix et al. 2021 [FT]](https://pmc.ncbi.nlm.nih.gov/articles/PMC7968722) Baud 2022 lists causal real-time phase estimation as unsolved. [Baud et al. 2022 [REV]](https://pmc.ncbi.nlm.nih.gov/articles/PMC9681938)
- Generalization to new sites:
  - In the PhysioNet challenge, decision-utility ranks did not transfer to the unseen hospital, even though AUROC ranks did. [Reyna et al. 2020 [FT]](https://pmc.ncbi.nlm.nih.gov/articles/PMC6964870)
  - ESM ranged from 0.55 to 0.73 across 9 hospitals. [Lyons et al. 2023 [FT]](https://pmc.ncbi.nlm.nih.gov/articles/PMC10071393)
- Minimum data per unit: Proix required at least 20 seizures per subject [Proix et al. 2021 [FT]](https://pmc.ncbi.nlm.nih.gov/articles/PMC7968722); the Karoly 2020 diary cohort required at least 30 [medRxiv [PRE]](https://www.medrxiv.org/content/10.1101/2019.12.19.19015453.full.pdf); the 2023 pilot trained on 10 [EBioMedicine 2023 [FT]](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10300292/).
- Rate modulation by slow slip, declustered, was 2.0–2.8x offshore Sanriku and about 1.2x near-shore. [Uchida et al. 2016 [FT]](https://www.ncedc.org/ftp/outgoing/burgmann/REPRINTS/Uchida_Science2016.pdf) Tidal modulation is about 0.5–1% for small shallow events and not significant for M≥4. [Métivier et al. 2009 [FT]](https://www.ipgp.fr/~lalmetiv/metivier_etal_epsl2009.pdf)
- Recommended reporting: the fraction of units beating chance, per-unit Brier skill and calibration, and covert testing for at least a year. [Baud et al. 2022 [REV]](https://pmc.ncbi.nlm.nih.gov/articles/PMC9681938)

### Inferences
Transfers ranked by plausibility, with the size of gain to expect (my reasoning):

1. **Evaluation protocol.** Plausibility high; value high; achievable now with ComCat.
   - Freeze models trained on data before a cutoff, then run a covert pseudo-prospective or real-time period before believing any gain.
   - Build surrogates for every candidate signal using ETAS-simulated catalogs or phase-randomized versions of the signal. Do not use Poisson shuffles: Andrzejak showed that Poisson nulls give false positives for nonstationary predictors.
   - Report how many of the 57 zones beat ETAS and the per-zone gain distribution, not only the pooled gain. Pooling hid failures in the diary study (group 0.82 vs individual 0.43) and in ESM (0.55–0.73 across sites).
   - Add Brier skill and reliability curves to the log-likelihood gain.
   - Show a sensitivity vs space-time-in-warning curve, measured relative to ETAS-weighted space-time (the Molchan diagram's analogue of time in warning). This makes seizure and earthquake numbers directly comparable.
2. **Strong simple baselines.** Plausibility high.
   - ETAS plays the role of the seizure field's moving average or time-of-day model. Complex models rarely beat those on unseen data.
   - Next to test: ETAS plus one slowly varying, zone-specific background-rate term (a "cycle" term) with very few parameters, before any large model.
3. **Leakage audits.** Plausibility high.
   - Earthquake versions of ESM's "cribbing clinicians":
     - catalog features computed from the final, revised ComCat rather than what existed at forecast time (late-added events, magnitude updates, retroactive aftershock detection)
     - centered smoothing or non-causal filtering of rate or GNSS series, the same problem as Proix's non-causal phase
     - completeness improving over time in step with the test years
   - The 1-hour reporting delay is the right instinct. Extend it to realistic catalog versions if archived snapshots exist (not researched here).
4. **Leave-zone-out generalization.** Plausibility high.
   - PhysioNet's hospital C suggests that discrimination can transfer while decision value does not.
   - Expect larger drops in zones unlike the training set, for example by tectonic style or catalog quality.
5. **Zone-specific models, analogous to patient-specific ones.** Plausibility moderate; limited by data.
   - Seizure studies needed 10 to 30+ target events per unit, and most zones have far fewer M6+ events.
   - Seizure forecasting succeeded by modeling a dense proxy (IEA) rather than the rare target. The earthquake equivalent is to model M≥4.5–5 activity or slow-slip indicators and transfer the result to M6+ through magnitude scaling.
   - Pooling across zones (hierarchically) would be needed.
6. **Slow cycles in a measured hidden-state proxy (the multi-day IEA analogue).** Plausibility moderate in zones with dense GNSS; low from ComCat alone.
   - Uchida-type slow-slip modulation (declustered 2.0–2.8x for M≥5) converts to about 0.06–0.12 nats per event. Even generous assumptions give tenths of a nat.
   - Repeating-earthquake detection needs waveform similarity, which an event catalog does not provide. GNSS time series are the public route; their coverage was not researched here.
7. **Tides.** Plausibility very low as a timing predictor; speculative as a criticality index.
   - Tidal timing is worth about 10^-4 nats.
   - A slowly varying "tidal-sensitivity" or b-value index (Tanaka & Asano; Ide 2016) is the closest analogue to "rising IEA," but the evidence is retrospective, with regions chosen after the fact.
   - It would need a pre-registered, surrogate-tested evaluation across all zones.
8. **Seasonal loading.** Plausibility low: the effect is "modest," under 1 kPa, and mainly documented in California.
9. **Foreshock-pattern features.** Plausibility low: most mainshocks lack detectable foreshocks, and what exists is largely captured by ETAS.

**Overall.** The seizure evidence argues that 3.9 nats over ETAS is unlikely from catalog-derived cycles. Population-level seizure forecasts gave about 0.2 to 0.75 nats over a *constant* rate, and roughly zero over strong simple baselines. Reaching 3.9 nats would take a directly measured state variable that is tightly coupled to failure. The seizure field had that only in its best single patients, recorded with intracranial electrodes.

### Gaps
- I found no study that applies seizure-cycle forecasting methods directly to earthquake catalogs.
- The 2025–2026 literature sweep was not possible: the search budget ran out.
- Public GNSS coverage of the 57 zones, and whether archived real-time ComCat snapshots exist, were not researched.
- Sources not read:
  - Kuhlmann et al. 2018 Nat Rev Neurol
  - Karoly et al. 2021 Nat Rev Neurol ("Cycles in epilepsy")
  - the Ide et al. 2016 primary paper
  - Johnson et al. 2017 JGR (stress models of loading cycles)
  - the original Cook 2013 abstract (only a repository summary was read)
