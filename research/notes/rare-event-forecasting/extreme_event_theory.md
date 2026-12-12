# Extreme-event prediction theory (precursors, rare-event methods, rogue waves, sim-to-real ML, predictability bounds) and what transfers to M6+ subduction-zone forecasting

Units used throughout: gain per target event G = exp(mean log-likelihood difference per event). ln G is in nats; log2 G in bits. Our targets in these units: 50x over ETAS = ln 50 = 3.91 nats (5.64 bits) per M6+ quake. Combined with ETAS's 6x over the smoothed map (1.79 nats), that is 300x (5.70 nats) over the smoothed map. Current held-out catalog gain beyond ETAS is 1.2x (0.18 nats). Overfit models reach 1.05x (0.05 nats) on unseen years. (These are my conversions of our numbers.)

## Q1. What general principles decide whether an extreme event is predictable (observability of precursors, time-scale separation, intermittency), and how do earthquakes score on each?

### Takeaway
Every documented success in rogue waves, turbulence, climate and lab faults had four things: (i) a measurable state variable that carries the precursor; (ii) a finite-time instability or slow variable that leads the event by a resolvable margin; (iii) a deterministic or bifurcation-like route, not a purely noise-triggered jump; (iv) many examples, real or simulated. With public catalogs, earthquakes score poorly on all four. Stress is unobserved. The cascade trigger is a stochastic small event. Magnitudes look independent of history. M6+ examples are scarce. Lab faults pass (i) and (ii) only because sensors sit on a quasi-periodic fault.

### Cited Findings
**Observable indicator, and how skill is defined**
- Farazmand and Sapsis define an extreme event by a threshold (f(u) > f_e). They judge an indicator g by P_ee, the conditional probability of an extreme in a future window given g. A skillful indicator has P_ee ≈ 0 below a threshold and ≈ 1 above it, with a sharp transition and low false-positive and false-negative rates. Once an indicator is known, prediction is "purely data-driven", provided the indicator can be measured. They state that "a systematic framework for discovery of indicators of extreme events from data is missing", and list earthquakes among systems whose governing equations are unknown. They also note that reliable predictive models for earthquakes are "not available yet". — [Farazmand & Sapsis, Appl. Mech. Rev. 71(5):050801 (2019), arXiv version](https://ar5iv.labs.arxiv.org/html/1803.06277); [MIT DSpace record](https://dspace.mit.edu/handle/1721.1/129798)
- Kolmogorov flow (2D Navier-Stokes, Re = 40, forcing wavenumber k_f = 4). The extreme energy-input bursts come from a triad energy transfer, and the indicator is g = −|a(1,0)|, the amplitude of one Fourier mode. P_ee ≈ 0 for g < −0.5, ≈ 1 for g > −0.3, and 0.5 at g ≈ −0.39. Skill decays with lead time: for prediction windows [t1, t1+1], "for t1 > 4 the indicator loses any predictive power". — [Farazmand & Sapsis](https://ar5iv.labs.arxiv.org/html/1803.06277)
- Their rogue-wave indicator projects the wave envelope onto the dangerous length scales and amplitudes. It gives 5.9% false negatives. Even at low indicator values (g < 0.1), P_ee is 0.05 to 0.2, a noisier conditional PDF than the Kolmogorov case. — [Farazmand & Sapsis](https://ar5iv.labs.arxiv.org/html/1803.06277)
- Lab faults: a random forest on about 100 statistical features of continuous acoustic emission predicts time to the next lab failure with R² = 0.89. A naive periodicity model gets 0.3. Variance is the strongest single feature early in the cycle. The apparatus stick-slips quasi-periodically for hundreds of cycles. The authors caution that lab shear rates are orders of magnitude above Earth's (5 µm/s vs cm/yr) and that lab temperatures "in no way resemble those in Earth". — [Rouet-Leduc et al. 2017, GRL (arXiv version read)](https://arxiv.org/pdf/1702.05774)

**Finite-time instability and lead time**
- Cousins and Sapsis studied 1D modified NLS (MNLS) seas with Benjamin-Feir index (BFI) 1.4. Energy localized over a critical length scale triggers nonlinear focusing. Their group-detection predictor was run on 100 runs: it caught all 336 extreme events and raised 91 false alarms (21.3% of alarms). Mean warning time for correct predictions was 153 time units (about 24 wave periods); the abstract cites about 25 wave periods. A Gabor-mode variant costs one convolution and is "nearly as reliable". All results are from simulations, with no field validation. — [Cousins & Sapsis, arXiv 1501.05001; published as J. Fluid Mech. 2016, DOI 10.1017/jfm.2016.13](https://ar5iv.arxiv.org/html/1501.05001); [JFM record](https://www.cambridge.org/core/product/identifier/S0022112016000136/type/journal_article)
- Dematteis, Grafke and Vanden-Eijnden apply large-deviation theory to 1D MNLS with a JONSWAP-like spectrum. Rogue-wave precursors are waves "of regular height" with a specific, identifiable shape. The authors say this could allow early detection but give no lead time. LDT matches 10^6-sample Monte Carlo over about 5 orders of magnitude in probability and stays accurate in the tail where Monte Carlo fails. Output is a hazard over time windows. Set 1 (BFI 0.34, Hs ≈ 3.3 m): an 8 m crest-to-trough wave (4 m amplitude) has about a 50% chance after 11 h and 85% after 30 h. Set 2 (BFI 0.85, Hs ≈ 8.2 m): an 11 m amplitude has about a 50% chance after 3 h. Decorrelation times are about 10 and 3 min. — [Dematteis et al., PNAS 115(5):855–860 (2018), DOI 10.1073/pnas.1710670115](https://pmc.ncbi.nlm.nih.gov/articles/PMC5798321)
- Real-ocean warnings (Breunung & Balachandran 2024, Sci. Rep. 14:16048): an LSTM on CDIP buoys (172 Datawell buoys, 9 sheltered sites excluded; about 880 buoy-years; about 20 billion samples) classifies whether a rogue wave (H/Hs > 2.2) will occur within the lead time. On class-balanced test sets:
  - 1 min lead: about 76% accuracy, 77% of rogue waves caught (2,902 of 3,757), about 25% of non-rogue windows flagged.
  - 5 min lead: about 73% accuracy.
  - Unseen buoys: about 75% accuracy.
  - The authors note that with the real base rate (about 0.14% rogue samples), a trivial "no rogue" classifier scores 99.86% accuracy. — [PMC11258124, DOI 10.1038/s41598-024-66315-3](https://pmc.ncbi.nlm.nih.gov/articles/PMC11258124)
- Häfner, Gemmrich and Jochum (PNAS 2023) used real buoy data: 1.4 billion waves, 158 CDIP buoys, more than 100,000 rogue waves. Crest-trough correlation is the dominant predictor, explaining about one order of magnitude of variation in rogue-wave risk. Steepness, relative depth and directional spread add smaller effects. Without crest-trough correlation, results were "catastrophic". The model predicts the probability for a sea state, not individual waves. Lead time is not addressed. — [Häfner et al., PNAS 120(48):e2306275120, DOI 10.1073/pnas.2306275120](https://pmc.ncbi.nlm.nih.gov/articles/PMC10691345)

**Time-scale separation (a slow, observable variable)**
- ENSO: a CNN makes skillful Niño3.4 forecasts up to about 1.5 years ahead. A heat-map analysis points to physically reasonable precursors. — [Ham et al., Nature 573:568 (2019), DOI 10.1038/s41586-019-1559-7](https://ui.adsabs.harvard.edu/abs/2019Natur.573..568H)
- 14-day heatwaves over France: CNN skill extends up to 15 days ahead from 500 hPa fields, and to "much longer lead times" with soil moisture, the slow variable. — [Miloshevich et al., Phys. Rev. Fluids 8, 040501 (2023), arXiv version](https://arxiv.org/abs/2208.00971); [APS DOI](https://link.aps.org/doi/10.1103/PhysRevFluids.8.040501)

**Bifurcation vs noise-induced transitions (critical slowing down) and when early warnings fail**
- Scheffer et al. argue that generic early-warning signals near tipping points could show whether the probability of a major transition is rising. The signals are critical slowing down, seen as rising variance and autocorrelation. — [Scheffer et al., Nature 461:53–59 (2009), DOI 10.1038/nature08227 (abstract only)](https://ideas.repec.org/a/nat/nature/v461y2009i7260d10.1038_nature08227.html)
- Ditlevsen: variance and autocorrelation must both rise, so detecting one is not enough. Dansgaard-Oeschger events and the last glacial termination are "most probably noise-induced" and show no early warning. — [Ditlevsen, EGU2010-10440 abstract (companion to Ditlevsen & Johnsen 2010 GRL, not read)](https://meetingorganizer.copernicus.org/EGU2010/EGU2010-10440.pdf)
- Boettiger and Hastings: rising variance and autocorrelation appear before *any* large deviation, even in systems with a single stable state, so they are not specific to approaching transitions. Escape times scale as exp(L²/σ²), but the excursion itself takes only ~log(L/σ): rare but fast. They conclude that purely stochastic transitions may never be detectable this way. — [Boettiger & Hastings, arXiv 1307.4415 (preprint version read)](https://arxiv.org/pdf/1307.4415)
- Empirical test across 9 lakes, with 44 transitioning and 242 non-transitioning plankton series (9–30 yr):
  - Best probability of correct classification was 0.59–0.71 (multivariate, expanding windows).
  - Yearly univariate rolling windows scored 0.29, worse than chance.
  - The EWSNet deep-learning classifier was about 41% correct.
  - "No indicator displayed reliability" above 0.5 across resolutions and outcomes.
  - Many of the regime shifts were not critical transitions. — [O'Brien et al., Nat. Commun. 14:7942 (2023), DOI 10.1038/s41467-023-43744-8](https://pmc.ncbi.nlm.nih.gov/articles/PMC10692136/)

**Data abundance**
- Heatwave CNNs trained on 100-year sets have "severely lower predictive skills" than those trained on several thousand simulated years. "Most of the time, training neural networks for predicting extreme heatwaves occurs in a regime of lack of data." — [Miloshevich et al.](https://arxiv.org/abs/2208.00971)

**Earthquake-specific: magnitude independence and surprise events**
- Synthetic ETAS study:
  - Predictability is limited by a stochastic component: Gutenberg-Richter magnitudes are independent of the current rate, so large events can strike at low prior seismicity.
  - The gain rises with target magnitude only as a sample-size effect: N randomly chosen events give the same average gain as the N largest. — [Helmstetter & Sornette, "Predictability in the ETAS model…" (arXiv version; published JGR 2003)](https://arxiv.org/pdf/cond-mat/0208597)
- California: large surprises can strike where there has been no recent activity, "not even small m≥2 events". ETAS "will remain a poor predictor of strong events if no foreshocks raise the forecast". — [Werner, Helmstetter, Jackson & Kagan (arXiv 0910.4981; published BSSA 2011)](https://ar5iv.labs.arxiv.org/html/0910.4981)
- Zhuang and Sornette (2026 preprint):
  - Temporal and spatial predictability come mainly from clustering and from heterogeneous background rates.
  - Strong, practically useful magnitude dependence is "unlikely". The studies they cite conflict.
  - Under ETAS-type clustering, foreshock statistics are largely explained by clustering, so foreshock-based real-time prediction is "statistically fragile". — [Zhuang & Sornette, arXiv 2607.26918 (submitted 29 Jul 2026; PREPRINT)](https://arxiv.org/pdf/2607.26918); [abstract](https://papers.cool/arxiv/2607.26918)

### Inferences
Scorecard for M6+ subduction forecasting from ComCat, by predictability principle:

| Principle | What enabled success elsewhere | Earthquakes with public catalog | Score |
|---|---|---|---|
| Observable precursor state | Full wave field (MNLS sims); buoy elevation (rogue waves); Fourier mode (Kolmogorov); acoustic emission next to the fault (lab) | Stress unobserved; catalog sees only events above completeness; no on-fault sensors | Poor |
| Finite-time instability with lead time | Focusing of a wave group (about 25 periods in sims, 1–5 min in real buoys); triad energy transfer (≤4 time units) | Nucleation physics and its duration not settled; the ETAS cascade means the trigger can be any small event | Poor / unknown |
| Slow observable variable (time-scale separation) | Ocean heat content (ENSO, 1.5 yr); soil moisture (heatwaves) | The slow variable (tectonic stress) is unobserved. Its only proxies are the background rate (already in the smoothed map) and recent events (already in ETAS) | Poor |
| Bifurcation vs noise route | Critical slowing down works only for slow approaches to bifurcations; fails for noise-induced jumps and in real lakes | Branching cascade with independent GR magnitudes is the noise-induced type; foreshocks fragile | Poor |
| Number of examples | >100,000 rogue waves; thousands of simulated years for heatwaves | M6+ per zone are few; record short | Poor |
| Heavy-tail intermittency | In waves and turbulence, the extreme follows a deterministic instability | Under ETAS, magnitude is a random draw, so M6+ predictability ≈ predictability of any event's time and place | Poor |

- Every success in the reviewed fields had either the full relevant state observed (simulations, lab) or a large real dataset of the event itself (buoys). ComCat has neither for M6+. On these principles, a large gain must come from a new observable carrying stress-state information, not from better use of the catalog.
- Real-world rogue-wave prediction is the most mature analog: billions of observations of the actual variable. It gives probability gains of only about 3x at 1-minute lead (calculation in Q4). This is a sobering calibration point for 50x.

### Gaps
- I found no source that quantitatively scores earthquakes against an explicit predictability checklist. The scorecard is my synthesis.
- I did not review the nucleation literature (preslip vs cascade, lab and rate-state nucleation durations). It decides whether the "finite-time instability with lead" criterion can ever be met with geodetic data.
- I found but did not read 2026 preprints on early-warning signals: catalog "critical slowing down" indicators for Japan and Chile ([arXiv 2603.22745](https://arxiv.org/pdf/2603.22745)), dimensionality effects ([arXiv 2609.01164](https://arxiv.org/pdf/2609.01164)), and spatial signals on networks ([arXiv 2608.06608](https://arxiv.org/pdf/2608.06608)). Treat any claims from them as unverified.

## Q2. How do optimal-precursor and active-learning methods find weak precursors with few examples, and have they been applied to earthquakes or seismic-cycle simulations?

### Takeaway
These methods sit on top of a trusted simulator. They spend expensive runs where the output tail is uncertain, not where inputs are common, by weighting with a likelihood ratio w(x) = p_x(x)/p_y(μ(x)), or they solve a variational problem for the most dangerous states. This cuts sample needs by orders of magnitude: about 10^7 to 10^2 for rogue-wave statistics, and 10–20 runs for a platform model with millions of degrees of freedom. Every published success assumes direct access to the system state inside a model. I found no application to earthquake catalogs or seismic-cycle simulators.

### Cited Findings
- **Variational optimal precursors.** The method maximizes the growth of an observable over a horizon τ (f(u(τ)) − f(u0)) over initial states u0. The states are constrained to an approximation of the attractor, which "discards exotic states". Solutions need not be unique, and "the relevance of the local minimizers can only be determined a posteriori". By continuity, trajectories that pass near the optimal u0 also become extreme. It was applied to Kolmogorov-flow bursts and to rogue waves, and extended to 2D water waves. — [Farazmand & Sapsis](https://ar5iv.labs.arxiv.org/html/1803.06277)
- **Sequential sampling for tail statistics (Mohamad & Sapsis 2018).** A Gaussian-process surrogate picks the next sample to shrink the L1 distance between the logs of the upper and lower confidence-bound PDFs; the log puts the emphasis on the tails. Results:
  - Offshore platform in 3D irregular waves (smoothed-particle hydrodynamics, "millions of degrees of freedom"): "only 10-20 carefully selected samples" were needed (4 initial points plus about 10 adaptive ones).
  - Nonlinear oscillator: about 100 samples, nearly an order of magnitude lower error than Latin hypercube sampling.
  - Practical for parameter spaces of about O(10) dimensions, with optimization practical to about O(5). — [Mohamad & Sapsis, arXiv 1804.07240; published PNAS 2018, PubMed 30327341](https://ar5iv.arxiv.org/html/1804.07240); [PubMed](https://www.pubmed.gov/30327341/)
- **Likelihood-weighted active learning in neural operators (Pickering, Guth, Karniadakis & Sapsis 2022).** Ensembles of DeepONets (2 members performed best) use the acquisition a(x) = w(x)σ²(x), with w(x) = p_x(x)/p_μ(μ(x)) as the "danger score". Results:
  - Rogue waves: samples needed fell "from 10^7 to 10^2".
  - SIR pandemic (2D): PDF error below 10^-3 after about 50 iterations from 3 initial samples.
  - 20D Majda-McLaughlin-Tabak (MMT) model: up to 5,000 points; only the likelihood-weighted acquisition (US-LW) avoided double descent.
  - Gaussian processes break down above about 6D.
  - Extremes were found even when the initial data held none. — [arXiv 2204.02488v2; published Nature Computational Science 2022, DOI 10.1038/s43588-022-00376-0](https://arxiv.org/pdf/2204.02488v2); [Nature PDF](https://www.nature.com/articles/s43588-022-00376-0.pdf)
- **Training losses for deep-learning precursors (Rudy & Sapsis).** The output-weighted loss weights squared error by 1/p_y(f(x)). An adjusted version adds a false-positive penalty, and there is also a relative-entropy loss. Kolmogorov flow setup: 4×10^4 time units, 50/10/40 contiguous split, 20 retrainings per setting. Findings by lead time:
  - At lead τ = 2, all the losses perform about equally.
  - At longer leads, the relative-entropy and adjusted output-weighted losses beat the plain output-weighted loss.
  - At τ = 10, plain MSE scores best numerically but badly underestimates the tail density. — [Rudy & Sapsis, arXiv 2112.00825; Physica D venue suggested by the Sapsis lab PDF filename, not verified](https://ar5iv.labs.arxiv.org/html/2112.00825)
- **Large-deviation (instanton) methods.** These find the most likely initial condition leading to an extreme and quantify tails beyond Monte Carlo reach; see the Dematteis et al. numbers in Q1. — [Dematteis et al. 2018](https://pmc.ncbi.nlm.nih.gov/articles/PMC5798321)
- **Rare-event cloning algorithms (Ragone, Wouters & Bouchet 2018).** They adapted the Giardina-Kurchan-Lecomte-Tailleur (GKLT) algorithm, which clones and kills members of an ensemble of 10²–10³ trajectories by a score function, to the PlaSim climate model (about 10^5 degrees of freedom).
  - Cost is "100 to 1,000 times less" than direct sampling.
  - Return times up to about 10^6–10^7 years are reached for about 10^3 model-years of computation.
  - The 1,000-year control run has one 90-day heatwave above 2 K; the biased runs have several hundred.
  - Limits: a score function must be designed for each class of event, and results "may well be model and model resolution dependent". — [Ragone et al., PNAS 115(1):24–29, DOI 10.1073/pnas.1712645115](https://pmc.ncbi.nlm.nih.gov/articles/PMC5776802)
- **Earthquake applications.** My searches turned up none of these methods (variational precursors, likelihood-weighted active learning, GKLT/LDT) applied to earthquake catalogs or seismic-cycle simulators. The closest work is ML on lab faults ([Rouet-Leduc et al. 2017](https://arxiv.org/pdf/1702.05774)) and simulation-to-lab transfer learning ([Wang et al. 2021](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8677738/)); see Q3.

### Inferences
- **How they work with few examples.** They don't extract weak precursors from few *real* examples. They make the simulator produce many extremes cheaply (likelihood-ratio acquisition, GKLT cloning, LDT instantons) or solve for the precursor directly (variational). The data scarcity is moved into simulator fidelity.
- **Plausible earthquake use (my design, no precedent found):**
  - Inside RSQSim or rate-and-state cycle simulators, set the quantity of interest to "M6+ on segment S within Δt".
  - Use likelihood-weighted acquisition or GKLT-style cloning over initial stress states and parameters to harvest many synthetic M6+ events cheaply. RSQSim states can be perturbed and cloned, which GKLT needs.
  - Use the variational formulation to find the "most dangerous" stress configurations.
  - Then ask which *observable* functionals (catalog, synthetic surface displacement) correlate with those configurations.
- **The critical caveat is the last step.** A precursor found in stress space only helps if an observable proxy carries it. These methods cut the cost of describing a known model's tail. They add no information about the real Earth.
- **Likelihood-ratio loss weighting on real M6+ targets.** This is cheap to try and may improve tail calibration. Rudy & Sapsis show the benefit depends on lead time and trades off against false positives. Expect at most small gains, not a fix for the 6x-train vs 1.05x-test overfitting. That is a generalization problem, not a tail-weighting problem.

### Gaps
- I found no published application to earthquakes or seismic-cycle simulations (absence of evidence from roughly 6 targeted searches, not proof of absence; AGU/SSA abstracts may exist).
- I did not get the exact baseline sample counts in Pickering et al. for Latin hypercube or Gaussian processes on rogue waves, or the final precision-recall metrics in Rudy & Sapsis (pages truncated).
- I did not read Blanchard & Sapsis on output-weighted optimal sampling ([MIT DSpace PDF](https://dspace.mit.edu/bitstream/1721.1/139638/2/20m1347486.pdf)) or Guth & Sapsis 2019 on extreme-event classifier metrics.

## Q3. Can models trained on physics-based synthetic earthquake catalogs (RSQSim, rate-and-state cycle simulations) beat ETAS on real data? Any published tests?

### Takeaway
I found no published test of an ML model trained on RSQSim or rate-and-state cycle-simulator catalogs and scored against ETAS on real seismicity. Adjacent evidence is mixed:
- Simulation-to-real pretraining clearly worked for ENSO, where climate models capture the slow dynamics that matter.
- For lab faults it only partly worked: the cross-trained model was worse than one trained on lab data alone.
- In rogue waves, the mechanism stressed by simulations (modulational instability, measured by BFI) was not the dominant predictor in real-ocean data.
- Non-ML physics forecasts (Coulomb rate-and-state) reach ETAS parity, and sometimes beat it in particular windows, but only with dense local inputs not available globally.
- Neural point processes trained on real catalogs mostly fail to beat ETAS.

### Cited Findings
**Climate: where simulation-to-real worked, and its data hunger**
- ENSO: a CNN was trained first on historical climate-model simulations, then on reanalysis (1871–1973), and validated on 1984–2017. All-season Niño3.4 correlation skill was "much higher" than leading dynamical forecast systems, to about 1.5 years of lead. Transfer learning was explicitly the fix for limited observations. — [Ham et al., Nature 2019 (abstract only)](https://ui.adsabs.harvard.edu/abs/2019Natur.573..568H)
- Heatwaves: skill drops severely with 100-year training sets compared with several thousand years. Transfer learning to the real world is only proposed as future work. — [Miloshevich et al. 2023](https://arxiv.org/abs/2208.00971)

**Lab faults: simulation-to-lab transfer**
- Wang, Johnson, Bennett and Johnson (2021) pretrained a U-Net-like encoder-decoder (about 364k parameters) on 2D combined finite-discrete element (FDEM) shear simulations, then fine-tuned only the latent space on the first 20% of one lab run. Friction prediction MAPE:

  | Model | MAPE |
  |---|---|
  | Lab-only | 1.137% |
  | Simulation-pretrained, latent space fine-tuned on lab data | 1.650% |
  | Simulation-only, applied directly to lab | 4.232% |

  Simulated and lab friction distributions differ (KS statistic 0.258), and failure magnitudes are under-predicted. The proposed Earth route (simulate many cycles of a target fault, then cross-train on continuous seismic data) is "not tested". — [Wang et al., Nat. Commun. 2021, DOI 10.1038/s41467-021-27553-5](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8677738/)

**Rogue waves: real data vs simulation-derived mechanisms**
- In the real-buoy model, BFI and a directionality index were candidate features but performed poorly. Crest-trough correlation dominates. The training data are real observations, and the dataset is large enough that no simulations were needed. — [Häfner et al. 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10691345)
- The precursor theories of Cousins & Sapsis and Dematteis et al. come from 1D MNLS simulations and are not validated on field data in those papers. — [Cousins & Sapsis](https://ar5iv.arxiv.org/html/1501.05001); [Dematteis et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC5798321)

**Earthquakes: simulators and physics-based forecasts**
- RSQSim with uniform parameters strongly agreed with California's hazard model (UCERF3) on long-term shaking hazard. The authors pitch it as cross-validation of standard hazard methods. The abstract does not discuss short-term clustering or forecasting. — [Shaw et al., Sci. Adv. 4(8):eaau0688 (2018), DOI 10.1126/sciadv.aau0688 (abstract only)](https://pubs.usgs.gov/publication/70199617)
- Coulomb rate-and-state (CRS) vs ETAS, 2016–2017 Central Italy. Seven CRS classes were tested pseudo-prospectively over a 1-year horizon after the Mw 6.0 Amatrice event.
  - Basic CRS performed poorly.
  - Adding secondary triggering from M3+ events, variable slip models, heterogeneous receiver faults and optimized rate-and-state parameters made CRS "about as informative as ETAS".
  - After the October 2016 Visso earthquakes, the most elaborate CRS outperformed ETAS. — [Mancini et al., JGR Solid Earth 2019, DOI 10.1029/2019JB017874 (abstract only)](https://eqsci.mit.edu/publication/mancini-2019)
- UCERF3-ETAS (fault-based) vs a no-faults variant, 2019 Ridgecrest. Both roughly capture the sequence but mildly overpredict the rate, significantly so in stricter tests. Magnitude-number distributions lack variability. The largest difference between the two shows up when aftershocks fall on modeled faults. No clear win for the fault-based physics is reported in the abstract. — [Savran et al., BSSA 110(4):1799–1817 (2020), DOI 10.1785/0120200026 (abstract only)](https://pubs.usgs.gov/publication/70212518)

**Earthquakes: ML on synthetic or real catalogs**
- An NN trained on synthetic ETAS catalogs (18,000 parameter sets × 20,000 simulations each) emulates ETAS simulation forecasts. Information gain per earthquake vs simulation is about 0 (80% of |IGPE| < 0.01), with about a 4×10^6 speedup (different hardware). No real-data test. — [Mizrahi & Jozinović, arXiv 2401.06075 (PREPRINT)](https://www.arxiv.org/pdf/2401.06075)
- RECAST, a neural temporal point process: on Southern California catalogs it showed better fit and forecasts than temporal ETAS when the training set had more than 10^4 events. No numbers on the fetched page. — [Dascher-Cousineau et al., GRL Sep 2023 (abstract only)](https://doaj.org/article/53b80c1350c746f3a8f36a36abe77dcf)
- The EarthquakeNPP benchmark tested five spatio-temporal neural point processes. None outperformed ETAS. ETAS led in spatial log-likelihood and in CSEP consistency tests (for example, it passes 95.8% of number tests on ComCat). The neural models did relatively better in quiet periods and worse during large sequences. — [Stockman, Lawson & Werner, arXiv 2410.08226v3 (OpenReview; venue status unverified)](https://arxiv.org/pdf/2410.08226v3)
- A random forest trained on synthetic ETAS catalogs for declustering scored 94.0% accuracy on synthetic Southern California, vs 91.3% for stochastic declustering. This uses synthetic data for a labeling task, not forecasting. — [Shcherbakov & Kothari, arXiv 2504.08052 (BSSA; citation year on page inconsistent)](https://arxiv.org/html/2504.08052v1)

### Inferences
- **Why ENSO transferred and earthquakes may not.** The ENSO simulator reproduces the dynamics that supply lead time (slow ocean memory), and the predictor field is observed in reality. RSQSim's documented strength is long-term statistics (Shaw et al. 2018). The forecasting value of a simulator-trained model depends on (a) whether the simulator's short-term clustering and pre-event behavior match reality and (b) whether the inputs the model uses are observable in ComCat. For a ComCat-only model, (b) caps the information at what the catalog contains, whatever the pretraining.
- **What pretraining can buy.** Simulator pretraining (RSQSim, or synthetic ETAS) acts as a prior or regularizer. That fits our specific failure mode (6x on training years, 1.05x on unseen years). The Wang et al. pattern, fine-tuning a small latent block on real data, is a concrete template for limiting overfitting. Pretraining on synthetic ETAS shrinks a model toward ETAS, so it will regularize but cannot add information beyond ETAS (Mizrahi & Jozinović show emulation, not new information).
- **Ceiling on gains.** Physics-based (non-ML) evidence points to parity with ETAS, plus occasional window-specific wins when there are rich local inputs (slip models, receiver-fault maps). Nothing here suggests multi-fold gains over ETAS, let alone 50x.
- **Domain mismatch.** The KS 0.258 friction mismatch in Wang et al. and the BFI result in Häfner et al. show that features which matter in simulators can be second-order in reality. An RSQSim-trained model should be checked on RSQSim-vs-real summary statistics (aftershock productivity, Omori p, Båth gap, foreshock rates) before any real-data test.

### Gaps
- I found no peer-reviewed test of ML trained on RSQSim or rate-and-state cycle catalogs and evaluated against ETAS on real data. A 2018 SCEC undergraduate (USEIT) project page on ML earthquake forecasting appeared in search but was not read and is not peer-reviewed. — [SCEC USEIT 2018](https://central.scec.org/node/39169)
- I did not read Field et al. on UCERF3-ETAS directly. Their findings on elastic rebound and fault-based triggering are not covered here.
- I have no numerical log-likelihood or information gains for Mancini et al. 2019, Savran et al. 2020 or RECAST (abstracts only). I did not read Mancini et al. 2022 on deep-learning catalogs for short-term forecasts. — [NORA PDF](https://nora.nerc.ac.uk/id/eprint/533549/)
- I found no quantitative comparison of RSQSim short-term aftershock statistics with ETAS or real catalogs. An AGU abstract on "large event clusters and aftershock statistics in simulated catalogs" exists but was not read. — [ADS 2010AGUFM.S33B2097G](https://ui.adsabs.harvard.edu/abs/2010AGUFM.S33B2097G)

## Q4. What do information-theoretic bounds say about the maximum gain a model can reach from a given data stream, and how could we estimate the bound for our setting?

### Takeaway
Theory defines the bound but supplies no number for real catalogs. Predictability is the entropy gap between a Poisson reference and the true process. The gain any model can get from a data stream is capped by the mutual information between that stream and future events, which is the information gain of the true conditional intensity given that stream. The numbers in the literature:
- ETAS-class models gain about 3–6x per event over time-independent models in California.
- In a perfectly specified synthetic ETAS world, probability gains reach about 21, but only at a 1% alarm-time operating point.
- The best real-ocean rogue-wave warnings correspond to about 3x.

A further 3.9 nats per M6+ event on top of ETAS has no precedent in any of these fields. It would need a new data stream with large mutual information about M6+ timing and location, not more catalog modeling.

### Cited Findings
- **Zhuang & Sornette (2026 preprint).**
  - Predictability is "the entropy gap between complete randomness and the true data-generating process". Expected log-loss equals cross-entropy, and the skill gap is a KL divergence.
  - Poisson entropy rate: λ0(1 − log λ0). ETAS mean entropy rate: E[λ_g(1 − log λ_g)].
  - The "intrinsic predictability rate" is an information-gain functional of the conditional intensity, G = E[λ_g log(λ_g/λ̄_g)]. It is zero only for a Poisson process.
  - "Adding high-dimensional pre-event observations can raise predictability through mutual information". They frame progress as "extraction of structured dependence between available information and future seismicity".
  - Calibration alone rarely gives substantial gains.
  - ETAS details: branching ratio ρ = Aβ/(β−α) < 1 for stationarity. Productivity is Pareto-tailed with exponent β/α and has finite second moment only for α < β/2.
  - No numerical bound is given for real catalogs. The only number is a toy coin example of 0.131 nats; a synthetic figure uses ρ = 0.81. — [arXiv 2607.26918 (PREPRINT)](https://arxiv.org/pdf/2607.26918); [abstract](https://papers.cool/arxiv/2607.26918)
- **Kagan (2007).** The information score is Î = (ℓ − ℓ0)/N, the log-likelihood ratio per event in bits; 1 bit halves uncertainty on average. He ties it to Molchan's error diagram (fraction of alarm time vs fraction of missed events). Values:
  - Kagan & Knopoff (1987) short-term clustering algorithm, central California 1971–1977: Î ≈ 1.86 bits from the error diagram and 1.58 bits from likelihood.
  - Lognormal renewal model with σ = 1: only 0.117 bits.
  - For fractal, scale-free clustering, I "may not be well defined" at small time and distance intervals, so scores depend on resolution. — [Kagan, "On earthquake predictability measurement: information score and error diagram", Pure Appl. Geophys. 2007](https://escholarship.org/content/qt89r7141p/qt89r7141p.pdf?t=llpks5); [SCEC record](https://central.scec.org/node/3859)
- **Oracle predictability in a synthetic ETAS world (Helmstetter & Sornette).** Time-only forecasts, Monte Carlo including unobserved triggered events, realistic parameters, M ≥ 6 targets, 0.5-day updates. Molchan probability gain G at different alarm fractions:

  | Alarm fraction | G |
  |---|---|
  | 1% | 21.3 |
  | 10% | 3.90 |
  | 50% | 1.29 |

  - About 50% of targets are caught at about 20% alarm time (G = 2.5), and about 25% at about 2% (G = 12.5).
  - For 50-day windows with M ≥ 7, 7 of 26 targets are caught at 1% alarm.
  - Minimum Molchan loss is 0.6–0.9 across parameters (0 would be perfect).
  - Gain falls as the update interval grows.
  - Lowering the triggering cutoff m0 from 3 to 1–2 does not change predictability.
  - The authors call the gains lower bounds, because event locations were not used. — [arXiv cond-mat/0208597](https://arxiv.org/pdf/cond-mat/0208597)
- **Real California gains (Werner et al.).** Probability gain per earthquake is G = exp((LL − LL_unif)/N).
  - Long-term smoothed seismicity vs uniform: G = 6.73 (targets m ≥ 4.95, 5-year bins).
  - Short-term ETAS vs the time-independent model: "a gain of about 6.0" (targets m ≥ 3.95, daily, 1986–2009).
  - Both are in-sample; "in a truly prospective mode, the actual likelihood values may be smaller". Once-per-day updates limit ETAS. — [arXiv 0910.4981](https://ar5iv.labs.arxiv.org/html/0910.4981)

### Inferences
**Conversions to our scale (my arithmetic):**

| Quantity | Gain | nats | bits |
|---|---|---|---|
| Our target over ETAS | 50x | 3.91 | 5.64 |
| Our target over smoothed map | 300x | 5.70 | 8.23 |
| Werner et al. ETAS vs time-independent | 6.0x | 1.79 | 2.58 |
| Our ETAS vs smoothed map | 6x | 1.79 | 2.58 |
| Kagan's central California clustering scores | 3.0–3.6x | 1.10–1.29 | 1.58–1.86 |
| Kagan's lognormal renewal model | 1.08x | 0.08 | 0.117 |

Our 6x matches the California number, though magnitudes, region and update interval differ.

**Rogue-wave benchmark in gain terms (my arithmetic).** Take Breunung & Balachandran's 1-minute warning: 77% of rogue waves caught, about 25% false alarms per non-rogue window, base rate about 0.14%. The alarm then covers about 25% of time and catches 77% of events, a Molchan probability gain of about 0.77/0.25 ≈ 3.1 (about 1.1 nats). A field with about 20 billion samples of the actual variable reaches about 3x at a 1-minute lead.

**What 50x means per event.** The per-event gain is an average log. If a model beats ETAS on a fraction f of M6+ targets by a factor G_p and ties it elsewhere (ignoring the false-alarm penalty, which only makes things worse), the mean gain is f·ln G_p.
- f = 1: every target needs 50x.
- f = 0.5: the caught half needs about 2,500x.
- f = 0.25: about 6×10^6x.
- f = 0.2: about 3×10^8x.

So 50x requires near-universal, sharp precursors for M6+.

**Magnitude independence.** If ETAS-like independence of magnitudes holds (Helmstetter & Sornette's size effect; Zhuang & Sornette's "unlikely" magnitude dependence), the M6+ gain is roughly the gain in forecasting *any* event's time and place. 50x would then need 50x sharper space-time concentration of seismicity than ETAS. In the oracle ETAS world, even a perfectly specified model only gets G ≈ 21 at a 1% alarm operating point, and 2.5 at 20% alarm.

**Bound logic.** By the data-processing inequality, no ComCat-only model can beat the information gain of the true catalog-conditional intensity. Because KL divergence is nonnegative, any honestly held-out gain, such as our 1.2x (0.18 nats), is a *lower* bound on the catalog's extra information beyond ETAS. The overfit 6x on training years says nothing about the bound.

**Practical recipe for estimating the bound (my proposals, built on the cited frameworks):**
1. **ETAS-world ceiling for catalog-only models.** Simulate many catalogs from the fitted ETAS, with magnitudes down below ComCat completeness, for the 57 zones. Compute Zhuang & Sornette's G, or directly the IGPE for M6+ of:
   - (a) an oracle with the true intensity, all small events and zero delay;
   - (b) ETAS on the observed catalog with a 1-hour delay;
   - (c) our ML models.

   (a) − (b) is the most that perfect detection and latency could add *if the world were ETAS*. Helmstetter & Sornette's method is a template; they deferred the detection-threshold case.
2. **Perfect-model oracle in a physics simulator** (climate-style "potential predictability"). In RSQSim or rate-and-state catalogs, fit ETAS to the synthetic catalog. Then score M6+ IGPE for:
   - (i) ETAS;
   - (ii) catalog-only ML;
   - (iii) an oracle given the full stress or slip state;
   - (iv) the oracle restricted to noisy synthetic surface observables (e.g., GPS-like).

   If (iii) − (i) < 3.9 nats in the simulator, 50x is out of reach even with perfect stress observation *within that physics*. (iv) − (i) estimates what a realistic new data stream could add. Use GKLT cloning or likelihood-weighted acquisition (Q2) to get enough synthetic M6+ events. Caveat: the simulator's nucleation physics decides whether a precursor exists at all. A simulator with deterministic nucleation can overstate predictability.
3. **Mutual-information screen for each candidate stream X** (geodesy, tremor, enhanced catalogs). Fit calibrated models with and without X on held-out years. The IGPE difference lower-bounds I(X; future M6+ | catalog) per event, which is Zhuang & Sornette's mutual-information route.
4. **Resolution check.** Kagan's warning means any bound only holds at a fixed cell size, time window and 1-hour delay. Report bounds at the exact scoring resolution.
5. **Statistical power.** The standard error of mean IGPE is about s/√N, with s the per-event SD of log-likelihood differences. Compute s from our own scores. A real 3.9-nat effect would be detectable with tens of M6+ events. A 0.18-nat effect needs far more, which bears on whether the 1.2x is real.

### Gaps
- I found no published numerical upper bound on per-event information gain for real earthquake catalogs. Zhuang & Sornette give only the framework and a toy number. Their full-text figures may hold synthetic values that the text extraction did not capture.
- I found no published estimate of the mutual information between geodetic streams (GPS) and future M6+ occurrence.
- DOIs and volumes for Kagan 2007 (PAGEOPH 164), Helmstetter & Sornette 2003 (JGR 108(B10)) and Werner et al. 2011 (BSSA 101(4)) are from memory; the arXiv and eScholarship versions I read do not print them. Verify before citing.

## Q5. What transfers to earthquake forecasting with public data, and how plausible is each transfer?

### Takeaway
The methods transfer; the conditions that made them work mostly don't. The highest-value transfers are those that *measure or bound* predictability: perfect-model oracle experiments in RSQSim, rare-event sampling to get many synthetic M6+ events, and mutual-information screening of new data streams. Next come those that *fight overfitting*: causal feature selection plus symbolic distillation as in Häfner et al., and simulator pretraining with small-block fine-tuning as in Wang et al. Transfers that assume an observable precursor in the catalog (critical-slowing-down indicators, foreshock alarms, optimal precursors in observable space) are low plausibility. None of the evidence makes a 50x gain over ETAS from public catalog data plausible.

### Cited Findings
- Häfner et al.'s pipeline: causal analysis selects features, a neural network is trained and selected for predictive performance and "causal invariance", and symbolic regression (PySR) distills it into a compact equation. The equation was among the five best models on held-out test data, with calibration error C = 0.14, and the neural net was only slightly better. Interpretable, robust and compact were achieved without a big loss of skill. — [Häfner et al. 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10691345)
- Fine-tuning only a latent block of a simulation-pretrained network on 20% of one target experiment gave usable transfer (MAPE 1.650%), but still lagged target-only training (1.137%). — [Wang et al. 2021](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8677738/)
- GKLT cut the cost of sampling rare heatwaves 100–1,000x and turned 1 control-run event into several hundred. — [Ragone et al. 2018](https://pmc.ncbi.nlm.nih.gov/articles/PMC5776802)
- Likelihood-ratio acquisition reduced rogue-wave sample needs from about 10^7 to 10^2. — [Pickering et al.](https://arxiv.org/pdf/2204.02488v2)
- Early-warning indicators: correct-classification probability ≤ 0.71 in lakes; not specific to transitions; absent for noise-induced jumps. — [O'Brien et al. 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10692136/); [Boettiger & Hastings](https://arxiv.org/pdf/1307.4415); [Ditlevsen 2010](https://meetingorganizer.copernicus.org/EGU2010/EGU2010-10440.pdf)
- Foreshock-based real-time prediction is "statistically fragile" under ETAS clustering. — [Zhuang & Sornette 2026 (preprint)](https://arxiv.org/pdf/2607.26918)
- Neural point processes don't beat ETAS on real catalogs ([EarthquakeNPP](https://arxiv.org/pdf/2410.08226v3)), except RECAST in Southern California with more than 10^4 training events ([RECAST](https://doaj.org/article/53b80c1350c746f3a8f36a36abe77dcf)).
- Physics-based CRS can match ETAS, and occasionally beat it, with rich local inputs. — [Mancini et al. 2019](https://eqsci.mit.edu/publication/mancini-2019)

### Inferences
Transfer list, with plausibility and expected payoff (all my judgments, based on the findings above):

1. **Perfect-model predictability experiments in RSQSim or rate-and-state simulators** (oracle with stress state vs ETAS vs synthetic-GPS-limited oracle). *Plausibility: high.* It is feasible with public tools and directly answers "does 50x exist in principle?" *Payoff:* decides whether to keep chasing 50x, and which data stream to chase. Main risk: simulator realism of nucleation and clustering.
2. **Rare-event sampling (GKLT cloning, likelihood-weighted active learning) inside simulators** to harvest thousands of synthetic M6+ events per zone type. *Plausibility: medium-high technically,* though I found no precedent in seismology. *Payoff:* makes items 1 and 3 statistically tight. Adds no real-world information by itself.
3. **Simulator pretraining (RSQSim, or synthetic ETAS) plus fine-tuning a small block on real ComCat.** *Plausibility: medium.* The ENSO precedent is strong. The lab-fault precedent shows a gap to target-only training. I found no earthquake precedent. *Payoff:* mainly variance reduction against the 6x-train vs 1.05x-test overfitting. Expected gain beyond the current 1.2x is small, because the information ceiling is the catalog's. Synthetic-ETAS pretraining in particular can only pull models toward ETAS.
4. **Causal feature selection, invariance-based model choice, then symbolic distillation** (Häfner et al.'s pipeline). *Plausibility: high* as methodology. *Payoff:* robust, held-out-stable models, which turn any real catalog signal (about 0.18 nats now) into dependable gains. It will not create 3.9 nats.
5. **Likelihood-ratio or output-weighted losses for rare M6+ targets.** *Plausibility: high,* cheap. *Payoff:* small tail-calibration gains. Zhuang & Sornette note that calibration alone rarely yields big gains.
6. **Mutual-information screening of non-catalog public streams** (GNSS time series, enhanced or deep-learning catalogs, tremor). *Plausibility: medium.* This is the only route the theory allows to large gains, since predictability rises only through mutual information with new observations. *Payoff:* unknown until measured; recipe 3 in Q4 gives a held-out lower bound.
7. **Critical-slowing-down or early-warning indicators on catalogs** (variance or autocorrelation of rates, b-value-type trends). *Plausibility: low.* Earthquake triggering is a noise-driven cascade, so these signals are expected to be non-specific, and empirical reliability in other fields is about chance. A 2026 preprint claims such signals for Japan and Chile ([arXiv 2603.22745](https://arxiv.org/pdf/2603.22745), unread, unverified).
8. **Variational optimal precursors in observable space.** *Plausibility: low* for catalogs, because the variational problem needs a known evolution operator on an observable state. Medium inside simulators (item 1).
9. **Deterministic short-lead warning in the style of rogue waves.** *Plausibility: low.* It needs the full relevant field observed (wave elevation; for earthquakes, near-fault stress or slip), which public data lack. Lab acoustic-emission success (R² = 0.89) depends on on-fault sensors and quasi-periodicity.

Bottom line for the 50x goal: every reviewed field gets its large gains from observing the state that drives the extreme, or from huge example counts. The field closest to "observe the real variable densely" (rogue waves) reaches about 3x at 1-minute lead. In a perfect ETAS world the oracle gives about 21x only at a 1% alarm point. 50x over ETAS (300x over a smoothed map) would need a new observable with very high mutual information about M6+ timing for most targets. The way to settle feasibility is to measure that ceiling first, with recipes 1–3 in Q4, before building bigger catalog models.

### Gaps
- I found no published earthquake application of items 1–3 or 8. Plausibility ratings for them are reasoned, not evidenced.
- I did not cover geodetic precursor evidence (e.g., GPS pre-slip claims and rebuttals). That bears directly on item 6 but was outside this assignment's scope.

### Source coverage (full text vs abstract)
All reading was through automatic extracts of each page. "Full text" means the full paper page was fetched, sometimes only its first part.

**Full text fetched:**
- Zhuang & Sornette 2026 (arXiv PDF; extract reported no numerical bounds)
- Häfner et al. 2023 (PMC; first 100k of 162k characters)
- Dematteis et al. 2018 (PMC)
- Cousins & Sapsis (arXiv version; first 100k of 151k)
- Farazmand & Sapsis (arXiv version; all four chunks, about 400k of 404k)
- Pickering et al. (arXiv v2 PDF)
- Mohamad & Sapsis (arXiv version)
- Rudy & Sapsis (arXiv version; first 200k of 262k, so the final metrics were missed)
- Ragone et al. 2018 (PMC)
- Wang et al. 2021 (PMC)
- O'Brien et al. 2023 (PMC; first 100k of 147k)
- Boettiger & Hastings (arXiv preprint)
- Rouet-Leduc et al. 2017 (arXiv version)
- Kagan 2007 (eScholarship PDF)
- Helmstetter & Sornette (arXiv version; first 100k of 105k)
- Werner et al. (arXiv version; first 100k of 166k)
- Breunung & Balachandran 2024 (PMC; first 100k of 106k)
- Mizrahi & Jozinović (arXiv PDF)
- EarthquakeNPP (arXiv PDF; first 100k of 116k)
- Shcherbakov & Kothari (arXiv HTML)

**Abstract or landing page only:**
- Scheffer et al. 2009
- Ditlevsen 2010 (EGU abstract)
- Ham et al. 2019
- Miloshevich et al. 2023 (arXiv abstract page)
- Shaw et al. 2018
- Mancini et al. 2019
- Savran et al. 2020
- Dascher-Cousineau et al. 2023 (RECAST)

**Not read:**
- Field et al. (UCERF3-ETAS)
- Ditlevsen & Johnsen 2010 (GRL)
- Mancini et al. 2022
- the 2026 early-warning-signal preprints listed in Q1 gaps

**Preprints (not peer-reviewed as read):**
- Zhuang & Sornette 2026
- Mizrahi & Jozinović 2024
- EarthquakeNPP (OpenReview status unverified)
- Boettiger & Hastings (arXiv version)
- arXiv 2603.22745, 2609.01164, 2608.06608
