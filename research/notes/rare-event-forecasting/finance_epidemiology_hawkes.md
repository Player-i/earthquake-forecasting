# Forecasting with self-exciting dynamics and rare extremes in finance and epidemiology: quantified analogues for M6+ earthquake forecasting

Notes conventions:
- Reading depth is tagged per source: [FT] = full text read via fetch extraction; [FT-partial] = full text but only the first ~100k characters, so later sections were not seen; [ABS] = abstract or landing page only; [TITLE] = only the title or listing was seen, content not read.
- The earthquake reference numbers (ETAS about 6x over a smoothed map, about 1.2x learnable on top, 50x goal = 3.9 nats) are our own results, not from any source below.
- All unit conversions (nats, ratios, percentage changes, power calculations) were computed by me from numbers quoted in the sources. They are labelled "my calculation".
- Reference conversions (my calculation): gain 50x = 3.912 nats; 6x = 1.792; 1.2x = 0.182; 1.09x = 0.086; 1.05x = 0.049; 1.02x = 0.020 nats per target event.

## Q1. How much did finer-grained data (intraday returns, realized measures) improve volatility forecasts over coarse (daily) data, and what is the earthquake analogue?

### Takeaway
High-frequency data helped in two separate ways, and only one of them made forecasts better. (a) Using 5-minute realized volatility as the evaluation target raised the out-of-sample R² of the *same* daily GARCH(1,1) forecast more than tenfold (DM/$ from 0.047 to 0.479). Most of the apparent "forecast failure" was noise in the target. (b) Putting intraday information *into* the forecast (realized-volatility time-series models) gave large gains for some assets (DM/$ 1-day R² 0.096 to 0.249) but small or negative gains for others (Yen/DM 10-day 0.328 to 0.293). In Gaussian-information terms that is about −0.03 to +0.09 nats per forecast (my calculation). In seismology the closest direct test, enhanced and deep-learning catalogs for the 2016–17 Central Italy sequence (5 to 12 times more events, Mc down to 0.2), found "no clear boost" in forecast skill.

### Cited Findings

#### (a) Target-measurement effect: Andersen & Bollerslev 1998, *International Economic Review* 39(4):885–905 [FT]
- Out-of-sample period Oct 1 1992 to Sep 30 1993 (260 weekdays). Daily GARCH(1,1) forecasts evaluated against squared daily returns gave R² = 0.047 (DM/$) and 0.026 (Yen/$; Table 5 lists 0.025). The authors call these "disappointingly" low. — [Andersen & Bollerslev 1998 PDF](https://faculty.washington.edu/ezivot/econ589//////AndersenBollerslevIER1998.pdf); [RePEc listing](https://ideas.repec.org/a/ier/iecrev/v39y1998i4p885-905.html)
- The same forecasts evaluated against realized volatility from 288 five-minute returns per day gave R² = 0.479 (DM/$) and 0.392 (Yen/$), "more than a tenfold increase". Dropping the two largest Yen/$ volatility observations raised its R² from 0.392 to 0.456. — [Andersen & Bollerslev 1998](https://faculty.washington.edu/ezivot/econ589//////AndersenBollerslevIER1998.pdf)
- Under the estimated models, the population R² against squared returns is only 0.064 (DM/$) and 0.096 (Yen/$). So the low observed R² is what a correct model implies. Under conditional Gaussian errors the R² of a correctly specified GARCH(1,1) against squared returns is bounded above. (The extraction rendered the bound as "3"; since R² ≤ 1 it must be 1/3.) — [Andersen & Bollerslev 1998](https://faculty.washington.edu/ezivot/econ589//////AndersenBollerslevIER1998.pdf)
- R² rises with sampling frequency m. Empirical DM/$ / Yen/$: m=1 (daily) 0.047/0.025; m=3 0.133/0.095; m=24 (hourly) 0.331/0.237; m=288 (5-min) 0.479/0.392. The theoretical limit is about 0.495 for both. — [Andersen & Bollerslev 1998](https://faculty.washington.edu/ezivot/econ589//////AndersenBollerslevIER1998.pdf)

#### (b) Intraday information in the forecast: Andersen, Bollerslev, Diebold & Labys 2003, *Econometrica* 71(2):579–625 [FT-partial]
- Data: 30-minute DM/$, ¥/$ and derived ¥/DM returns, Dec 1986 to Jun 1999. In-sample 2,449 days; out-of-sample 596 days (Dec 2 1996 to Jun 30 1999). — [ABDL 2003 PDF](https://users.ssc.wisc.edu/~bhansen/718/Anderson2003.pdf); [RePEc listing](https://econpapers.repec.org/RePEc:ecm:emetrp:v:71:y:2003:i:2:p:579-625)
- Out-of-sample Mincer-Zarnowitz R² for realized volatility. The extraction dropped decimal points ("0249" read as 0.249).
  - 1-day: VAR-RV 0.249 / 0.329 / 0.355 (DM/$, ¥/$, ¥/DM) vs daily GARCH 0.096 / 0.297 / 0.300; daily RiskMetrics 0.097 / 0.266 / 0.286; daily FIEGARCH 0.037 / 0.373 / 0.263; intraday FIEGARCH 0.266 / 0.380 / 0.404.
  - 10-day: VAR-RV 0.197 / 0.278 / 0.293 vs daily GARCH 0.082 / 0.263 / 0.328.
  - Source: [ABDL 2003](https://users.ssc.wisc.edu/~bhansen/718/Anderson2003.pdf)
- The authors call VAR-RV "systematically best or nearly best". The table supports this clearly only for DM/$. At 1 day on the yen pairs, intraday FIEGARCH beats it; at 10 days on ¥/DM, daily GARCH (0.328) beats it (0.293). — [ABDL 2003](https://users.ssc.wisc.edu/~bhansen/718/Anderson2003.pdf)
- The introduction claims that VAR-RV forecasts plus a lognormal-normal mixture give "well-calibrated density forecasts … and correspondingly accurate quantile predictions". The VaR/density section was past the truncation, so no calibration statistics were read. — [ABDL 2003](https://users.ssc.wisc.edu/~bhansen/718/Anderson2003.pdf)

#### (c) HAR-RV: Corsi 2009, *Journal of Financial Econometrics* [FT]
- Data: USD/CHF (Dec 1989 to Dec 2003), S&P500 futures (Jan 1990 to Jul 2007), T-Bond futures (Jan 1990 to Oct 2003). All models (HAR(3), AR(1), AR(3), ARFIMA(5,d,0)) use realized volatility and were re-estimated daily on a 1,000-observation moving window. **The paper has no daily-GARCH comparison.** — [Corsi 2009 PDF](https://statmath.wu.ac.at/~hauser/LVs/FinEtricsQF/References/Corsi2009JFinEtrics_LMmodelRealizedVola.pdf)
- Out-of-sample R² for S&P500 at 1 day / 1 week / 2 weeks: HAR 0.696 / 0.698 / 0.627; AR(1) 0.640 / 0.323 / 0.166; ARFIMA 0.651 / 0.678 / 0.633. — [Corsi 2009](https://statmath.wu.ac.at/~hauser/LVs/FinEtricsQF/References/Corsi2009JFinEtrics_LMmodelRealizedVola.pdf)
- RMSE reductions of HAR relative to the alternatives (my calculation from Table 5):
  - vs AR(1): 6.4–7.1% at 1 day; 23–31% at 1 week; 22–34% at 2 weeks.
  - vs ARFIMA: −2.2% to +5.2% (roughly a tie).
  - Caveat: the T-Bond AR(3) 2-week row in the extracted table is identical to the USD/CHF row, possibly a typo, so the 41.8% T-Bond figure is suspect.
  - Source: [Corsi 2009](https://statmath.wu.ac.at/~hauser/LVs/FinEtricsQF/References/Corsi2009JFinEtrics_LMmodelRealizedVola.pdf)

#### (d) Complexity on the same coarse data does not beat a simple self-exciting-type baseline: Hansen & Lunde 2005, *J. Applied Econometrics* 20(7):873–889 [FT-partial]
- Compared 330 volatility models (footnotes say 333) estimated on daily returns. They were evaluated against intraday realized variance over 260 days for DM/$ and 254 days for IBM, using seven loss functions and Hansen's SPA test for data snooping. — [Hansen & Lunde 2005 PDF](https://www.bauer.uh.edu/rsusmel/phd/HansenLunde_Garch.pdf); [RePEc](https://econpapers.repec.org/RePEc:jae:japmet:v:20:y:2005:i:7:p:873-889)
- For DM/$, no model was significantly better than GARCH(1,1). For IBM the evidence was weaker: one p-value was as low as 0.04 and several were near 0.10. The best IBM model was an A-PARCH(2,2) with t-distributed errors. — [Hansen & Lunde 2005](https://www.bauer.uh.edu/rsusmel/phd/HansenLunde_Garch.pdf)

#### (e) Hawkes processes in finance (order flow, endogeneity, tail risk)
- Filimonov & Sornette 2012, *Phys Rev E* 85:056108 [ABS]: A Hawkes model calibrated to E-mini S&P 500 futures (CME, 1998–2010) shows endogeneity rising. The exogenous share was about 70% in 1998 and under 30% since 2007. — [arXiv 1201.3572](https://arxiv.org/abs/1201.3572)
- Hardiman, Bercot & Bouchaud 2013 (*EPJ B* per DOI prefix) [ABS]: With power-law kernels, E-mini mid-price changes have a kernel exponent of about −1.15 below roughly 10³ s and about −1.45 from 10³ to 10⁶ s. The kernel integrates to about 1 (critical) in every period from 1998 to 2011. The time scale of correlated events shrank as HFT grew. — [arXiv 1302.1405](https://arxiv.org/abs/1302.1405)
- Filimonov & Sornette (arXiv 1308.6756, v3 2014; preprint as read, journal not verified) [ABS]:
  - Regime shifts (non-stationarity) "systematically lead to a significant upward bias" in the branching ratio n.
  - Power-law kernels, packet timestamps and data preprocessing add further biases.
  - Calibrating on mixed Poisson regimes with true n = 0 yields apparent n ≈ 1.
  - They conclude that the claim that markets are continuously near criticality "cannot be supported".
  - Source: [arXiv 1308.6756](https://arxiv.org/abs/1308.6756)
- Chavez-Demoulin, Davison & McNeil 2005, *Quantitative Finance* 5(2):227–234 [ABS]: They fit a marked, Hawkes-type self-exciting point process to exceedances of a high return threshold (peaks over threshold), derive VaR from it and backtest. No numbers were visible. This is essentially ETAS applied to extreme losses. — [IDEAS](https://ideas.repec.org/a/taf/quantf/v5y2005i2p227-234.html)
- Bacry, Mastromatteo & Muzy 2015, "Hawkes processes in finance" (review) [TITLE only, not read]. — [arXiv 1502.04592](https://arxiv.org/pdf/1502.04592)

#### (f) Earthquake analogue: smaller magnitudes and denser catalogs. Mancini et al. 2022, *JGR Solid Earth* [FT-partial]
- 2016–17 Central Italy sequence catalogs:

  | Catalog | Events | Mc |
  |---|---|---|
  | Real-time INGV (CAT0) | 73,009 | 2.3 |
  | Enhanced (CAT3) | 440,727 | 0.6 |
  | Relocated (CAT4) | 390,336 | 0.5 |
  | Deep-learning PhaseNet (CAT5) | 900,058 | 0.2 |

  M3+ stress sources rose from 1,067 (CAT0) to 52,159 (CAT3) and 148,211 (CAT5, 3-month test). — [Mancini et al. 2022 (PMC)](https://pmc.ncbi.nlm.nih.gov/articles/PMC9787792)
- Results:
  - No Coulomb rate-and-state model built on an enhanced catalog was significantly more informative than the real-time one; information losses were up to about 0.9 IG units.
  - ETAS with enhanced catalogs beat ETAS-CAT0 when tested against CAT4 but ranked slightly worse against CAT5.
  - Lowering the minimum triggering magnitude from M5 to about M2 raised IG. Below that it plateaued, and it dropped at M1.
  - The authors found "no clear boost" in skill. Benefits depended on the minimum magnitude, grid resolution (2 km bins were the most limiting) and the target catalog. Validation metrics were sensitive to the input and target catalogs and to grid choice.
  - Source: [Mancini et al. 2022](https://pmc.ncbi.nlm.nih.gov/articles/PMC9787792)

### Inferences
- Common currency (my calculation; assumes Gaussian variables, mutual information I = −½ ln(1−R²)):
  - Intraday data in the forecast (ABDL, VAR-RV vs daily GARCH): DM/$ +0.093 nats at 1 day (×1.10) and +0.067 at 10 days; ¥/$ +0.023; ¥/DM +0.041 at 1 day and −0.025 at 10 days.
  - Corsi's HAR vs AR(1) on S&P500: +0.085 nats at 1 day, +0.40 nats at 1–2 weeks (×1.5). HAR vs ARFIMA: −0.01 to +0.07 nats.
  - The "high-frequency revolution" in volatility forecasting therefore delivered roughly 0.02–0.4 nats per forecast over strong baselines. That is the same order as our 0.18 nats (1.2x), and one to two orders of magnitude below 3.9 nats.
- The large finance gain had a specific cause that has no ComCat equivalent. Volatility is a latent state that intraday returns measure almost without error (quadratic variation), so realized variance is a near-direct observation of the hidden state. In seismology the hidden state is fault stress. Small earthquakes are not a consistent estimator of it: they are further outputs of the same self-exciting process. That is why adding sub-completeness triggers gave we 1.09x and gave Mancini et al. "no clear boost". The seismic analogue of realized variance would be a direct strain or slip measurement (GNSS/InSAR transients, tremor and slow-slip catalogs, repeating-earthquake slip rates), and none of these are in ComCat.
- The Andersen & Bollerslev lesson transfers directly to *evaluation*. With a single M6+ quake as a "target", the evaluation noise is enormous. Lower-magnitude targets (for example M4.5–5.5 in the same zones) can play the role of realized volatility: a less noisy proxy target for ranking model variants with more statistical power. M6+ should then be checked separately, because skill on small events need not transfer to large ones.
- The Hansen & Lunde pattern (330 daily-return models do not beat GARCH(1,1) on DM/$) mirrors our results: bigger catalog-only models reach 6x in-sample but 1.05x out of sample. In finance the out-of-sample gain came from new data (intraday prices), not from more flexible models on daily data.
- The Hawkes calibration controversy (n ≈ 0.7 vs n ≈ 1 on the same E-mini data, depending on kernel and stationarity) suggests a check for ETAS in subduction zones. Unmodelled background-rate changes (slow slip, swarms) can bias the fitted productivity and branching ratio upward. A time-varying background is one of the few catalog-side refinements with a mechanistic rationale. Even so, the expected gain is small.

### Gaps
- Did not retrieve log-likelihood gains of return-density models using realized measures (Realized GARCH, HEAVY, HARQ). These would be the most direct nats-per-observation comparison. The R²-to-nats conversion above is a Gaussian approximation, not a log score.
- Did not read Patton 2011 (robust loss functions with noisy volatility proxies) or Liu, Patton & Sheppard 2015 (whether anything beats 5-minute RV, i.e. microstructure noise limits on going finer). The idea that there is an optimal sampling frequency is not sourced here.
- The Bacry et al. 2015 review was not read. No source found that uses Hawkes models for *volatility forecasting skill* with out-of-sample scores. The finance Hawkes literature read here is about calibration and endogeneity, not forecast scores.
- The ABDL 2003 density/VaR section was truncated, so no tail-calibration numbers.

## Q2. Has LPPLS or any crash-prediction method shown prospective skill under fair evaluation? What are the documented false alarms?

### Takeaway
No source found documents an independently audited, prospective LPPLS record scored with a proper scoring rule or against a base-rate null. The most prospective test, the ETH Financial Bubble Experiment (FBE), used hash-committed sealed forecasts, but scored outcomes qualitatively with no formal success criterion. Of the 4 Volume I assets:
- 2 were scored successes (IBOVESPA, gold).
- 1 was "a partial success (or failure)" (cotton).
- 1 had its regime change begin 1–2 months *before* publication (EMU corporate bond index).

Independent statistical work finds that LPPL parameters fall in the claimed ranges for only 7 of 11 Hang Seng crashes. The fits are "sloppy", with the crash time t_c weakly constrained.

### Cited Findings
- FBE Volume I (Sornette, Woodard et al., arXiv 0911.0454; launched 2 Nov 2009; final analysis v4, 14 May 2010; not peer-reviewed) [FT-partial]:

  | Asset | 20/80% window | Outcome as reported by the authors |
  |---|---|---|
  | IBOVESPA | 2009-10-27 to 2009-11-29 | Regime change began in the window; 11% drawdown in 30 days started about two weeks after the widest window ended. |
  | ML EMU Corporates Non-Financial | 2009-10-27 to 2010-01-16 | Change began 1–2 months *before* publication. The authors say their bubble index would have led them not to publish it. |
  | Gold spot | 2009-11-05 to 2010-02-25 | 13% drawdown over 68 days "well within" the window; scored a success. |
  | Cotton futures | 2009-12-31 to 2010-03-16 | 12% drawdown in 32 days, "comparable to other drawdowns in the previous year" and followed by a rebound; "a partial success (or failure)". |

  No formal statistical criterion was given; quantification was deferred to future work. — [FBE Vol. I PDF](https://arxiv.org/pdf/0911.0454); [abstract](https://arxiv.org/abs/0911.0454)
- FBE Volume II (arXiv 1005.5675) [ABS]: Published a digital fingerprint (hash) of a document identifying "7 bubbles in 7 different global assets", with end-time windows for 4. The reveal was set for 1 Nov 2010. The abstract has no outcomes. — [arXiv 1005.5675](https://arxiv.org/abs/1005.5675)
- FBE Volume III (11 Nov 2010) [FT]: Listed 27 assets, 25 with 20–80% and 5–95% end windows (e.g., FTSE 100 2010-11-27 to 2010-12-26). There was no final success definition; the authors called quantifying forecast quality "an active, ongoing subset of our research". Interim measures were drawdowns, the fraction of up days, derivatives, and a bubble index. Scores of −1/0/1 were described as "somewhat subjective". Outcomes were to be posted 2 May 2011. — [FBE Vol. III](https://ar5iv.arxiv.org/html/1011.2882)
- Zhang, Zhang & Sornette 2016, *PLoS ONE* 11(11):e0165819 [FT-partial] (LPPLS multi-scale confidence/trust indicators):
  - Applied retrospectively to 16 historical bubbles: S&P500 1987 and 2007, DJIA 1929, Nasdaq 2000, several emerging markets, Brent 2008, Shanghai and Shenzhen 2007/2009, SSEC 2015.
  - Filters: at least 2.5 oscillations; damping ≥ 1.2 or ≥ 1; m in [0.1, 0.9]; ω in [6, 13].
  - The text read gives no hit-rate or false-alarm counts, and says an explicit early-warning system "is not investigated here".
  - Source: [Zhang et al. 2016 (PMC)](https://pmc.ncbi.nlm.nih.gov/articles/PMC5091919)
- Brée & Joseph (arXiv 1002.1010, v2 2013; preprint as read) [ABS]:
  - Of 11 Hang Seng crashes in 1970–2008, fitted LPPL parameters fell "within the ranges specified post hoc by Johansen and Sornette (2001) for only seven".
  - Influence percolation plus a martingale condition "holds for only half of the pre-crash bubbles previously reported".
  - LPPL "could have predicted the substantial fall" in the Hang Seng during the global downturn; no rate statistic is given.
  - Source: [arXiv 1002.1010](https://arxiv.org/abs/1002.1010)
- Brée, Challet & Peirano (arXiv 1006.2010; preprint as read) [ABS]: LPPL functions are "intrinsically very hard to fit" because they are sloppy, and t_c sits among the weakly constrained parameter combinations. Even synthetic AR(1) data replicating the Hang Seng 1987 crash is "borderline" for predicting the divergence time. Current probabilistic crash-time windows are likely "over-optimistic". — [arXiv 1006.2010](https://arxiv.org/abs/1006.2010)
- Jeevanige, Ashrafi & Sudharshan (arXiv 2611.34948; preprint, no venue or date on the page; the ID implies Nov 2026; tests network collapse, not markets) [FT]:
  - Power-law and logistic controls reach R² 0.996–1.000, so a high LPPL fit quality is not evidence of a precursor.
  - A cycle-count-only criterion gives false-positive rates of 0.85 on power-law controls and 0.60 on pure noise. A combined gate (≥3 cycles, Lomb-Scargle FAP ≤ 10⁻³, nested F ≥ 10) gives 0.00.
  - LPPL detected 0 of 12 emergent collapses.
  - Source: [arXiv 2611.34948](https://arxiv.org/pdf/2611.34948)
- A popular-press article titled "Econophysicist accurately forecasts gold price collapse" (MIT Technology Review, June 2010) publicized the FBE gold call [TITLE only]. — [MIT Technology Review](https://www.technologyreview.com/2010/06/02/203082/econophysicist-accurately-forecasts-gold-price-collapse/amp/)

### Inferences
- The FBE hash-commitment design is a genuinely good anti-hindsight device and could be copied directly for earthquake forecasts (publish a SHA-256 of the forecast file before the target window). But without a pre-registered scoring rule and a null model, the "hits" cannot be interpreted. Drawdowns of 11–13% within a few months are common for volatile assets like gold, cotton and emerging-market indices. A fair test would compare the alarm windows' hit rate with the rate of such drawdowns in random windows, or simulated from a GARCH null. The FBE documents read did this for none of the assets.
- The reported record is consistent with a weak or no-skill alarm system plus favourable post-hoc labelling:
  - Two of the four Vol. I calls are self-described as ambiguous or pre-dated.
  - Vols. II–III (7 and 27 assets) have no outcome tally in the documents read.
  - The PLoS ONE study is retrospective.
- The Jeevanige et al. finding (R² near 1 for non-log-periodic controls; cycle counts with high false-positive rates on noise) bears directly on LPPLS filters such as "≥2.5 oscillations". It is not a finance test, so treat it as suggestive.
- Transfer to earthquakes: LPPLS is the market twin of time-to-failure and accelerating-moment-release fits. With roughly tens of M6+ per zone over the catalog, sloppiness in t_c would be worse than in daily price series. Plausibility of a large gain over ETAS from this route: low. If tried, it must be scored by log-likelihood against ETAS in prospective, hash-committed windows, with a declared null.

### Gaps
- Could not find or read the FBE Vol. II/III outcome documents, or any systematic hit/false-alarm statistics for the Financial Crisis Observatory's ongoing reports. The University of Vaasa repository document returned an access-denied page.
- Not read: Feigenbaum 2001, Chang & Feigenbaum 2006 (Bayesian test of log-periodicity), Geraskin & Fantazzini 2013 (review), Sornette et al. 2015 (Shanghai 2015 real-time prediction and post-mortem), Jiang et al. 2010 (Chinese 2009 ex-ante call), and Bitcoin LPPLS predictions. The cited Chinese 2009/2015 "ex-ante" successes are therefore unverified here.
- No source found that applies proper scoring rules (log score, Brier) to LPPLS crash alarms against a volatility-model null. This appears to be a genuine gap in the literature, but absence is not proven.

## Q3. In epidemic forecasting, how much did ensembles and external covariates add over a renewal/Hawkes or naive baseline (relative WIS, coverage, log score), and where did they fail?

### Takeaway
Ensembles cut error by roughly 30–40% relative to naive baselines:
- US COVID-19 deaths: relative WIS 0.61 (39% less error), with near-nominal 95% coverage of 0.90.
- Europe: median relative WIS 0.71; beat 83% of component case scores and 91% of death scores.
- FluSight 2023–24: the ensemble beat 27 of 28 models.

But ensembles were rarely the single best model, and all models failed at turning points. Performance-weighted ("trained") ensembles gave little or negative gain, a clear analogue of our 1.02x. External covariates added modest, horizon-decaying gains:
- Claims and survey indicators: gains over an autoregressive baseline mostly within the at-best 20% (1 week) to 10% (3 weeks) margin over a flat-line baseline.
- Mobility in a Hawkes model: 11–29% lower MAE (cases at 28 days; deaths), retrospective.
- Wastewater: from no significant gain (Germany, 7-day) to about 7–15% (New York State MASE).
- Search data (Google Flu Trends): failed alone, helped only when combined with lagged official data.

Using finalized rather than real-time data inflated apparent gains by up to 10%. In log-score units, the best FluSight models beat a climatological baseline by about 0.6–1.1 nats (×1.85–3.0). Superspreading (k ≈ 0.1–0.16) is a more extreme overdispersion than aftershock productivity (CV ≈ 1.05–1.5, gamma-equivalent k ≈ 0.44–0.9).

### Cited Findings

#### Ensembles vs baselines and single models
- Cramer et al. 2022, *PNAS* (US COVID-19 Forecast Hub, incident deaths) [FT]:
  - Setup: EW17-2020 to EW42-2021 (79 weeks), 28 models, 1,791 submission files, 556,050 predictions, 50 states, 1–4 week horizons.
  - Ensemble: relative WIS 0.61 ("39% less probabilistic error than the baseline") and relative MAE 0.66; 95% PI coverage 0.90 and 50% coverage 0.53. 18 of 28 models had relative WIS < 1.
  - The ensemble was the only model better than baseline in every location and in the top half for more than 75% of observations. It made the single best forecast less often than any other model.
  - Worst models: relative WIS up to 3.17 (epiforecasts-ensemble1), 1.51 (PSI-DRAFT, whose 95% coverage was 0.34) and 1.37 (UCLA-SuEIR).
  - Horizon: 4-week forecasts had about 76% more error than 1-week. Baseline average WIS was 35.8 at 1 week and 70.1 at 4 weeks.
  - Failures:
    - Underprediction while deaths rose and overprediction while they fell.
    - Largest errors near peaks.
    - Ensemble 95% PI coverage below 80% in the North Dakota and Florida waves.
    - Worst 4-week week EW49-2020 (WIS 111.7; 15 of 26 models beat the ensemble that week).
    - Long-horizon failures came mostly from underestimating possible increases.
  - Source: [Cramer et al. 2022 (NSF PAR full text)](https://par.nsf.gov/servlets/purl/10338216); [ADS](https://ui.adsabs.harvard.edu/abs/2022PNAS..11913561C)
- Sherratt et al. 2023, *eLife* 12:e81916 (European COVID-19 Forecast Hub; 32 countries; 8 Mar 2021 to 7 Mar 2022; 48 models, 29 compared) [FT-partial]:
  - Overall scaled relative WIS: ensemble median 0.71 (IQR 0.61–0.88) vs all models' median 1.04 (IQR 0.82–1.36).
  - The ensemble beat 83% of case forecast scores (N=886, 23 models) and 91% of death scores (N=763, 20 models).
  - Cases 0.62 at 1 week rising to 0.9 at 4 weeks (+45%, my calculation); deaths 0.69 to 0.76.
  - Calibration: case forecasts were roughly nominal at 1 week and overconfident at longer horizons. Deaths were well calibrated at 95%.
  - Forecasts struggled around inflection points and at the emergence of new variants.
  - Source: [Sherratt et al. 2023 (PMC)](https://pmc.ncbi.nlm.nih.gov/articles/PMC10238088); [eLife](https://elifesciences.org/articles/81916)
- Sherratt et al. 2023, ensemble variants (Table 1, interval-score ratio vs baseline at 1/2/3/4 weeks) [FT-partial]:
  - Cases, unweighted median: 0.64 / 0.69 / 0.72 / 0.78. Unweighted mean: 0.61 / 0.69 / 0.82 / 1.12.
  - Deaths, unweighted median: 0.61 / 0.54 / 0.53 / 0.62. Unweighted mean: 1.81 / 1.29 / 1.17 / 0.84.
  - The median beat the mean almost everywhere. Weighting by inverse relative WIS gave "no consistent improvement".
  - Source: [Sherratt et al. 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10238088)
- Ray et al. 2023 (trained vs untrained ensembles; read arXiv v2; the RePEc listing places it in *International Journal of Forecasting* 39(3):1366–1383) [FT-partial]:
  - Prospectively in the US, trained methods improved mean WIS for deaths but were worse for cases. In Europe they were worse for both.
  - Weighting worked only when a few forecasters stayed consistently good. For cases, shifting component performance (weight moving to a less stable model after June 2021) made weights unreliable, and trained ensembles overshot at the Delta and Omicron peaks.
  - Capping weights at about 0.2–0.3 helped, as a post hoc finding. The US Hub adopted a 0.3 cap in January 2022.
  - Conclusion: "an equally weighted median of all component forecasts is a good choice".
  - Source: [arXiv 2201.12387](https://arxiv.org/pdf/2201.12387); [IJF listing](https://ideas.repec.org/a/eee/intfor/v39y2023i3p1366-1383.html)
- CDC FluSight 2023–24 evaluation (28 models analysed) [FT]:
  - The ensemble beat 27 of 28 models on average relative WIS (only UMass-flusion was better) and beat the baseline in every jurisdiction. The baseline beat 9 contributed models.
  - Nine models, including the ensemble, had 95% coverage above 90%. Coverage was lowest in the peak week (Dec 30 2023).
  - The ensemble's 50% interval "failed to capture the observed increase in November 2023 and decline in January 2024".
  - Source: [CDC FluSight 2023–2024 Evaluation](https://www.cdc.gov/flu-forecasting/evaluation/2023-2024-report.html)

#### Log-score skill over climatology (directly comparable to our gain metric)
- Reich et al. 2019, *PNAS* (FluSight, 22 models, 7 seasons 2010/11–2016/17) [FT-partial]:
  - "Forecast score" is the exponentiated average log score (geometric mean probability on the observed outcome). The baseline is a historical-average KDE (climatology).
  - Best seasonal model (LANL-DBM) 0.36 vs baseline 0.14 ("more than a twofold increase"). By target: onset 0.33 vs 0.11; peak week 0.35 vs 0.17; peak intensity 0.38 vs 0.13. Average across seasonal targets: Delphi-Stat (an ensemble) 0.37 vs baseline 0.20. 16 of 22 models beat the baseline.
  - Week-ahead: the best model scored 0.55 / 0.44 / 0.36 / 0.31 at 1–4 weeks; across regions, best 0.32–0.55 vs baseline 0.12–0.37. 15 of 22 models beat the baseline in at least 6 of 7 seasons at 1 week, but only 7 of 22 at 4 weeks.
  - Mechanistic vs statistical top-3 differences were ≤ 0.06, of "minimal practical significance".
  - Initial reports 1.5–2.5 points above final values cost −0.24 (95% CI −0.29, −0.19) in score.
  - Source: [Reich et al. 2019 (PMC)](https://pmc.ncbi.nlm.nih.gov/articles/PMC6386665)
- Conversions (my calculation): best seasonal 2.57x = 0.94 nats; onset 3.00x = 1.10 nats; peak week 2.06x = 0.72 nats; peak intensity 2.92x = 1.07 nats; seasonal average (Delphi-Stat) 1.85x = 0.62 nats; week-ahead regional range about 1.5x–2.7x = 0.40–0.98 nats.

#### Self-exciting (Hawkes) epidemic model plus mobility covariates
- Chiang, Liu & Mohler 2022, *International Journal of Forecasting* 38(2):505–520, DOI 10.1016/j.ijforecast.2021.07.001 [FT]:
  - Model: county-level Hawkes model with Weibull inter-infection kernel and reproduction number R = exp(θᵀx). Covariates were 5 Google mobility indices (lag 14 days for cases, 21 for deaths) plus demographics; NYT data for 3,217 counties.
  - Adding mobility to a constant-R Hawkes model cut 28-day case MAE by up to 13%, 11% and 18% in three county subsets (e.g., 1,803.63 to 1,573.58, which is 12.8% by my calculation). Death MAE fell by 29%, 25% and 13% in the same subsets; the extraction did not state the death horizon. Demographics added "marginal" gains.
  - Against Forecast Hub models (state level, May 2020 to Mar 2021, retrospective): the hub ensemble's relative WIS vs their model on deaths was 1.05 / 1.08 / 1.20 / 1.52 at 1–4 weeks (ensemble worse). The authors concede that the retrospective evaluation may favour their model because of data revisions and reporting lags.
  - Source: [Chiang et al. (PMC)](https://pmc.ncbi.nlm.nih.gov/articles/PMC8275517)

#### Auxiliary indicators with real-time vintages
- McDonald et al. 2021, *PNAS* (Delphi COVIDcast; HRR-level case forecasts and hotspots, Jun–Dec 2020) [FT-partial]:
  - Baseline: quantile autoregression on case rates at lags 0, 7 and 14 days. Indicators (claims-based CLI and COVID, survey CLI, Google anosmia searches) added at the same lags.
  - Against a flat-line baseline, the models "deliver at best an improvement of about 20% in average WIS", narrowing to about 10% at 21 days. Gains over AR were shown only graphically and "generally attenuate as the ahead value grows". One claims signal was "basically the same as AR".
  - Indicators helped most when cases were flat or falling. Only the Google signal beat AR on average during rises.
  - Training on finalized instead of real-time vintage data made results "up to 10% better in terms of average WIS or AUC" and changed model rankings.
  - Placebo test: replacing indicators with bootstrapped noise gave "essentially no improvement".
  - Source: [McDonald et al. 2021 (PMC)](https://pmc.ncbi.nlm.nih.gov/articles/PMC8713796)

#### Wastewater
- Hill et al. 2023, *Infectious Disease Modelling* 8(4):1138–1150 [FT-partial]:
  - Setting: New York State, Apr 2020 to Jun 2022; 109 plants. Model: Poisson GLMM for 7-day hospital admissions.
  - Adding wastewater lowered MASE 15.25 to 13.54 statewide (+11.2%), regional +14.6%, county +10.6%, sewershed +4.7%; county validation +7.0%.
  - Out-of-data correlation r = 0.56. Trend classification: sensitivity 56%, PPV 58%.
  - The 10-day lag was chosen to maximize correlation (a selection step). The model had to be refit on 2022 data after predicting recent data poorly (r = 0.33).
  - Source: [Hill et al. 2023 (PMC)](https://pmc.ncbi.nlm.nih.gov/articles/PMC10665827/)
- Radermacher et al. 2025, *BMC Public Health* 25:2910 (Germany, 7-day horizon) [FT-partial]:
  - Wastewater "did not statistical significantly enhance the accuracy". ARIMA MAPE was 4.76 without vs 5.42 with wastewater (worse); relative interval score 39.43 vs 47.30 (worse).
  - Tree models improved (Random Forest 8.54 to 6.62), but not significantly, and remained worse than ARIMA without wastewater.
  - Wastewater led hospitalizations by up to 8 days (10 days smoothed).
  - Source: [Radermacher et al. 2025 (PMC)](https://pmc.ncbi.nlm.nih.gov/articles/PMC12376350)
- CDC CFA wastewater-informed hospital-admissions model [FT]: The only comparative claim is qualitative. A preliminary 2022–23 analysis found it "better able to capture changes in transmission trends, such as surges and peaks". "Evaluations are underway". As of May 2024 the COVID-19 Forecast Hub had paused submissions. — [CDC CFA page](https://www.cdc.gov/forecast-outbreak-analytics/about/wastewater-informed-forecasting.html)
- Alhassan et al. (arXiv 2512.01074 v2, 24 Mar 2026; preprint) [ABS]: A retrospective study of 11 models on US national wastewater data (Mar 2022 to Sep 2024). n-sub-epidemic unweighted ensembles were best at 3–4 weeks and ARIMA/GAM best at 1–2 weeks. There is no with/without-wastewater comparison. — [arXiv 2512.01074](https://arxiv.org/abs/2512.01074)

#### Search data
- Lazer et al. 2014, *Science* ("The parable of Google Flu") [FT]:
  - Google Flu Trends (GFT) was too high in 100 of 108 weeks (Aug 2011 to Sep 2013) and overshot 2011–12 by more than 50%. Nature reported GFT predicting more than double the CDC's proportion of influenza-like-illness doctor visits (2012–13). It missed the 2009 H1N1 pandemic.
  - Out-of-sample MAE: GFT 0.486; lagged CDC 0.311; combined 0.232. By my calculation the lagged CDC data were 36% lower than GFT, and the combination 52% lower than GFT and 25% lower than lagged CDC.
  - Causes: about 50 million search terms fitted to 1,152 data points; Google's own algorithm changes (86 in Jun–Jul 2012); autocorrelated errors.
  - Source: [Lazer et al. 2014 PDF](https://cdanfort.w3.uvm.edu/csc-reading-group/lazer-flu-science-2014.pdf)

#### Genomic surveillance
- Abousamra, Figgins & Bedford 2024, *PLoS Comput Biol* 20:e1012443 [ABS]: A multinomial logistic regression fitness model forecasts variant frequency at 30 days with about 0.6% median absolute error and about 6% mean absolute error in countries with robust sequencing. "1000 sequences per week is fully sufficient". This concerns variant-frequency accuracy, not incremental skill on case or hospital forecasts. — [Bedford lab page](https://bedford.io/papers/abousamra-ncov-forecasting-fit/)

#### Mobility reliability
- Kishore et al. 2022, *Lancet Digital Health*, DOI 10.1016/S2589-7500(21)00214-4, evaluated mobility metrics as proxies for SARS-CoV-2 transmission [metadata only; the PMC fetch failed twice]. — [CrisisReady listing](https://www.crisisready.io/publications/evaluating-the-reliability-of-mobility-metrics-from-aggregated-mobile-phone-data-as-proxies-for-sars-cov-2-transmission-in-the-usa)

#### Overdispersion and superspreading (analogue of aftershock productivity variability)
- Lloyd-Smith et al. 2005, *Nature* 438:355–359 [FT-partial]:
  - SARS Singapore dispersion k = 0.16 (90% CI 0.11–0.64).
  - At R0 = 3, the extinction probability is 0.06 for homogeneous transmission, 0.33 for k = 1, and 0.76 for k = 0.16. High variation makes "outbreaks rarer but more explosive".
  - "No general rule emerges" for 20/80.
  - Source: [Lloyd-Smith et al. 2005 (PMC)](https://pmc.ncbi.nlm.nih.gov/articles/PMC7094981)
- Endo et al. 2020, *Wellcome Open Research* 5:67: COVID-19 k ≈ 0.1 (95% CrI 0.05–0.2 at R0 = 2.5). Roughly 10% of infectious individuals may cause 80% of transmissions. [ABS] — [LSHTM record](https://researchonline.lshtm.ac.uk/id/eprint/4657302)
- Marsan & Helmstetter 2017, *JGR Solid Earth* 122:5544–5560 [FT]:
  - The aftershock productivity prefactor K is lognormal. Its coefficient of variation is about 1.05 (0.99–1.11), possibly about 1.5 once modelling errors are included. At C = 1.5, "58% of main shocks trigger less than half or more than twice the mean".
  - σ(ln K) ≈ 0.86. Stress-drop variability could explain about 50% (40–80%).
  - Global fit: α = 1.38, mean K = 0.0082, branching ratio 0.74, p = 1.24, c = 0.039 days.
  - Relaxing a constant K makes ETAS inversion "very flexible and possibly unstable".
  - Source: [Marsan & Helmstetter 2017 PDF](https://www.isterre.fr/IMG/pdf/2016jb013807.pdf)
- Conversions (my calculation): gamma-distributed individual R has CV = 1/√k, so k = 0.16 gives CV 2.50 and k = 0.1 gives CV 3.16. Aftershock CV 1.05–1.5 corresponds to a gamma-equivalent k of about 0.91–0.44. A lognormal with CV 1.05 has σ(ln K) = 0.86, consistent with the paper.

### Inferences
- A rough scale of achievable gains in these fields:
  - About 30–40% WIS reduction from ensembles over a naive persistence/flat-line baseline. This is not a log-score gain and cannot be converted to nats.
  - About 0.6–1.1 nats from the best FluSight models over climatology.
  - Small and unstable gains from weighting (trained vs median ensembles) and from most covariates once a good autoregressive or self-exciting structure is present.
  - Our ETAS already earns 1.79 nats over a smoothed map, more than the best FluSight model earned over climatology. The 1.02x from ensembling and the 1.2x from catalog features sit squarely inside the epidemiological pattern.
- Where covariates helped, they measured the latent state earlier or more directly than the target series: claims and survey CLI precede reported cases by days, and wastewater leads admissions by 8–10 days. Their value fell once the baseline already used the target series autoregressively (Germany: no gain on ARIMA). Catalog-derived features are the earthquake equivalent of adding more lags of the same series. A genuine "wastewater for faults" must be an independent physical measurement with lead time (geodetic transients, tremor, slow slip), which ComCat does not contain.
- Turning-point failure is universal. Ensembles under-predict rises, over-predict falls and lose coverage at peaks. The seismic analogue is the first large event of a sequence, which has no strong catalog precursor; that is where ETAS earns nothing. Any path to large gains over ETAS must predict such "turning points" and therefore needs non-catalog information.
- Real-time vintage effects are quantified at up to 10% WIS/AUC optimism (McDonald) and −0.24 to −0.29 forecast score from revisions (Reich). Gains measured on the final ComCat (revised magnitudes and locations, late-added small events) rather than the as-of-time catalog may be similarly optimistic. This matters most for the sub-completeness-trigger result (1.09x).
- GFT and our large models are the same failure (huge feature space against a short record, 6x in-sample vs 1.05x out of sample). GFT shows a noisy covariate can still add value *in combination* with the strong autoregressive baseline (25% lower MAE than lagged CDC alone) while failing alone.
- Overdispersion: aftershock productivity is far less overdispersed than SARS or COVID transmission (gamma-equivalent k about 0.44–0.9 vs 0.1–0.16). Still, the ±2x per-event spread means a mean-productivity ETAS misallocates probability after each event. Two transferable tools:
  - A random-effects (lognormal or negative-binomial) productivity term, mainly for better calibration and coverage.
  - Sequence-specific Bayesian updating from early aftershocks, the "contact tracing" analogue.
  Gains would be confined to post-event windows and limited by the 1-hour reporting delay. Since stress drop explains about 50% of the productivity variance, a public proxy for stress drop (e.g., from moment-tensor or corner-frequency products) could carry some of that information. That link is my speculation, untested here.

### Gaps
- Could not read Kishore et al. 2022 (mobility–Rt reliability). The PMC fetch failed twice, and the fetch service limit, not the site, caused the first failure. No other quantified source on mobility's predictive decay after spring 2020 was read.
- No hub-scale, prospective, with-vs-without-wastewater comparison was found. The CDC CFA retrospective evaluation was not located; existing studies are single-region and mixed.
- No source found that scores a renewal (Rt) model alone vs the same model plus covariates within a forecast hub. The hub baselines read are naive, and the Hawkes-plus-mobility comparison is retrospective.
- Not read: Bracher et al. 2022 *Nature Communications* (pre-registered Germany/Poland study), Lopez et al. 2024 (US case forecasting challenges), FluSight 2024–25 and 2025–26 evaluations, the relaunched COVID-19 Forecast Hub (2024–26) and the variant nowcast hub results.
- The exact definition of COVIDhub-baseline was not verified in the Cramer text. McDonald et al. explicitly use a flat-line baseline.

## Q4. How do these fields evaluate rare-event forecasts and guard against hindsight bias?

### Takeaway
The working toolkit has five parts:
1. Strictly proper scores applied to *all* forecast occasions (log score; CRPS and its interval approximation, WIS), never only to cases where extremes occurred (the "forecaster's dilemma"). Tails are emphasized with *weighted* proper scores (threshold-weighted CRPS, censored likelihood).
2. Prospective, time-stamped, immutable submission (forecast hubs; hash commitment in the Financial Bubble Experiment).
3. Real-time data vintages.
4. Multiple-comparison control: Hansen's SPA test; a t > 3.0 bar for new finance factors.
5. For tail risk, elicitable risk measures and comparative backtests.

### Cited Findings
- Lerch, Thorarinsdottir, Ravazzolo & Gneiting 2017, *Statistical Science* 32(1), DOI 10.1214/16-STS588 [FT-partial]:
  - Conditioning evaluation on extreme *outcomes* rewards forecasters who always predict calamity.
  - In their simulation (10,000 observations), an "extremist" forecast is worst overall (MAE 2.51, MSE 6.96, vs perfect 0.64/0.67) but best when scores are restricted to observations above 1.64 (rMAE 1.16 vs perfect 1.35).
  - Remedies: proper weighted scores (conditional and censored likelihood, threshold-weighted CRPS) and stratifying by the *forecast* rather than the outcome. They also give a Neyman-Pearson argument favouring tests based on the unweighted log score.
  - Source: [ar5iv 1512.09244](https://ar5iv.labs.arxiv.org/html/1512.09244); [Statistical Science](https://www.projecteuclid.org/journals/statistical-science/volume-32/issue-1/Forecasters-Dilemma-Extreme-Events-and-Forecast-Evaluation/10.1214/16-STS588.full)
- Bracher, Ray, Gneiting & Reich 2021, *PLoS Comput Biol* (article 1008618 per RePEc) [FT-partial]:
  - WIS is proper and approximates CRPS. Hubs request the median plus 11 central intervals (23 quantiles).
  - FluSight truncated the log score at −10, making it improper.
  - The log score is local and ignores distance; WIS is distance-sensitive. A conservative log score "may still suit settings where a single misguided forecast is very costly".
  - Source: [ar5iv 2005.12881](https://ar5iv.labs.arxiv.org/html/2005.12881); [RePEc](https://econpapers.repec.org/RePEc:plo:pcbi00:1008618)
- Hub practice:
  - Prospective submissions (1,791 files, 556,050 predictions) with inclusion criteria and pairwise relative WIS. — [Cramer et al. 2022](https://par.nsf.gov/servlets/purl/10338216)
  - The European hub switched ensemble method mid-study (mean to median on 26 Jul 2021). — [Sherratt et al. 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10238088)
  - A retrospective Hawkes evaluation was acknowledged to favour its authors because of data revisions. — [Chiang et al. 2022](https://pmc.ncbi.nlm.nih.gov/articles/PMC8275517)
- Real-time vintages and negative controls: finalized data inflated performance by up to 10%; noise-placebo indicators gave no gain. — [McDonald et al. 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC8713796). Initial-report revisions cost −0.24 to −0.29 in forecast score. — [Reich et al. 2019](https://pmc.ncbi.nlm.nih.gov/articles/PMC6386665)
- Data-snooping control in volatility forecasting: the SPA test across 330 models found no model significantly better than GARCH(1,1) for DM/$. — [Hansen & Lunde 2005](https://www.bauer.uh.edu/rsusmel/phd/HansenLunde_Garch.pdf)
- Multiple testing in empirical finance: Harvey, Liu & Zhu 2016, *Review of Financial Studies* 29(1):5–68 [ABS]. With "hundreds of papers and factors", a new factor should clear "a t-statistic greater than 3.0", and "most claimed research findings in financial economics are likely false". — [IDEAS](https://ideas.repec.org/a/oup/rfinst/v29y2016i1p5-68..html)
- Tail-risk backtesting: Nolde & Ziegel 2017, *Annals of Applied Statistics* 11(4), DOI 10.1214/17-AOAS1041 [ABS]. Traditional backtests check an optimality property but cannot compare methods. Comparative backtests rank methods by accuracy but need an elicitable risk measure (they cover VaR, expected shortfall and expectiles). Adding comparative backtests would reward more accurate risk forecasts. — [arXiv 1608.05498](https://arxiv.org/abs/1608.05498); [AoAS](https://projecteuclid.org/journals/annals-of-applied-statistics/volume-11/issue-4/Elicitability-and-backtesting-Perspectives-for-banking-regulation/10.1214/17-AOAS1041.full)
- Noisy-target caveat: low R² against squared returns is what a correct model implies (population R² 0.064 and 0.096), so poor-looking scores must be judged against the noise ceiling. — [Andersen & Bollerslev 1998](https://faculty.washington.edu/ezivot/econ589//////AndersenBollerslevIER1998.pdf)
- Seismic evaluation caveat: validation metrics were sensitive to input and target catalogs and grid choice. Standard protocols assume Poisson behaviour, which clustered sequences violate. — [Mancini et al. 2022](https://pmc.ncbi.nlm.nih.gov/articles/PMC9787792)
- Hash-commitment pre-registration in crash forecasting (digital fingerprint published before the reveal), but with subjective −1/0/1 scoring. — [FBE Vol. II](https://arxiv.org/abs/1005.5675); [FBE Vol. III](https://ar5iv.arxiv.org/html/1011.2882)

### Inferences
- Our metric (mean per-quake log-likelihood difference, including the point-process integral term) is the right family. It is strictly proper and local, and it is exactly FluSight's exponentiated log score. Following Lerch et al., never report "hit rates on M6+ only" or performance conditioned on quakes having happened. Also report weighted-score or calibration diagnostics (e.g., PIT or coverage of rate forecasts) over all space-time bins.
- Statistical power, illustrative (my calculation; one-sided paired test, α = 0.05, power 0.8; the per-quake SD of the log-likelihood difference, σ, is assumed):
  - 1.2x (0.18 nats): about 186 target quakes at σ = 1 nat, 744 at σ = 2.
  - 1.05x: about 2,600 at σ = 1.
  - 1.02x: about 15,800 at σ = 1.
  - Bonferroni for 10 or 100 tried variants raises the 1.2x requirement to about 352 or 514 quakes (σ = 1).
  - 50x (3.9 nats): 1–2 quakes.
  So small gains on a few held-out years are statistically fragile and exposed to selection across many tried models (the Harvey-Liu-Zhu and SPA problem). A genuine 50x would be falsifiable almost immediately in prospective tests, which argues for hash-committed prospective forecasts now.
- The hub template (fixed submission times, frozen quantile or rate formats, public scoring code, a naive and an ETAS baseline, a median ensemble, a weight cap) transfers directly. The 57 zones play the role of hub "locations"; relative scores per zone would show where gains concentrate. Ensemble coverage below 80% in individual waves warns that per-zone calibration can fail even when the global average looks fine.
- The noise-placebo test (McDonald) is a cheap guard: replace a candidate feature with a bootstrapped or shuffled version, retrain, and confirm the gain disappears.

### Gaps
- Not read: Gneiting 2011 (ES not elicitable), Fissler & Ziegel 2016 (VaR and ES jointly elicitable), Kupiec/Christoffersen coverage tests, Basel traffic-light rules, White's Reality Check, the Model Confidence Set. The Nolde & Ziegel abstract does not itself state which measures are elicitable.
- The Lerch et al. GDP/inflation case study and the Neyman-Pearson section were past the truncation point.
- CSEP-style earthquake testing was not covered (assumed handled by other researchers).

## Q5. What transfers to earthquake forecasting with public data, and how plausible is each transfer?

### Takeaway
In none of these fields did finer data, ensembles, covariates or richer models deliver anything near 3.9 nats per event over a strong dynamic or self-exciting baseline. Documented out-of-sample gains over strong baselines cluster at about 0–0.4 nats (×1.0–1.5). The largest finance improvements came from (i) a new measurement of the hidden state (intraday prices → realized variance) and (ii) denoising the evaluation target. Epidemiology's best gains came from leading external indicators at short horizons and from robust median ensembles. With ComCat alone, the most plausible transfers improve *evaluation reliability and calibration*, not mean gain. A 50x target requires an independent observable of fault state, which ComCat does not contain.

### Cited Findings
- Scale anchors:
  - Volatility: intraday data in the forecast changed R² from 0.096 to 0.249 (DM/$) and from 0.328 to 0.293 (¥/DM, 10-day). — [ABDL 2003](https://users.ssc.wisc.edu/~bhansen/718/Anderson2003.pdf)
  - Target denoising: 0.047 to 0.479. — [Andersen & Bollerslev 1998](https://faculty.washington.edu/ezivot/econ589//////AndersenBollerslevIER1998.pdf)
  - Flu: best log-score skill vs climatology 0.36 vs 0.14. — [Reich et al. 2019](https://pmc.ncbi.nlm.nih.gov/articles/PMC6386665)
  - COVID deaths: ensemble relative WIS 0.61. — [Cramer et al. 2022](https://par.nsf.gov/servlets/purl/10338216)
  - Seismology: enhanced catalogs gave "no clear boost". — [Mancini et al. 2022](https://pmc.ncbi.nlm.nih.gov/articles/PMC9787792)
- Weighting and robust aggregation: medians beat means; inverse-WIS weighting gave no consistent improvement; capping weights at 0.2–0.3 helped. — [Sherratt et al. 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10238088); [Ray et al. 2023](https://arxiv.org/pdf/2201.12387)
- Overdispersion of productivity (CV about 1.05–1.5; stress drop explains about 50%). — [Marsan & Helmstetter 2017](https://www.isterre.fr/IMG/pdf/2016jb013807.pdf); superspreading k = 0.16 and k ≈ 0.1 — [Lloyd-Smith et al. 2005](https://pmc.ncbi.nlm.nih.gov/articles/PMC7094981); [Endo et al. 2020](https://researchonline.lshtm.ac.uk/id/eprint/4657302)
- Hawkes non-stationarity bias toward apparent criticality. — [Filimonov & Sornette arXiv 1308.6756](https://arxiv.org/abs/1308.6756)
- Overfitting a short record with a huge feature space (50 million terms vs 1,152 points), and the value of combining a noisy stream with a lagged baseline. — [Lazer et al. 2014](https://cdanfort.w3.uvm.edu/csc-reading-group/lazer-flu-science-2014.pdf)
- Real-time vintage optimism up to 10%. — [McDonald et al. 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC8713796)
- Hash-committed prospective forecasts. — [FBE Vol. I](https://arxiv.org/pdf/0911.0454)

### Inferences
Transfer-by-transfer assessment. Plausibility ratings and expected gains are my judgment, extrapolated from the cited magnitudes.

1. **Less-noisy proxy targets for model selection** (from realized volatility as a denoised target). Rank model variants on M4.5–5.5 targets, which give many more events and more power, then confirm on M6+.
   - Plausibility: high for improving *selection reliability*.
   - Direct gain: none. It does not raise gain by itself, but reduces the risk that the 1.2x is noise or overfit.
2. **Prospective, hash-committed forecasts with a hub protocol** (from the FBE and the COVID/Flu hubs). Freeze model, format and scoring code; publish hashes; score all 57 zones with a relative log score against ETAS and a naive baseline.
   - Plausibility: high, and cheap.
   - Gain: none directly. It makes any claimed gain credible, and a 50x claim would be testable within a handful of events.
3. **As-of-time catalog vintages in backtests** (from McDonald and Reich). Rebuild the training and test inputs from ComCat as it stood at each forecast time, if versioned data can be reconstructed. Otherwise emulate it: drop late-added events and use first-reported magnitudes.
   - Plausibility: high.
   - Expected effect: apparent gains shrink, possibly by up to about 10% of the improvement, judging from the epidemiology figure.
4. **Robust median ensembles with weight caps** (Sherratt, Ray).
   - Plausibility: high as a default.
   - Expected gain: about 1.0–1.05x, matching our 1.02x. Not a route to 50x.
5. **Random-effects productivity and sequence-specific updating** (superspreading analogue). Lognormal or negative-binomial per-event productivity, updated from early aftershocks; possibly informed by public stress-drop or moment-tensor proxies.
   - Plausibility: moderate.
   - Gain: mainly calibration and coverage after large events. Mean per-quake gain is probably small, because the triggering parents of M6+ targets are mostly smaller events whose productivity cannot be observed. That last point is my reasoning, not a source.
6. **Non-stationary background in Hawkes calibration** (from Filimonov & Sornette). Allow a time-varying background rate (e.g., during slow-slip episodes) to remove upward bias in the branching ratio and productivity.
   - Plausibility: moderate.
   - Gain: small (≤1.1x guess). It helps calibration and interpretation.
7. **HAR-style multi-scale rate features** (from Corsi). These matched ARFIMA long memory with a simple model.
   - Plausibility: low for extra gain, because ETAS's power-law Omori kernel already encodes long memory. Consistent with our 1.2x ceiling from catalog features.
8. **Independent leading covariates** (from claims, survey and wastewater indicators). The seismic analogue is a public, independent measurement of fault state with lead time: GNSS daily positions and transient detections, tremor and slow-slip catalogs, InSAR. These are public but not ComCat.
   - Plausibility: low to moderate for meaningful gains.
   - Expected size, judged from epidemiology: modest (10–30% error reductions at short lead) and degrading with horizon. Nowhere near 3.9 nats unless the physics provides a sharp, rare precursor.
9. **High-dimensional proxy data** (Google Flu Trends; also catalog-wide deep features).
   - Plausibility of large gains: low. Overfitting risk is high on a short record (GFT's 50 million terms vs 1,152 points mirrors 6x training vs 1.05x held-out).
   - Expected gain: at most a combination gain over the strong baseline, not a standalone one.
10. **LPPLS / time-to-failure crash timing.**
    - Plausibility: low. No fairly scored prospective record exists in finance, and t_c is sloppy even on long daily series.
- Bottom line for the 50x goal. In nats, 50x over ETAS (3.9 nats) is more than twice ETAS's own gain over a smoothed map (1.8 nats). It is about 4x the best FluSight gain over climatology (about 1 nat), and roughly 10–40x the best out-of-sample gains that high-frequency data or covariates achieved over strong dynamic baselines in volatility and epidemic forecasting (about 0.1–0.4 nats). No analogue found here supports an expectation of that size from catalog-only information.

### Gaps
- No source compared information gains across fields in common units. The cross-field nats comparisons are my conversions. Volatility R² gains were converted under a Gaussian assumption, and WIS/MAE gains could not be converted at all.
- Did not find quantitative evidence on GNSS, tremor or slow-slip covariates improving prospective earthquake forecasts. That belongs to the seismology researchers' scope.
- Reading log:
  - Read in full or extensively [FT / FT-partial]: Andersen & Bollerslev 1998; ABDL 2003; Corsi 2009; Hansen & Lunde 2005; Cramer et al. 2022; Sherratt et al. 2023; Ray et al. 2023 (arXiv); Reich et al. 2019; McDonald et al. 2021; Chiang, Liu & Mohler 2022; Hill et al. 2023; Radermacher et al. 2025; Lazer et al. 2014; Lloyd-Smith et al. 2005; Marsan & Helmstetter 2017; Mancini et al. 2022; Lerch et al. 2017 (arXiv); Bracher et al. 2021 (arXiv); Zhang et al. 2016; FBE Vol. I (PDF) and Vol. III; CDC FluSight 2023–24 report; CDC CFA wastewater page; Jeevanige et al. 2026 preprint.
  - Abstract or landing page only [ABS]: Filimonov & Sornette 2012; Hardiman et al. 2013; Filimonov & Sornette 2015 (arXiv 1308.6756); Chavez-Demoulin et al. 2005; Harvey, Liu & Zhu 2016; Nolde & Ziegel 2017; Brée & Joseph; Brée, Challet & Peirano; FBE Vol. II; Endo et al. 2020; Abousamra et al. 2024; Alhassan et al. (arXiv).
  - Title or metadata only [TITLE]: Bacry et al. 2015; Kishore et al. 2022; the MIT Technology Review gold article.
- Preprints and venue caveats:
  - Unpublished preprints: Alhassan et al.; Jeevanige et al.; the FBE volumes.
  - Read as arXiv, with journal versions per listings or DOI prefixes but not verified: Brée & Joseph; Brée, Challet & Peirano; Filimonov & Sornette 2015; Hardiman et al.
  - Ray et al. and Lerch et al. were read as arXiv versions of published papers (IJF 2023; Statistical Science 2017).
