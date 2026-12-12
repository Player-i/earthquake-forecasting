# Surpass the best: challengers for a head-to-head short-term forecast test

Compiled 2026-12-11. Method: web search and reading of published pages only. No code was downloaded or run. "Read" means the page was read through an automatic summary of its text, not the raw page. Section 8 marks each source as full text, partial, abstract only, or not read. [preprint] marks work without peer review.

Our setup: 57 global subduction zones; ComCat M4.0+ since 1973 (about 40,000 events at or above completeness M4.7 to 4.9 in 2000-2019); M6+ targets; updates after every quake with a 1 h reporting delay; scored by exact point-process log-likelihood (gain per M6+ quake); 2 CPU cores, no GPU. Current model: 1.20x per M6+ quake over our strong ETAS on a 1992-1999 hindcast.

Units: IGPE = information gain per target earthquake. Probability gain per quake G = exp(IGPE in nats) = 2^(IGPE in bits). Our 1.20x = 0.182 nats = 0.263 bits per quake.

---

## 1. Bottom line

1. The only ETAS work tested on **global M5+ and M6+ targets** is Nandan et al. (2021, EPJ ST). It used 362 pseudo-prospective 30-day windows from 1990 on the ANSS global catalog. A magnitude-dependent Omori kernel (MDOK) significantly beat the standard kernel. M4 auxiliary sources significantly beat M5. The best model was MDOK with Maux=4 and Mpri=5, "albeit marginally". A spatially varying background is also needed on a global catalog. With a uniform background the global branching ratio is 1.15 (supercritical); with a spatially varying background it is 0.45, and the varying model wins with p << 0.01 (Nandan et al. 2021, PRL). RichterX runs this model. I found no public code for it.
2. The strongest **off-the-shelf** ETAS is the ETH `etas` package, v4.1.0 (PyPI, MIT, released 2026-12-08). The configuration is `mc="var"` with a per-event `mc_current` column, `free_background=True`, an auxiliary window, and optionally `mc="positive"` or `beta="positive"`. The ML papers EarthquakeNPP (TMLR 2026), QuakeGen (2026) and Dervisi et al. (2025) all use it as their ETAS benchmark.
3. Published ETAS-variant gains are about the size of our 1.20x:
   - question-driven ETAS ensembles: +0.12 nats (S. California) and +0.45 nats (Italy) per quake over standard ETAS;
   - ETASI (short-term incompleteness): +0.06 to +0.13 per event, in-sample;
   - FERN+: +0.12 to +0.41 bits per quake over ETAS (Japan, small targets).
   So beating "our strong ETAS" by 1.20x does not yet show that we beat the best ETAS.
4. ML evidence:
   - **FERN** (Google, Sci Rep 2023) is the only peer-reviewed model with held-out space-time log-likelihood gains over ETAS. Its test regions are around the Japan subduction zone.
   - **RECAST** (GRL 2023) beats a temporal ETAS once training data exceed about 10^4 events.
   - The neutral benchmark **EarthquakeNPP** (TMLR 2026) found that none of five spatio-temporal neural point processes (NSTPP, DeepSTPP, AutoSTPP, SMASH, DSTPP) beats ETAS.
   - 2026 preprints (Fusion, QuakeGen) claim gains over ETAS, but they are not peer-reviewed.
5. No ML result in this survey uses M6+ targets on a global catalog. Almost all use targets of M0.6 to M3+ in California, Italy, Japan or China.

---

## 2. What our setup implies for the test

### 2.1 Short-term aftershock incompleteness (STAI) at completeness M4.7-4.9
- **USGS form**, from Page et al. (2016) as implemented in opensha-oaf: Mc(t) = max(m_cat, F*Mmain - G - H*log10 t), with t in days.
  - WORLD row: F=0.5, G=0.25, H=1.00, m_cat=4.6.
  - California/Alaska row: F=1.0, G=4.50, H=0.75.
  - Source: QuakeGen supplement, Eq. S8 and Table S3. A 2025 USGS poster gives the same World values and California G=4.75.
- **Helmstetter et al. (2006)**: m0(t,m) = m - 4.5 - 0.75 log10 t, floored at 2. Taken from Werner et al. (2011), Eq. 18-19.
- **My arithmetic** with the WORLD values. Time after the mainshock until Mc(t) falls to 4.8:
  - M7.0: about 41 min
  - M7.5: about 1.2 h
  - M8.0: about 2.1 h
  - M9.0: about 6.8 h
  
  M6+ targets are themselves incomplete only in roughly the first 8 min (M8) to 26 min (M9).
- **Consequences:**
  - (a) With our 1 h delay, STAI affects scoring windows only after M7.5+ events.
  - (b) STAI biases ETAS fits even so. Hainzl (2022) on six S. California sequences: standard ETAS gives alpha = 0.36-0.66; modelling STAI gives alpha = 0.88-1.18. The c-value is also distorted. Alpha controls how strongly an M7-9 raises the M6+ rate.
  - Every ETAS challenger must therefore treat STAI in fitting.

### 2.2 Long-term completeness
Training from 1973 crosses decades with worse completeness. A 1992-1999 hindcast trains almost entirely on that worse period, so time-varying mc (`mc="var"`) is not optional.

### 2.3 Reporting-delay fairness
- All models must condition on H(t-1h), the history known 1 h before the forecast time.
- A delay-aware ETAS should add the expected intensity from unreported events in (t-1h, t). This can be done analytically (integrate the expected rate over the blind hour, convolved with the kernel) or by simulation after large events. Without this step the ETAS baseline is handicapped, and a reviewer can say so.
- This is my reasoning, not a published protocol.
- Fit with the full history; apply the delay only when forecasting.

### 2.4 Which models can be scored with the exact point-process log-likelihood
| Model type | Models | How to score |
|---|---|---|
| Native space-time-magnitude intensity | All ETAS variants | Directly |
| Space-time intensity, no magnitude | DeepSTPP, AutoSTPP, NSTPP | Attach a Gutenberg-Richter (GR) magnitude density (b from training) |
| Time-only intensity | RECAST, Stockman NPP, Fusion | Pair with a spatial density (ETAS spatial kernel or smoothed seismicity), or compare zone-integrated temporal LL for all models |
| Rate per spatial bin | FERN | Hazard is divided by bin area in the code, so it is usable |
| No tractable exact likelihood | SMASH, DSTPP, QuakeGen | Catalog-based CSEP tests only (as EarthquakeNPP did); QuakeGen outputs gridded log-count and max-magnitude maps |
| Magnitude only | MAGNET | Pair with any ground intensity |

---

## 3. ETAS variants: measured gains

| Variant | Test | Gain vs standard ETAS (conditions) | Notes |
|---|---|---|---|
| Time-varying mc plus sub-mc triggering (Mizrahi, Nandan, Wiemer 2021, JGR; PETAI) | Pseudo-prospective, California 2000-2020, 244 windows of 30 days, 100k simulations | PETAI mean IG **0.97** per 30-day window over constant-mc ETAS at target M3.1 (p virtually 0). "Trig only" variant: 0.94. At targets M3.5-5.0, "almost no model significantly beats another" (85 events at M5.0+) | Recovery time tR about 1.97 min. M3.5 detection about 50% at 15 min after Ridgecrest M7.1. Small events mostly help forecast similar-size events |
| ETASI, blind-time STAI (Hainzl 2022, BSSA) | In-sample, 6 S. California sequences, M>=2.05 | IGPEc **0.06-0.13** per event; dAIC 442-1702; alpha 0.36-0.66 -> 0.88-1.18; b 0.79-1.10 -> 0.94-1.39; Tb 27-199 s. Synthetic: IGPEc about 0.08 | True early rates 10-100x the detected rates. Code not stated |
| Mc(t) target filtering (Helmstetter 2006; Werner et al. 2011) | California daily forecasts | Probability gain 6.0-6.3 per quake of the short-term model over the time-independent model (not over ETAS) | Also uses anisotropic kernels for M>5.5 |
| ETASI plus anisotropic kernel plus local restriction (Grimm et al. 2022, SERRA) | Ridgecrest 2019 pseudo-forecasts, 10,000 simulations | Observed count reached in 2.4% (isotropic) vs 3.7% (anisotropic) of runs (Exp 1), and 6.5% vs 14.1% (Exp 2). Direct aftershocks of the M7.1: 53 (conventional) vs 387 (ETASI anisotropic). Spatial IG only in figures | Code: github.com/ChrGrimm/ETASanisotropic |
| Global MDOK vs ETOK, auxiliary threshold Maux 3/4/5, primary Mpri 5/6 (Nandan et al. 2021, EPJ ST) | 362 pseudo-prospective 30-day windows, ANSS global, targets M5+ and M6+, 100k simulations, about 90 km pixels | MDOK significantly better for M5+ and M6+. Maux 4 significantly better than Maux 5; Maux 3 no further gain. Mpri 6 no gain over Mpri 5. Numbers only in figures | MDOK: c(M) = 10^(c0 + c1 M), omega(M) = omega0 + omega1 M. Global parameters re-estimated per window. Misfits after Tohoku and Sumatra blamed on isotropic kernels |
| Spatially varying background (Nandan, Ram, Ouillon, Sornette 2021, PRL) | 368 global 30-day experiments, plus California and NZ | "Substantially outperforms" uniform background, p << 0.01 (numbers in figures). Branching ratio: global 1.15 -> 0.45; CA 1.00 -> 0.79; NZ 1.14 -> 0.61 | Background smoothed with a power-law kernel inside the EM |
| Question-driven ensembles of flexible ETAS (Mizrahi et al. 2023, SRL) | Pseudo-prospective inter-event-time forecasts: S. California M>=2.0 (2017-21) and Italy M>=2.5 (2018-21) | Best ensemble (E221): **+0.12** nats (SoCal) and **+0.45** (Italy) per quake. Range across 64 ensembles: -0.13 to +0.12 (SoCal), -0.64 to +0.45 (Italy). Each free-productivity or free-background component alone is negative in Italy | No significance tests reported |
| European ETAS (Han, Mizrahi, Wiemer 2025, NHESS 25:991) | 1-day pseudo-prospective, 2015-2022, M>=4.6, 2558 windows, 100k simulations | All variants use varying mc. Top three: ETAS0, ETASbg with b-positive, ETAS0 with b-positive (mean IG in figures only). Without spatial binning, the variants with alpha fixed to beta score highest | Constant mc was not tested |
| Elliptic kernels, adaptive productivity (Han et al., SSA 2025 and EGU 2026) | Pseudo-prospective (Europe) | "Positive information gain"; "modest positive information gain on average"; no numbers | Abstracts only |
| ETAS-positive (van der Elst and Hainzl 2026, BSSA) | Synthetic plus S. California | "Nearly unbiased" parameters from highly incomplete catalogs; alpha close to b in SoCal. No forecast-skill numbers | Abstract only. In `etas` as `mc="positive"` |
| Time-varying background (Reverso, Marsan, Helmstetter 2015, EPSL; Nishikawa and Ide) | Transient detection, not forecasting | Aleutians: 6 transients (about 1 day, 30-50 km, about Mw5.3-equivalent moment), 9% of activity, mostly on the interface. No forecast gain reported | Swarms linked to slow slip in subduction zones (Nishikawa and Ide, ANSS M>=4.5) |
| Magnitude-dependent Omori (Davidsen and Baiesi 2016) | Descriptive, SoCal | c scales as 10^(0.66 dm); argued not to be an STAI artefact | No skill test |
| Bayesian sequence-specific productivity (USGS; Page et al. 2016) | Operational; synthetic evaluation (Schneider 2025 poster) | Bayesian sequence-specific beats generic on CRPS (qualitative) | SZ-GENERIC prior: a mean -2.47, p 0.88, c 0.018 d, b 1 |
| RETAS, renewal mainshock arrivals (Stindl and Chen) | In-sample AIC only | Japan M5.5+: 3947.7 -> 3912.0. Chile: 4320.3 -> 4296.9 | No out-of-sample test |
| HIST-ETAS (Ogata et al. 2022, EPS) | Short-term, inland Japan | Best for M4-5 short-term | Abstract only. No code found |
| Review (Zhuang and Sornette 2026) [preprint] | - | "The highest-performing models are almost always variants of ETAS-type models." gV-ETAS "may outperform" standard ETAS | No numbers |

---

## 4. ETH `etas` package: time-varying completeness, exactly

**Package facts**
- PyPI `etas` 4.1.0 (2026-12-08), MIT licence, Python >= 3.12, author Leila Mizrahi. Repository: github.com/lmizrahi/etas.
- 4.0 (2026-11-26) changes:
  - about 8x faster inversion and about 3x faster simulation;
  - parallel forecasts (`n_jobs`);
  - a docs site;
  - `predict_etas.py` renamed to `evaluate_etas.py`.
- 4.1 adds a `seed` argument for reproducible simulations.
- The changelog lists "b-positive and ETAS-positive" as special cases of varying completeness, plus a likelihood fix for varying completeness (the `zeta_plus_1` factor).

**Does it implement time-varying completeness? Yes.** It follows Mizrahi et al. (2021), Sec. 3.1. Each event carries its own completeness value, so space-time variation is possible through that value.

**Configuration keys** (from `docs/configuration.md`)

*Catalog and time windows*
- `fn_catalog` CSV columns: `id, latitude, longitude, time, magnitude`, plus `mc_current` when `mc="var"`. A pandas DataFrame can be passed as `catalog` instead.
- `auxiliary_start`: events from here on can trigger but are not modelled.
- `timewindow_start` and `timewindow_end`: the primary (training) window.
- `testwindow_end`: end of the test window, used by `etas.evaluation`.

*Region*
- `shape_coords`: list of [lat, lon] pairs or a .npy file. Default: whole globe.
- `inner_shape_coords`: only events inside are targets.
- `coppersmith_multiplier` (required, typically 100): pairs farther apart than this multiple of the Wells-Coppersmith rupture length are treated as unrelated.

*Magnitudes*
- `mc`: a number, `"var"`, or `"positive"`. With `"positive"`, each event's completeness is the previous magnitude plus `delta_m`.
- `m_ref`: required for `"var"` and `"positive"`; must be <= min(`mc_current`). The code lowers `m_ref` to the minimum if needed.
- `delta_m`: magnitude bin.
- `beta`: estimated by default; can be fixed (natural-log units) or set to `"positive"`.

*Model options*
- `free_background` (flETAS spatially variable background; bandwidth `bw_sq`, default 1).
- `free_productivity`.
- `fixed_parameters`: for example `{"alpha": "beta"}`.
- `bg_term`: a catalog column used as a covariate that drives an extra background term with rate `log10_iota`; requires `log10_iota` in `theta_0`.
- `theta_0`, `max_iterations` (default 1000), `three_dim`.

**Likelihood with varying mc** (paper, plus the code in `etas/inversion.py`)
- Sources and targets are both restricted to `magnitude >= mc_current`.
- Reference magnitude m_ref = the minimum mc.
- Each observed source k has its triggering inflated by (1 + xi_k), with xi = exp(-(a - beta - rho*gamma) * dm_k) - 1 and dm_k = mc_current(k) - m_ref. This accounts for unobserved triggers between m_ref and mc. In code: `xi_plus_1 = 1/np.exp((a - beta - gamma*rho)*delta_mc)`. The model requires beta > a - rho*gamma.
- Targets are weighted by the observation factor (1 + zeta) = exp(beta * dm). In code: `zeta_plus_1 = np.exp(beta*delta_mc)`.
- Productivity is k0 * exp(a(m - m_ref)).
- Beta is estimated by Tinti-Mulargia on magnitude minus `mc_current`.
- Fitting uses EM. Auxiliary-window events act as sources only.

**Not included**
- Rate-dependent detection (PETAI) is a separate repository: github.com/lmizrahi/petai (MIT, old pinned dependencies: numpy 1.19, pandas 1.1).
- My reading of the code: there is **no source-only magnitude threshold**. Nandan's "Maux=4 sources, M5 targets" cannot be configured. Sub-mc triggering is handled only in expectation via xi. Sources below the target threshold enter only through the auxiliary time window or the area outside `inner_shape_coords`. Replicating Maux needs a code change, for example a separate `source_mc` column.

**Shipped example** (`config/invert_etas_mc_var_config.json`, verbatim keys)
```json
{"fn_catalog": "../input_data/example_catalog_mc_var.csv", "data_path": "../output_data/",
 "auxiliary_start": "1971-01-01 00:00:00", "timewindow_start": "1981-01-01 00:00:00",
 "timewindow_end": "2022-01-01 00:00:00",
 "theta_0": {"log10_mu": -5.8, "log10_k0": -2.6, "a": 1.8, "log10_c": -2.5, "omega": -0.02,
             "log10_tau": 3.5, "log10_d": -0.85, "gamma": 1.3, "rho": 0.66},
 "mc": "var", "m_ref": 2.5, "delta_m": 0.1, "coppersmith_multiplier": 100,
 "shape_coords": "../input_data/california_shape.npy", "id": "mcvar"}
```
To run it: `runnable_code/invert_etas.py` with this config, or in Python:
`ETASParameterCalculation(config)`, then `.prepare()`, then `.invert()`, then `.store_results("output_data/", store_pij=True)`.

**Recipe for our data** (my design; check it against the docs)
- **Build `mc_current` for each event.** Take the larger of:
  - the long-term mc history for that zone and year;
  - the STAI term max over earlier events j within about 2 rupture lengths of [0.5*M_j - 0.25 - log10(dt_days)] (USGS WORLD values).
  
  Round up to 0.1.
- **Windows and magnitudes:** `m_ref` <= min(`mc_current`), about 4.7; `delta_m` 0.1; `auxiliary_start` "1973-01-01"; `timewindow_start` about 1980 (or 1976); `timewindow_end` = the refit date.
- **Region:** `shape_coords` = buffered union of the 57 zones; `inner_shape_coords` = the zone polygons. Alternatively, run 57 separate fits, at the cost of noisier parameters.
- **Model options:** `free_background=True`, `coppersmith_multiplier` 100.
- **Scoring:** use the fitted parameters in our own exact-LL scorer with the 1 h delay. The M6+ intensity is lambda(m_ref) * 10^(-b(6 - m_ref)).
- **Refits:** yearly, pseudo-prospectively.

---

## 5. Machine-learning models

### 5.1 Evidence against ETAS
| Model | Data and test | Result vs ETAS | Status |
|---|---|---|---|
| **FERN / FERN+** (Zlydenko et al. 2023, Sci Rep 13:12350) | JMA catalog, 3 regions near the Japan subduction zone. Train 1979-1995, validation 1996-2003, test 2004-2011 (ends before Tohoku). Rate log-likelihood; also 24 h count forecasts | IGPE in bits, test (ETAS / FERN / FERN+): A 2.278 / 2.308 / 2.395; B 2.616 / 2.573 / 2.749; C 1.395 / 1.717 / 1.803. FERN+ minus ETAS = **+0.117, +0.133, +0.408 bits** (G 1.08-1.33). FERN alone loses in region B. No CIs. Targets are M > Mc (small events). Inference about 1 s vs about 10 h for ETAS | Peer-reviewed |
| **RECAST** (Dascher-Cousineau, Shchur, Brodsky, Gunnemann 2023, GRL 50:e2023GL103909) | Temporal: GRU encoder plus Weibull mixture. Synthetic ETAS sets; San Jacinto (White); SCEDC; QTM | ETAS better below about 10^4 training events, RECAST better above. 2-week SoCal forecasts better in **138 of 155** intervals. Observed count outside the 95% interval 14% (RECAST) vs 33% (ETAS); full misses 1 vs 10 (all ETAS misses in Ridgecrest) | Peer-reviewed |
| Stockman, Lawson, Werner 2023 (Earth's Future 11(9)) | Temporal NPP (RNN, 64 units). AVN enhanced catalog (Mc 0.2), cut at M1.2 and above | Similar to ETAS at M3+. At Mcut 1.2, NPP minus ETAS is centred around 0.75 (units as in the paper). Wins on synthetic data with STAI | Peer-reviewed |
| **EarthquakeNPP** (Stockman, Lawson, Werner; TMLR 2026; arXiv 2410.08226) | 7 California catalogs (ComCat Mc 2.5, SCEDC, White, QTM) plus synthetic. Models: NSTPP, DeepSTPP, AutoSTPP, DSTPP, SMASH; ETAS from the `etas` package | "None of the five NPPs tested outperform ETAS." ETAS best on spatial LL everywhere; temporal LL best or tied (NPPs comparable or marginally better only in some low-threshold cases). NPPs weak after large sequences (no magnitude dependence). Leakage lesson: Chen et al.'s Japan split inflated IG vs Poisson (NSTPP 11.26 -> 1.99 when re-split) | Peer-reviewed |
| Tian, Stockman, Zhang, Werner 2026 (Earth's Future 14(8)) | DeepSTPP on the China (CENC) catalog with domain tweaks | An auxiliary training period helps (mainly immediate aftershocks). Memory and attention limits cap the gain from magnitudes. No numbers in the abstract | Peer-reviewed (abstract read) |
| Werner, Stockman, Tian, Zhang 2025 (SCEC poster) | NPPs vs USGS operational forecasts, Ridgecrest and Puerto Rico | Generative NPPs underperform on catalog-based tests; likelihood-based NPPs give "marginal temporal information gains over USGS" | Poster |
| Fusion (Xiong et al. 2026, arXiv 2608.18791) | Temporal LSTM NPP with Omori and GR features. EarthquakeNPP catalogs plus AVN | Highest mean temporal LL on all 5 catalogs (values in figures). ETAS "competitive or higher" above Mcut about 2.3. ETAS/GR better for magnitudes in 5 of 6 panels. Event-wise win fraction 54.9-58.4% | [preprint] |
| QuakeGen (W. Zhu 2026, arXiv 2607.24109) | Conditional diffusion model, gridded 64x64 (log-count, max magnitude). Global: 2,126 M4.5+ mainshocks, train 1990-2023, test 80 in 2024-25. Regional: QTM | Regional total LL (TLL) vs ETAS: 0.38 vs 0.27 (24 h), 0.48 vs 0.33 (168 h); IG 1.66 vs 1.49 (24 h). Global vs USGS Reasenberg-Jones (RJ), IG nats per quake: 3.65 vs 2.23 (3 h), 1.64 vs 0.99 (720 h). Not ETAS globally | [preprint] |
| MAGNET (Berman, Zlydenko, ... Bar-Sinai; Sci Rep 2026) | LSTM conditional magnitude model; SoCal, NZ, Japan | About **0.07 bits per quake** over GR on average (about 0.15 in Japan). Not compared with ETAS | Peer-reviewed |
| Dervisi et al. 2025 (EPS 77:185) | SmaAt-UNet and Earthformer; daily maps; 24 h rate in 2x2 deg boxes | Similar to ETAS (F1 0.680 / 0.679 vs 0.644). No LL reported | Peer-reviewed |
| Zhang, Zhan, Huang, Sornette 2025 (GJI 240:81) | FCN on California log-energy grids | Molchan area skill: M5, 15 d: 0.864 vs ETAS 0.830. "Close to ETAS" overall. No LL | Peer-reviewed |
| CL-ETAS (arXiv 2310.02574), MagST-PP (KDD MiLeTS 2026 workshop), Srivastava et al., Kohler et al. 2026 | Various | Pass/fail tests only, an implausible ETAS baseline, or no ETAS comparison | Weak |
| Zhan et al. 2026, "Neural Modulated Renewal Processes" (Earth's Future) | - | Not read (seen only in search results) | - |

Caution for reviewers' expectations: Mignan and Broccardo (Nature 2019, "One neuron versus deep learning in aftershock prediction") showed that a 2-parameter logistic model matched a deep network on aftershock patterns. ML claims need simple, strong baselines.

### 5.2 Code, licence, inputs, CPU feasibility (about 40k events, 2 cores)
The CPU estimates are mine. Where a GPU time is published, I assumed a 2-core CPU is 20-50x slower for these small PyTorch models.

| Model | Repo | Licence | Framework | Input | Published compute | Est. training on 2 cores |
|---|---|---|---|---|---|---|
| FERN | github.com/google-research/google-research/tree/master/earthquakes_fern (single `FERN.ipynb`) | Apache-2.0 (notebook header) | TensorFlow/Keras + gin | DataFrame `time` (s since epoch), `longitude, latitude, depth, magnitude, x_utm, y_utm`. Grid set by `longitude_range`, `latitude_range`, `grid_side_deg`. `JAPAN_PROJECTION` (UTM 54) must be replaced | Training time not reported. Small net (16-64 units), Adam 3e-4, batch 32, 20 epochs | Unknown; my guess 2-24 h per run on a 0.5-1 deg grid. Feature building over cells x times dominates |
| RECAST | github.com/keliankaz/recast; Zenodo 10.5281/zenodo.8161777 (v1.0.1) | UC Santa Cruz Noncommercial | PyTorch Lightning | Built-in catalog classes; a custom class is needed (format not documented in README); sequences of (time, magnitude) | Trained on >1M events on one consumer GPU; likelihood is O(N) | 0.5-3 h. CPU supported: remove `cudatoolkit` from `environment.yml` |
| EarthquakeNPP suite | github.com/ss15859/EarthquakeNPP | MIT (repo); NSTPP part CC BY-NC 4.0 | PyTorch (torch 1.12 in paper) | Preprocessing notebooks in `Datasets/`; custom format not documented on landing page | A100 times for 79k ComCat events: DeepSTPP 0:16, AutoSTPP 1:34, SMASH 2:21, DSTPP 20:06, NSTPP 3 d 5 h, ETAS 8:59 (older etas version) | DeepSTPP 2-8 h; AutoSTPP 15-60 h; SMASH 1-4 d (no exact LL); DSTPP and NSTPP infeasible |
| AutoSTPP / DeepSTPP | github.com/Rose-STL-Lab/AutoSTPP (contains Deep-STPP); the DeepSTPP repo is a stub | MIT | PyTorch (poetry/conda) | Configs in `configs/`; `make run_stpp config=...` | See above | See above |
| Neural STPP | github.com/facebookresearch/neural_stpp | CC BY-NC 4.0 | PyTorch 1.6+, torchdiffeq | `data/download_and_preprocess_<data>.py` | Days on GPU | Infeasible |
| Stockman NPP | github.com/ss15859/Neural-Point-Process | Not stated | PyTorch | (time, magnitude) | Single CPU in paper | <1 h |
| Fusion | github.com/XiongTLu/FusionEarthquake | Not checked (README not read: rate limit) | - | (time, magnitude) | Not visible | <1 h (small LSTM) |
| MAGNET | github.com/Ner-Ber/MAGNET; Zenodo 14066185 | Not checked | LSTM | Catalog | - | 1-6 h |
| QuakeGen | github.com/AI4EPS/QuakeGen (ai4eps.github.io/QuakeGen) | Not stated | Diffusion U-Net | Gridded windows | 5x10^5 steps, batch 128, GPU cluster | Infeasible |
| PETAI | github.com/lmizrahi/petai | MIT | numpy/pandas (old versions) | CSV | - | 2-10x an ETAS fit |
| Anisotropic ETAS (Grimm) | github.com/ChrGrimm/ETASanisotropic | Not checked | - | - | - | Hours |
| USGS OAF | DOI 10.5066/P1FJSYVJ (Barall and van der Elst 2025) | CC0 | Java (opensha-oaf) | ComCat | - | Minutes |

---

## 6. Operational systems and global short-term forecasts

**USA (USGS)**
- Models: Reasenberg-Jones or ETAS, temporal only, with generic, sequence-specific or Bayesian parameters.
- Products: 1 day, 1 week, 1 month and 1 year forecasts for M3+ up to M7+. No spatial forecasts.
- Coverage: M4+ in the contiguous US and M5+ in other states and territories, plus occasional international events.
- Generic priors come from Page et al. (2016) by tectonic regime, including the global Mc(t) above.
- The OAF server polls ComCat continuously.
- I found no adoption date for ETAS. The 2024 Annual Review ("Aftershock forecasting") says most forecasts still rest on 1980s statistical models, physics-based models "don't yet outperform", and ML "shows promise".

**Italy (OEF-Italy)**
- Ensemble of ETAS (Lombardi and Marzocchi), ETES (Falcone) and STEP, three versions each.
- 7-day forecasts for ML4+, updated daily and after ML3.5+ events (15 min catalogue check).
- Prospective since 2013. The N-test shows underestimation (151 observed).
- The authors plan to add Mizrahi-style incompleteness handling, RESTORE gap filling, and physics-based models.

**New Zealand**
- STEP, ETAS, EEPAS and PPE plus the NSHM, combined in a Hybrid Forecast Tool.
- Example: Kaikoura 1-year forecasts at M5-5.9, M6-6.9 and M7+.
- Forecasts below M5 are on hold pending new magnitudes (Mizrahi et al. 2024 review).

**Japan**
- Since the 2016 Kumamoto sequence, JMA gives no aftershock probabilities in the first week.
- Omi et al. (2019, SRL) built a prototype automatic system on Hi-net that starts about 3 h after a mainshock and updates hourly.
- Nankai Trough "Extra Information" was first issued on 2024-08-08 after the Hyuganada M7.1. It was a qualitative statement that likelihood had increased.

**Switzerland and Europe**
- `etas` ships OEF entrypoints for suiETAS, genETAS and Europe (hermes).
- European harmonised ETAS: Han et al. (2025), see Sec. 3.

**China**
- AoyuX (Li, Zhang, Sornette, arXiv 2510.14407): monthly ETAS forecasts, 288 windows from 2000-2023, ETAS only.

**Global short-term forecasts**
- RichterX: non-authoritative, global since 2019, runs the Nandan et al. (2021) model.
- Rx TimeMachine (EGU 2021): pseudo-prospective daily global probabilities from 1990-2020 at about 40 km, with 7-30 day windows and 75-300 km spatial windows, via an API. I did not verify whether it is still available in 2026.
- Kagan and Jackson (2011, GJI): daily global 0.5 deg forecasts. Short-term gains of about 2.0 (GCMT) and 3.7 (PDE) over a temporally random but spatially localised null.
- QuakeGen (2026) [preprint]: research-grade global aftershock forecasts.
- The only CSEP western Pacific experiment I found (Eberhard et al. 2012) used 1-year forecasts at Mw>=5.8; a smoothed-seismicity model ranked first, so it says nothing about short-term skill.

---

## 7. What reviewers and CSEP expect before "beats the best"

1. **Strict pseudo-prospective design.**
   - Each forecast uses only data before (t - 1 h), and the same information set for every model.
   - Refit on an expanding window.
   - Choose hyperparameters on a validation period that ends before the test period.
   - Make no choices after seeing the test results.
   - Freeze and time-stamp code and configurations; pre-registering is ideal.
   - The Mizrahi et al. (2024) review: prospective testing "provides the most objective view of the forecast skill"; retrospective results are "an upper bound to truly prospective performance".
2. **More than one test period.** 1992-1999 is a single 8-year window. Add 2000-2019 and 2020-2026, and start a truly prospective run from 2027 (for example with floatCSEP or a time-stamped archive).
3. **Baselines.**
   - Time-independent smoothed seismicity.
   - Standard ETAS.
   - The best ETAS variants (Sec. 9, ranks 1-3, 8-10).
   - Published ML models (FERN, RECAST, an EarthquakeNPP NPP).
   - An operational-style model (USGS Bayesian RJ with Page 2016 priors).
   - Ensembles.
   - Use the `etas` package so the reference ETAS is recognisable.
4. **Tests and statistics** (pyCSEP: github.com/SCECcode/pycsep, `conda install -c conda-forge pycsep`).
   - IGPE with paired T-test and W-test (Rhoades et al. 2011).
   - Consistency tests: N, M, S, cL for gridded forecasts; N, M, S and pseudo-likelihood for catalog-based forecasts.
   - Report the number term and the log term separately.
   - Use proper scores (log, Brier) and avoid the parimutuel gambling score, which is improper for more than 2 models (Serafini et al. 2022).
   - Show cumulative IG over time: IG "can be unduly influenced by a few observations" (Serafini et al. 2022).
   - Use a block bootstrap by sequence or zone, because events are not independent.
5. **Robustness.**
   - Break results down by zone; show the gain is not driven by one or two zones or by the largest sequences (Sumatra 2004, Tohoku 2011).
   - Repeat at M6.5+ and M7+.
   - Report sensitivity to the mc and STAI choices.
   - Note that ComCat magnitudes and locations are revised later, so the test cannot reproduce real-time data.
   - Self-consistency check: compare the model's observed log-likelihood with the distribution from catalogs it simulates itself (Zhuang and Sornette 2026).
6. **Fair ML comparisons.** Use time-ordered splits; the EarthquakeNPP Japan re-split collapsed reported gains. Give every model the same catalog, threshold, region and delay. Attach magnitude models where needed. Report training cost.

---

## 8. Sources

**Read: full text, or nearly full** (through automatic summaries)
- Mizrahi, Nandan, Wiemer 2021 (arxiv.org/pdf/2105.00888)
- EarthquakeNPP v3 (arxiv.org/html/2410.08226v3, both parts); TMLR 2026 bibtex (jmlr.org/tmlr/papers/bib/dIcNAg6ZuZ.bib)
- QDE: Mizrahi et al. 2023 (arxiv.org/pdf/2207.06247; par.nsf.gov/servlets/purl/10421632)
- Stockman et al. 2023 (arxiv.org/pdf/2301.09948)
- FERN (pmc.ncbi.nlm.nih.gov/articles/PMC10390553) and `FERN.ipynb` (first two thirds)
- RECAST full text via ResearchGate (first 100k of 159k characters)
- Nandan et al. 2021 global models, preprint (research-collection.ethz.ch bitstream cd10ee62...)
- Nandan et al. 2021 PRL (arxiv.org/pdf/2012.06013)
- Hainzl 2022 (gfzpublic 5011405.pdf)
- Grimm et al. 2022 (epub.ub.uni-muenchen.de/106836)
- Werner et al. 2011 (arxiv.org/pdf/0910.4981)
- Davidsen and Baiesi (arxiv.org/pdf/1606.03958)
- Han et al. 2025, final manuscript (egusphere-2023-3153 version 4)
- Fusion (arxiv.org/html/2608.18791v1)
- QuakeGen (arxiv.org/pdf/2607.24109, including supplement S1.2)
- AoyuX (arxiv.org/pdf/2510.14407)
- MAGNET (arxiv.org/pdf/2408.02129)
- Dervisi et al. 2025 (nora.nerc.ac.uk/id/eprint/540643)
- Spassiani et al. 2023 OEF-Italy (earth-prints.org 2122/16524)
- Eberhard et al. 2012 (core.ac.uk/download/85216145.pdf)
- Reverso et al. 2015 (isterre.fr)
- RETAS (arxiv.org/pdf/2112.07861)
- pyCSEP accepted version (zenodo 7064845)
- Serafini et al. 2022 (arxiv.org/pdf/2105.12065)
- Zhuang and Sornette 2026 (arxiv.org/pdf/2607.26918)
- CL-ETAS (arxiv.org/pdf/2310.02574)
- MagST-PP (kdd-milets.github.io)
- arxiv 2509.14661 and 2603.03079
- `etas` sources: README, PyPI page, `etas/inversion.py`, CHANGELOG, `docs/configuration.md`, `config/invert_etas_mc_var_config.json`, GitHub API listings
- Schneider 2025 USGS poster (hazards.colorado.edu)

**Partial**
- Mizrahi et al. 2024 Reviews of Geophysics (Massey repository copy; first quarter only)
- Zhang et al. 2025 GJI (about half)

**Abstract or landing page only**
- van der Elst and Hainzl 2026 (ETAS-positive)
- Tian et al. 2026
- Werner et al. 2025 poster
- Hardebeck et al. 2024 Annual Review
- Omi et al. 2019
- Kagan and Jackson 2011
- Page and van der Elst 2022
- van der Elst and Shaw 2015
- Han et al. SSA 2025 and EGU26
- Rx TimeMachine
- SMASH (PMLR)
- HIST-ETAS (EPS 2022)
- Nishikawa and Ide (AGU Chapman)
- SCEC RECAST node
- USGS OAF background and overview pages
- GeoNet Kaikoura page
- HERP August 2024 page
- Repository landing pages: AutoSTPP, DeepSTPP, neural_stpp, EarthquakeNPP, RECAST, PETAI; Zenodo record 8161777

**Not read**
- Zhan et al. 2026 Earth's Future (search hit only)
- RECAST publisher (Wiley) page
- EarthquakeNPP TMLR PDF on OpenReview (fetch failed; used arXiv v3)
- FusionEarthquake README (rate-limited twice)
- Sci Rep 2026 article s41598-026-79541-8 (fetch failed; content unknown)
- Page et al. 2016 full text (formula verified via the QuakeGen supplement and the USGS poster)
- Helmstetter et al. 2006 itself (formula via Werner et al. 2011)
- Mignan and Broccardo 2019 (search result only)

---

## 9. Ranked challengers a head-to-head test must include

Priority: P1 = must include; P2 = include if budget allows, or expect a reviewer to ask; P3 = cite or treat as optional. CPU times are my estimates for about 40k events on 2 cores; refits are yearly over 1992-2019 (about 28 fits).

| Rank | Challenger | What it is | Evidence against ETAS | Code and run recipe for our data | Est. CPU time | Priority |
|---|---|---|---|---|---|---|
| 1 | Global MDOK-ETAS (Nandan et al. 2021; the RichterX model) | Global ETAS with magnitude-dependent Omori kernel (c(M) = 10^(c0 + c1 M), omega(M) = omega0 + omega1 M), M4 auxiliary sources, M5 primary, spatially varying background (Nandan PRL 2021) | Only variant tested on global M5+/M6+ targets: MDOK significantly beats ETOK; Maux4 significantly beats Maux5 (362 windows of 30 days). Varying background p << 0.01, branching ratio 1.15 -> 0.45 | No public code found. Extend the `etas` kernel (2 extra parameters, plus a source-only magnitude column for M4.0+ sources) or write your own EM. Targets: M >= `mc_current`. Global parameters, scored per zone. Same STAI handling as rank 2 | Fit 1-6 h; refits 1-7 d; plus about 1 week development | P1 |
| 2 | Incompleteness-aware ETAS, ETH `etas` 4.1 (best off-the-shelf) | `mc="var"` with per-event `mc_current` (zone/decade mc history plus USGS WORLD STAI Mc(t)), `free_background=True`, auxiliary window from 1973, `inner_shape_coords` = zones | PETAI: +0.97 IG per 30-day window at M3.1 (CA), not significant at M3.5-5.0. ETASI: +0.06-0.13 per event and corrects alpha bias (0.36-0.66 -> 0.88-1.18). Benchmark used by EarthquakeNPP, QuakeGen and Dervisi | `pip install etas` (MIT, Python >= 3.12). Config as in Sec. 4. `invert_etas.py` or `ETASParameterCalculation`. Score with our exact LL plus the 1 h delay and an expected blind-hour term | Fit 0.5-3 h (1-6 h with free background); refits 1-7 d; scoring minutes | P1 (reference ETAS) |
| 3 | ETAS-positive / b-positive (van der Elst and Hainzl 2026; `mc="positive"`, `beta="positive"`) | Fits using only events larger than their predecessor (complete intervals), which is robust to STAI without an Mc(t) model | Synthetic: nearly unbiased vs strongly biased classical fits. Europe: b-positive variants in the top 3 (Han 2025). No M6+ skill numbers | Same package: `mc="positive"`, `m_ref` about 4.7, `delta_m` 0.1; or `mc="var"` plus `beta="positive"` | Same as rank 2 | P1 (cheap robustness arm) |
| 4 | FERN / FERN+ (Zlydenko et al. 2023) | Neural rate model: ETAS-like recent-quake encoder, multi-scale seismicity counts and location embedding. FERN+ adds sub-Mc quakes as features | Held-out Japan subduction regions 2004-2011: FERN+ minus ETAS +0.117, +0.133, +0.408 bits per quake (G 1.08-1.33); FERN alone mixed. Small targets, no CIs | `FERN.ipynb` (Apache-2.0, TF/Keras + gin). Build the DataFrame (time s, lon, lat, depth, mag, x_utm, y_utm); per-zone UTM projection; 0.5-1 deg grid; `target_magnitude` = mc; M4.0-4.6 as FERN+ features; M6+ rate = rate x GR fraction; cut features at t - 1 h | Unknown; guess 2-24 h per run; inference about 1 s | P1 (only peer-reviewed ML with held-out space-time gains in a subduction setting) |
| 5 | RECAST (Dascher-Cousineau et al. 2023) | Temporal neural TPP (GRU plus Weibull mixture) | Beats temporal ETAS above about 10^4 training events; 2-week forecasts better in 138 of 155 intervals; 95% interval misses 14% vs 33% | github.com/keliankaz/recast (PyTorch Lightning; UCSC noncommercial licence; CPU OK). Write a custom catalog class. Train one shared model on the 57 zone sequences: about 700 events per zone is below the crossover unless pooled. Pair with the ETAS spatial kernel and GR for space-time LL, or compare zone-integrated temporal LL | 0.5-3 h per run | P1 |
| 6 | ETAS plus covariate background (`etas` `bg_term`) | ETAS with an extra background term driven by a covariate column (rate `log10_iota`) | Control, not a published winner | Use only if our model takes non-catalog inputs (for example geodetic transient indicators): give ETAS the same signal, so the gain is not just extra information | Same as rank 2 | P1 if our model uses external data |
| 7 | AutoSTPP and DeepSTPP (best EarthquakeNPP neural STPPs) | Neural spatio-temporal point processes without magnitude dependence | EarthquakeNPP (TMLR 2026): no NPP beats ETAS; ETAS best spatial LL everywhere; AutoSTPP best NPP spatially | github.com/ss15859/EarthquakeNPP (MIT) plus Rose-STL-Lab/AutoSTPP (MIT). Preprocess like the `Datasets/` notebooks, `make run_stpp_earthquakeNPP config=...`, force CPU, attach a GR magnitude density | DeepSTPP 2-8 h; AutoSTPP 15-60 h | P2 (expected to lose; pre-empts reviewers) |
| 8 | Question-driven ETAS ensemble (Mizrahi et al. 2023) | Mixes standard, free-productivity and free-background ETAS per sub-question (background number and location, aftershock number and location) | Best ensemble +0.12 nats per quake (SoCal), +0.45 (Italy) over standard ETAS; no significance tests | `etas` with `free_productivity` and/or `free_background` (4 fits), then combine per question | About 4x rank 2 | P2 |
| 9 | Anisotropic / finite-fault kernel for M>=7 (Grimm et al. 2022; Han et al. 2025-26 elliptic kernels) | Line-segment or elliptic spatial kernel oriented by early aftershocks or strike | Ridgecrest productivity forecasts improve; Han et al. report positive IG (no numbers); Nandan 2021 global misfits after Tohoku and Sumatra blamed on isotropy | github.com/ChrGrimm/ETASanisotropic (licence not checked), or own code. Orient using events reported before t - 1 h | Hours per fit plus development | P2 (most relevant for M8-9 megathrust) |
| 10 | PETAI / ETASI (explicit rate-dependent detection) | ETAS with a network recovery or blind-time detection model | See rank 2; ETASI dAIC 442-1702 in-sample | github.com/lmizrahi/petai (MIT, old pinned dependencies). ETASI code not public (Grimm's repo uses the model) | 2-10x rank 2 | P2 |
| 11 | USGS-style Bayesian RJ/ETAS (Page et al. 2016 priors) | Operational aftershock model: generic tectonic priors (SZ-GENERIC a -2.47, p 0.88, c 0.018 d, b 1) plus Bayesian sequence update | The operational US baseline. QuakeGen beats it globally (IG 3.65 vs 2.23 nats at 3 h) | opensha-oaf (CC0, Java), or re-implement per mainshock with the same Mc(t) | Minutes | P2 (operational reference) |
| 12 | Rx TimeMachine / RichterX archive (Nandan model) | Independently produced global pseudo-prospective probabilities, 1990-2020 | Represents rank 1 as run by its authors | API (2021); availability in 2026 not verified. Gridded, so use a binned comparison only | None | P2 if still accessible |
| 13 | Fusion scaling-law NPP [preprint 2026] and Stockman NPP (2023) | Temporal LSTM NPPs with Omori and GR features | Fusion: higher temporal LL than ETAS at low Mcut, ETAS competitive above Mcut about 2.3, worse on magnitudes. Stockman: ties ETAS at M3+ | github.com/XiongTLu/FusionEarthquake; github.com/ss15859/Neural-Point-Process | <1 h | P3 |
| 14 | MAGNET magnitude head (Berman et al. 2026) | LSTM conditional magnitude density | +0.07 bits per quake over GR; no ETAS comparison | github.com/Ner-Ber/MAGNET. Pair with the rank-2 ground intensity to test whether our gain comes from magnitude predictability | 1-6 h | P3 (diagnostic) |
| 15 | Cite only: QuakeGen [preprint], SMASH, DSTPP, NSTPP, gridded CNNs and transformers (Dervisi 2025; Zhang 2025), CL-ETAS, MagST-PP, HIST-ETAS, RETAS | Generative, gridded, or no public code | QuakeGen TLL 0.38 vs 0.27 (ETAS, 24 h, QTM); others about equal to ETAS, not comparable, or in-sample only | No exact LL, GPU-only, or no code | Infeasible or not comparable | P3 |
