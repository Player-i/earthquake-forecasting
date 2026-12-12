# earthquake-forecasting

Short-term earthquake forecasting experiments built around ETAS, the standard model of how earthquakes trigger
aftershocks. The main result is a learned correction to ETAS (called v3 here). It beats ETAS on the public
EarthquakeNPP benchmark and in pre-registered global hindcasts. The repository also keeps the negative results:

- a GPS earthquake-precursor claim that did not survive a stronger test;
- GPS slow slip that did not improve forecasts;
- a newer model (v4) that lost its own pre-registered test.

Everything here is retrospective: past data and held-out test periods, with no live forecasts yet.

## Main results

### EarthquakeNPP benchmark: 7 California catalogs

EarthquakeNPP ([Stockman, Lawson and Werner 2026](https://arxiv.org/abs/2410.08226), TMLR) fixes train, validation
and test windows for each catalog and provides a fitted ETAS model. None of the five neural point processes in the
benchmark paper beats that ETAS.

v3's correction sits on top of the benchmark's own ETAS. Every choice was made on validation data, and each test
window was scored once.

**How to read the gains:**
- The gain is the test log-likelihood per earthquake, in natural-log units, with 95% intervals from a 30-day block
  bootstrap.
- A gain of 0.25 means the observed earthquakes were e^0.25 = 1.28x more likely under v3.
- The strongest ETAS is ETAS refit with an adaptive background map, in the style of Helmstetter et al. (2007). It is
  the best ETAS version on every catalog.

| Catalog | Test quakes | Gain over the benchmark's ETAS | Gain over the strongest ETAS we built |
|---|---|---|---|
| ComCat, M2.5 | 21,889 | +0.306 (0.270 to 0.344) | +0.176 (0.145 to 0.210) |
| SCEDC, M2.0 | 13,062 | +0.596 (0.556 to 0.617) | +0.504 (0.423 to 0.542) |
| SCEDC, M2.5 | 5,464 | +0.419 (0.370 to 0.538) | +0.299 (0.278 to 0.353) |
| SCEDC, M3.0 | 2,063 | +0.282 (0.203 to 0.494) | +0.107 (0.075 to 0.189) |
| White, M0.6 | 24,080 | +0.254 (0.235 to 0.277) | +0.155 (0.127 to 0.181) |
| QTM San Jacinto, M1.0 | 4,399 | +0.330 (0.289 to 0.376) | +0.158 (0.095 to 0.234) |
| QTM Salton Sea, M1.0 | 4,103 | +0.403 (0.359 to 0.450) | +0.300 (0.247 to 0.348) |

![v3's gain over three ETAS versions on the 7 catalogs](results/npp_gains.png)

**Checks:**
- **Independent audit.** A separate audit of the pipeline found no leak, and no scoring error moving any total by
  0.01 per quake or more.
- **Null test.** The same recipe was run on 15 catalogs simulated from ETAS itself. It gains 0.000 to 0.010 per quake
  there, and never beats the true model that generated the data.
- **Locked code.** All 7 catalogs were re-scored from checksum-locked code, and every total matches to 1e-11.

Full report: [results/earthquakenpp_benchmark_report.md](results/earthquakenpp_benchmark_report.md).

### Global subduction zones: pre-registered hindcasts

**Setup:**
- 57 subduction zones, USGS ComCat earthquakes, M6+ targets.
- Forecasts are updated one hour after each quake is catalogued.
- Each test was frozen in a pre-registration, with checksums, before any test-period score was seen.

**Deciding test, 1992-1999 (703 quakes):** v3 beats strong ETAS by **1.20x per quake** (95% interval 1.15 to
1.26).

**Head-to-head, 1983-1991 (669 quakes), a period nothing had been scored on:**

| Challenger | v3's gain per quake over it |
|---|---|
| Strong ETAS (ETH `etas` package) | 1.21 (1.15 to 1.28) |
| ETAS with time-varying catalog completeness | 1.19 (1.12 to 1.26) |
| Best ETAS variant we built | 1.32 (1.23 to 1.41) |
| Ensemble of ETAS variants | 1.20 (1.14 to 1.28) |
| RECAST (official code) | 1.18 (1.11 to 1.26) |
| FERN+ (official code) | 1.43 (1.32 to 1.55) |

The follow-up model v4 also beat every outside challenger, but lost to v3: 0.96 (0.93 to 0.99). By the rule set
before the test, its claim failed.

Reports: [forecast_v3_report.md](results/forecast_v3_report.md) and
[forecast_v4_report.md](results/forecast_v4_report.md).

### What did not work

- **GPS earthquake precursors.**
  - We reproduced the precursor stack of [Bletery & Nocquet (2023)](https://doi.org/10.1126/science.adg2565) from
    their data.
  - A new detector is blind to network-wide GPS noise and needs 3.9x to 5.9x less precursor moment. It finds nothing:
    p = 0.52 to 0.71.
  - Yet it would have caught a precursor of the claimed size 99.7% to 100% of the time.
- **GPS slow slip as a forecast signal.**
  - A blind detector found 30 of 45 major Cascadia tremor episodes, with no false alarms.
  - In a pre-registered worldwide test, though, quakes inside slow-slip alarms came at the rate strong ETAS already
    expects (gain 0.97). The alarms held only 0.7% of quakes.
- **More model capacity.**
  - Large models looked 6.3x better than strong ETAS on the years they were fitted on, but only 1.05x on unseen years.
  - Everything learnable from the earthquake catalog alone capped at about 1.2x per M6+ quake over strong ETAS.

[FINDINGS.md](FINDINGS.md) tells the whole story in order.

## What is in here

| Folder | Contents |
|---|---|
| `forecast_v4/npp/` | EarthquakeNPP benchmark: v3's method, ETAS with fixed and adaptive background maps, re-scoring, gain breakdown |
| `forecast_v4/` | Global head-to-head harness (`h2h/`), ETAS variants (`be/`), the learned correction (`corr/`), v4 (`v4/`), RECAST and FERN adapters (`ml/`) |
| `forecast_v3/`, `forecast_v2/` | Earlier forecast models, the catalog ceiling study, ComCat loading |
| `etas/`, `etasfast/` | ETAS in C. `etasfast` reimplements the ETH `etas` fit, forecast and simulator, 109x faster, checked against the package |
| `aicat/` | Weekly machine-learned correction to strong ETAS |
| `slowslip/` | Causal GPS slow-slip detector and the worldwide alarm test |
| `fastprecursor/` | GPS precursor replication: fast engine for the published method, and the projected matched filter |
| `audit/` | Independent audit and null test of the benchmark result |
| `results/` | Every report, pre-registration, figure and result table, plus frozen models and checksum lists |
| `research/` | Literature review of how other fields forecast rare events, with notes |
| `history/` | Chronological archive of the 398 analysis cells behind all of the above |
| `tools/` | `verify_hashes.py` |

## Reproducing

**Requirements:** Python 3.13, the packages in `requirements.txt`, and gcc with OpenMP. The C libraries compile on
first import.

**Two environment variables:**
- `QUAKE_ROOT`: this repository. It is found automatically when a script runs from here.
- `QUAKE_WORKDIR`: a folder whose `.cache/` holds the data. Paths in the code and reports that start with `.cache/`
  are relative to it. The data, about 11 GB, is not in the repository.

**EarthquakeNPP benchmark.** Run these in order:

```bash
export QUAKE_WORKDIR=$HOME/quake-work
bench="$QUAKE_WORKDIR/.cache/forecast_v4/npp_bench/repo"
git clone https://github.com/ss15859/EarthquakeNPP "$bench"
git -C "$bench" checkout --detach 26d18048e1ca8ff2b02c7016b993de48ed0760f5
cd forecast_v4/npp
python run_npp.py ComCat_25        # v3's method against the benchmark's ETAS
python run_free.py ComCat_25       # ETAS with a fixed-width background map
python rescore_frozen.py ComCat_25 # prepare the adaptive and breakdown inputs
python run_adaptive.py ComCat_25   # ETAS with an adaptive background map
python breakdown.py ComCat_25      # where the gain comes from
```

- **Catalog names:** ComCat_25, SCEDC_20, SCEDC_25, SCEDC_30, WHITE_06, SanJac_10, SaltonSea_10.
- **Outputs** go to `$QUAKE_WORKDIR/.cache/forecast_v4/npp_bench/`. The published ones are in
  `results/earthquakenpp/`.

**Global studies.** The global scripts expect zone catalogs and ETAS fits under `$QUAKE_WORKDIR/.cache/`, built by
cells in `history/analysis_cells.py`: the zone polygons, the ComCat download and the strong ETAS fits.
`forecast_v3/comcat.py` fetches ComCat. Rebuilding from scratch means re-running those cells in order. A cleaner
pipeline is still to do.

**Checksums.** `python tools/verify_hashes.py` compares the published files with the checksum lists written when each
test was frozen. For publication, machine-specific paths in some scripts were replaced by `REPO_ROOT` and
`QUAKE_WORKDIR`. Those scripts show as "differs"; nothing else was edited.

## Data and code from others

- **Earthquake catalogs:** USGS ComCat, plus the SCEDC, White and QTM catalogs as packaged by EarthquakeNPP.
- **Plate boundaries:** PB2002 ([Bird 2003](https://doi.org/10.1029/2001gc000252)).
- **Slab geometry:** Slab2 ([Hayes et al. 2018](https://doi.org/10.1126/science.aat4723)).
- **GPS:**
  - Nevada Geodetic Laboratory positions ([Blewitt et al. 2018](https://doi.org/10.1029/2018eo104623));
  - the data of Bletery & Nocquet (2023) on Zenodo (record 8064086).
- **Tremor:** the PNSN tremor catalog.
- **ETAS:** [Ogata (1988)](https://doi.org/10.1080/01621459.1988.10478560); the ETH Zurich `etas` package
  ([Mizrahi, Nandan and Wiemer 2021](https://doi.org/10.1785/0220200231)). Completeness after large quakes follows
  [Page et al. (2016)](https://doi.org/10.1785/0120160073).
- **RECAST** ([Dascher-Cousineau et al. 2023](https://doi.org/10.1029/2023gl103909)): official code from
  github.com/keliankaz/recast, under the UC Santa Cruz noncommercial license. It is not included here; clone it
  separately.
- **FERN** ([Zlydenko et al. 2023](https://doi.org/10.1038/s41598-023-38033-9)): the official notebook from
  google-research/google-research, under Apache-2.0. It is not included here; clone it separately.
- **Adaptive smoothing:** [Helmstetter et al. (2007)](https://doi.org/10.1785/gssrl.78.1.78).

Each keeps its own license.

## License

The code in this repository is under the MIT license (see `LICENSE`). Third-party data and code keep their own
licenses.
