# fastprecursor

Tools for testing the GPS earthquake-precursor claim of Bletery & Nocquet (2023, *Science*):

1. **A new detector, the projected matched filter (PMF)** (`fastprecursor/pmf.py`), with a
   robust way of combining earthquakes (`realdata/robust.py`). It cannot be fooled by
   network-wide (common-mode) GPS noise. On the paper's 90 earthquakes it detects
   precursors planted in the real records with 3.9x less moment than the paper's method
   and 2.1x less than the critics' far-field filter; adding the 2024 Noto earthquake makes
   it 5.9x and 3.1x. Its full significance test runs 112x faster than the paper's method in
   NumPy.
2. **A fast, exact engine for the paper's own method** (`fastprecursor/core.py`), for the
   replication itself.
3. **The real-data run** (`realdata/`): the paper's method, the critics' filter and PMF
   on the paper's 90 earthquakes.

## Real data: the paper's 90 earthquakes

Data: the NGL IGS14 5-minute archive the paper used (2,323 station-years for its 3,026
station records), and the paper's own station lists and Green's functions (Zenodo
8064086).

**Reproduction.** The gridded windows match the paper's extracted windows to float32
rounding for 88 of 90 earthquakes (NGL has since changed a few stations of the 2005-08-16
Miyagi and 2015-09-16 Illapel earthquakes, by up to 29 mm). On the current files the
paper's statistics come out at r = 1.82, SNR = 3.86 and 23 rising points (paper: 1.82,
3.85, 23).

**Null test.** Both methods use the paper's scheme: 4 random windows a day through each
earthquake's year, away from the earthquake, kept only if 75% of its stations are
complete and there is no foreshock-like step; a null sample picks one window per
earthquake. 200,000 null samples. (In the paper's `make_test_1.py`, rows of stations
missing from a null window are not reset, so data from an earlier window enters those
stacks; here they are excluded.)

| | Paper's method | Critics' filter | PMF, tuned | PMF, robust | PMF, robust + Noto 2024 |
|---|---|---|---|---|---|
| p-value on the real earthquakes | 0.0005 (its criterion; paper: 0.0003), 0.006 (SNR) | 0.30 (SNR) | 0.69 | 0.71 | 0.52 |
| Precursor detected in 50% of windows at 0.1% false alarms, planted in real records | Mw 6.57 | Mw 6.38 | Mw 6.36 | Mw 6.17 | **Mw 6.05** |
| Same, in 90% of windows | Mw 6.69 | Mw 6.51 | Mw 6.43 | Mw 6.29 | **Mw 6.14** |
| False alarms from 3 mm of planted network-wide motion (target 0.1%) | 2.1% (SNR), 3.0% (its criterion) | 0.15% | 0.06% | unaffected (exactly blind) | unaffected (exactly blind) |
| Detects a precursor of the size the paper's stack implies (p < 0.05) | 58% | 90% | 99% | 99.7% | **100%** |
| Earthquakes used | 90 | 59 | 68 | 68 | 69 |

Paper's method and critics' filter scored with SNR, their stronger statistic. PMF, tuned:
common mode fitted jointly with the slip, no multipath filter, stations weighted by their
typical scatter over 24 h. Robust: each earthquake's score standardized by its own null
windows and clipped (Huber, c = 2) before combining. Robust + Noto: the 2024 Mw 7.5 Noto
earthquake added, earthquakes combined by rank-Gaussianized scores (better when one
earthquake dominates). Earlier PMF versions are in the 8-variant table below. False-alarm
rates near 0.1% differ only by sampling.

Network-wide noise in the real 5-minute positions: about 2.5 to 2.9 mm (median per 48 h
window).

**Against the critics' filter** (`realdata/realcme.py`). Bradley & Hubbard (2023,
github.com/kyleedwardbradley/precursordenoise) subtract the average of all stations more
than 200 km from the epicenter from every station, then run the paper's stack. Reproduced
here: the same far-field sets (Tohoku 294 of 355, El Mayor-Cucapah 180 of 236), Tohoku's
last-2-hour rise 90% smaller, and the global stack falling in the last 2 hours, as their
post reports. Their script drops every earthquake with fewer than 3 far stations (31, not
the 22 one-station earthquakes their post describes; both versions were run and agree
within 0.01 Mw). On a precursor at the hypocenter the filter keeps 98% of the signal,
which answers the authors' objection that it removes real signal: had the precursor the
paper's stack implies been real, the filtered stack would have flagged it at p < 0.05 90%
of the time, and a result as low as the one observed would occur 1% of the time.

**Which parts help on real data** (`realdata/realfar.py`). All 8 combinations of three
choices, on the same null and planted samples (precursor size detected in 50% of windows):

| Common mode | Multipath filter | Station weights | Mw at 50% | Earthquakes used |
|---|---|---|---|---|
| joint fit | previous 5 days | 5-minute jitter (first version) | 6.47 | 55 |
| far-field reference | previous 5 days | 5-minute jitter | 6.47 | 43 |
| joint fit | previous 5 days | daily scatter | 6.42 | 55 |
| far-field reference | previous 5 days | daily scatter | 6.42 | 43 |
| joint fit | none | 5-minute jitter | 6.41 | 68 |
| far-field reference | none | 5-minute jitter | 6.42 | 59 |
| **joint fit** | **none** | **daily scatter (tuned)** | **6.36** | **68** |
| far-field reference | none | daily scatter | 6.38 | 59 |

The far-field reference (`nuisance="far"`: subtract the inverse-variance mean of the
stations more than 200 km away) is not what makes the critics' filter strong. Inside PMF
it is slightly worse than the joint fit in every pairing, as expected: under the station
noise model the joint fit is the minimum-variance estimate. The losses were two choices
made on synthetic data. The multipath filter, in its strict mode, copies every data gap
5 days forward, so 13 earthquakes and many stations drop out; on these data it costs
about 0.05 Mw. Weights from 5-minute differences measure the wrong noise for an
hours-long signal; each station's typical scatter over 24 h, the weighting the paper and
the critics use, gains about 0.05 Mw. The tuned detector beats the critics' filter on
three independent sets of null and trial samples, by 0.010 to 0.017 Mw at 50% detection
(1.04 to 1.06x in moment) and 0.08 Mw at 90% (1.3x): its detection curve is steeper. The
settings were chosen by planted-signal sensitivity only, never by the real-earthquake
result (`realdata/realrecheck.py`).

**Pushing further: what limits sensitivity** (`realdata/headroom.py`, `robust.py`,
`realtemp.py`, `newdata.py`, `noto.py`).

1. *Ceiling of any linear detector on these data* (fitted on the first half of each
   earthquake's year, scored on the second, for the earthquakes carrying 98% of the
   information). After the uniform common mode is removed, the noise is essentially
   independent between stations (median correlation -0.04 to 0.09 even within 30 km), so
   learned spatial noise patterns (EOFs) and full-covariance weights gain 1.0 to 1.13x in
   information on held-out data. A better temporal noise model gains up to 1.3x in theory,
   but AR(1) to AR(48) per earthquake and a fixed tau = 1.3 h gave nothing in the
   planted-signal test.
2. *The hidden loss: heavy tails.* The null distribution is not Gaussian: its 0.1%
   threshold sits at 4.3 sigma instead of 3.1, and half of the most extreme null windows
   come from one earthquake (Kaikoura, excess kurtosis 9.6). Standardizing each
   earthquake's score by its own null and clipping it (Huber, c = 2) before combining
   brings the threshold to 3.3 and the precursor needed to Mw 6.17: 2.0x less moment, on
   three independent sets of null and trial samples (Mw 6.164 to 6.169). The optimum is
   flat (c = 1.5 to 2.5) and the combination stays exactly blind to network-wide motion.
3. *More data.* With the same point-source model, the 2021-2026 M7+ shallow earthquakes
   would carry 12.5x the information of the paper's 90 if every NGL station within 500 km
   had 5-minute data. In practice: the Elbistan earthquake's window contains the Mw 7.8
   Pazarcik mainshock 9 hours earlier; Acapulco, Hualien and most Turkish near-field
   stations have no NGL 5-minute archive. Noto 2024 is the exception: 28 stations, the
   nearest (J253) 4.6 km from the epicenter carrying 96% of its information, 3.2x the
   information of all 90 earthquakes with its measured noise. Processed like the others
   (it gets 702 clean null windows), it brings the stack to Mw 6.05 at 50% detection
   (2.9x less moment than the tuned PMF; two sample sets, Mw 6.053 and 6.056). Near-field
   NGL stations missing from the paper's lists were mostly installed after their
   earthquakes (El Mayor-Cucapah, Nepal, Haiti); those that recorded the 48 hours before
   add 18% more information (about 1.09x).
4. *Noto alone.* Its real window is ordinary (34th to 76th percentile of its own null
   windows across tau). The precursor the paper's stack implies would appear there at
   about 7.7 sigma. On its own it detects a precursor of Mw 6.0 (3 sigma), better than the
   tiltmeter bound for Tohoku (Hirose et al. 2024, Mw 6.4).

So about 3x is what the existing 5-minute data allow over the tuned PMF. A further 10x in
moment needs about 100x more information: many more earthquakes with stations within a
few km (each Noto-like event adds about 3x the current total), or quieter instruments at
hour timescales (borehole tilt and strain), not a better algorithm.

**What it means.** Fitting the paper's real stack with exp(t / 1.3 h) implies a precursor
equivalent to Mw 6.3 on every earthquake. If one that size were real, the tuned PMF would
reach p < 0.05 in 99% of cases. It finds p = 0.69; a value that low would occur 0.01% of
the time if the precursor were real (first version: 0.2%; critics' filter: 1%). PMF
cannot use the 22 earthquakes with a single station, where network-wide noise and slip
cannot be told apart (the first version lost 13 more to its multipath filter). On the 55
earthquakes the first version used, the paper's method still finds its signal (SNR 2.74,
p = 0.03), so the signal is not confined to the unusable ones. Without the common-mode
term (first version, multipath and matched filter only) PMF gives Z = 1.5, p = 0.11.

**Limits.** The test uses the paper's hypothesis: exponential acceleration (tau = 1.3 h)
on the paper's slip pattern. "If real" assumes the size the paper's own stack implies; a
smaller true precursor would be less constrained. Only uniform network-wide motion was
planted; motion that varies across a network is removed by neither the joint fit nor the
far-field reference. The tuned settings and the robust combination were chosen on these
90 earthquakes by planted-signal sensitivity; newer earthquakes (2021 on) would make a
blind test. The null windows skip 2 days before to 90 days after each earthquake by
day of year, which wraps wrongly for an earthquake in the first 2 days of January: for
2011-01-02 the 90 days after it stay in its null (all methods alike). `noto.py` computes
the exclusion on dates. Steps of M6+ quakes (USGS catalog) are
removed in all PMF runs. The residual real noise is colored (AR(1) = 0.45 for the tuned
detector), unlike the synthetic model, which is why the real gain over the paper's method
is 2x rather than up to 5x. Three station-years are missing from the IGS14 archive (one
taken from IGS20, two filled with the paper's own windows for the real earthquake only).

Run (paths at the top of `realdata/realpipe.py`): `python -I realdata/realpipe.py parse`,
then `events`, then `pmf`, then `python -I realdata/realanalyze.py` and
`realanalyze2.py`, then `python -I realdata/realcme.py build` and `analyze`, then
`python -I realdata/realfar.py build` and `analyze`, then `realrecheck.py`, then
`headroom.py`, `robust.py`, `realtemp.py build`, `newdata.py potential` and `available`,
and `noto.py build` (needs the 56 Noto archives, 194 MB: the stations in
`results/noto_stations.txt`, 2023 and 2024). About 45 minutes plus the 8.6 GB download (`station_years.txt`
lists the archives; URLs follow `make_station_list.py` in the paper's record, under
`gps_timeseries/IGS14/kenv/`).

## 1. The new detector: projected matched filter (PMF)

Same question as the paper: in the hours before large quakes, do GPS stations move the
way slow slip at the hypocenter would push them? The answer is computed differently.

**What changes**

1. **Blind to network-wide noise by construction.** Satellite orbit, clock and atmosphere
   errors move a whole regional network together. That common-mode noise is the critics'
   explanation for the paper's signal. PMF fits it as a nuisance term in a generalized
   least-squares estimate, so any uniform network motion (or, with `nuisance="gradient"`,
   motion that varies linearly across the network) has exactly zero effect, while the
   part of the expected slip pattern that is not uniform is kept. For uniform common
   mode this amounts to matching each station against its template minus the network's
   weighted-mean template. The share of sensitivity kept is reported per event
   (`kept_share_full`; 66% for the synthetic subduction thrusts, 88% for strike-slip).
   `nuisance="far"` instead measures the common mode on reference stations (`far`, e.g.
   more than 200 km away) and subtracts it, as the critics do; also exactly blind, but
   slightly less sensitive than the joint fit on the real data.
2. **Multipath removed.** GPS satellite geometry repeats every ~23 h 56 min, and so does
   multipath. Each station's position at the same geometry on the previous 5 days is
   subtracted. Only past data is used, so nothing after a quake can leak backward. It
   helps on the synthetic data, which has strong multipath, but costs sensitivity on the
   real NGL 5-minute data; use `sidereal_days=0` there.
3. **Optimal weighting.** Stations and events are combined by inverse variance.
4. **A detector shaped like the hypothesis.** A matched filter for exponential
   acceleration over time constants from 15 min to 6 h, with noise prewhitening fitted to
   the data, replaces the moving-average ratio r.
5. **Calibrated p-values from millions of null windows**, with the search over time
   constants included in the null.

Switch off the common-mode term, the multipath filter and the prewhitening, and the PMF
numerator is exactly the paper's stack (tested).

**Accuracy (realistic synthetic data).** 60 quakes, 2,000 station series, 60 days; white,
station, common-mode and multipath noise; data gaps; Okada point-source templates on
one-sided subduction networks. Both methods use the same windows, and each threshold is
set from that method's own null distribution, so both run at a 0.1% false-alarm rate.

| Common-mode noise in the data | Paper's method (better of r and SNR) | PMF | PMF needs |
|---|---|---|---|
| none | 0.44 mm | 0.54 mm | 1.2x more signal |
| 1 mm | 1.07 mm | 0.54 mm | **2.0x less signal** |
| 3 mm | 2.98 mm | 0.55 mm | **5.4x less signal** |

Values are the precursor size (motion at the closest station at the last epoch before the
quake) detected in 50% of windows. A network-wide artifact of 1 mm with the same time
shape as a precursor is flagged by the paper's method in 2.6% of windows (3 mm background
noise), 48% (1 mm) and nearly 100% (none). PMF flags it in 0.08%, the target rate. See
`bench/compare.png`.

**Speed (paper scale: 90 quakes, 3,026 station series, 180 days, 2 CPU threads)**

| Significance test with 100,000 null windows | Time |
|---|---|
| Paper's method, straightforward loop | 82 min |
| Paper's method, vectorized NumPy | 25 min |
| Paper's method, this package's fast engine | 11 s |
| **PMF, end to end** (filtering, fitting, tables, calibration, test) | **13 s**: 373x and 112x faster than the first two |

Each additional null window costs PMF 4.6 us against 14.8 ms for the paper's method in
NumPy (about 3,200x), so 10 million null windows take 46 s. The reason: everything
before the final maximum is linear, so each event's contribution to every possible
window's score is precomputed (O(1) per window end, by recursions for the exponential,
constant and linear parts of the templates). A random window is then one lookup per event.

**Limits**

- All results are on synthetic data with an assumed noise model. The accuracy gain depends
  on how much of the real 5-minute noise is common-mode. With none, PMF needs about 20%
  more signal than the paper's method, because removing the common mode also removes the
  uniform part of the expected pattern. Its protection against common-mode artifacts holds
  regardless.
- The multipath filter needs 5 clean previous days at each epoch (strict by default, which
  keeps the common-mode blindness exact), so stations with patchy records drop out more.
  On the real data this costs more than the filter gains.
- Synthetic templates come from an Okada point source. The real analysis should use the
  paper's Green's functions (PYACS) so the templates match.
- The matched filter targets the paper's hypothesis, exponential acceleration. A precursor
  with a different time shape would be detected less efficiently.
- For a pre-registered replication, fix the time constant in advance (the paper found
  1.3 h) or keep the grid; both are calibrated.

**Use**

```python
from fastprecursor.pmf import PMF
det = PMF(prob, g, s, xy=xy, nuisance="uniform",
          forbidden=[quake_epochs_near_event_e for e in range(n_events)])
det.calibrate()
res = det.test(real_ends[None, :], n_null=10_000_000)
print(res["Z"], res["tau_hours"], res["p"])
slip, se, _ = det.estimate(real_ends[None, :])    # slip estimate over the 48 h window
print(det.kept_share_full)                          # sensitivity kept, per event
```

`g` is the unit-slip template per station-event series, `s` the noise level, `xy` the
station position relative to the epicenter in km (needed for `nuisance="gradient"`).
For real NGL 5-minute data use `sidereal_days=0` and set `s` to each station's typical
scatter over 24 h (`rms_noise` in `realdata/realfar.py`).
`forbidden` lists, per event, the quakes that affect its stations: null windows never
contain one, end within 24 h before one, or reach back across one through the multipath
filter.

## 2. Fast engine for the paper's method

A fast, exact engine for the paper's stack,

    S(t) = sum_i sum_j  u_ij(t) . g_ij / s_ij^2

plus its statistics (1 h 50 min moving average, r, SNR, the "last 23 points rise" test)
and its 100,000 random-window significance test.

### Results (paper scale, synthetic data, 2 CPU threads)

90 events, 3,026 station series, 48 h windows at 5 min, 100,000 random windows,
11.9% of station windows excluded for gaps.

| Implementation | Per window | 100,000 windows | Fast engine is |
|---|---|---|---|
| Loop reference (one station at a time) | 89 ms | 148 min | **542x faster** |
| Vectorized NumPy (all stations of an event at once) | 21.5 ms | 36 min | **131x faster** |
| Fast engine | 0.077 ms | 8.7 s setup + 7.7 s = **16 s** | |

Both speedups include the one-time setup. Per window alone, the fast engine is about
1,150x faster than the loop and 280x faster than vectorized NumPy. Timings on this shared
machine vary between runs; an earlier run gave 617x and 222x. `bench/results.json` has
the numbers from the run in the table.

**Same numbers.** On identical windows the three implementations agree to a relative
difference of 5e-14. The number of included stations per window and every pass/fail
decision of the random test are identical. `tests/` checks this for all four
preprocessing modes, with heavy gaps, on both internal code paths.

**Reading data.** Loading one 48 h window by parsing three daily `.kenv` text files takes
about 4 ms; slicing it from the converted binary grid takes about 3 us (roughly 1,600x).
That matters only if a pipeline re-reads text for every window.

### Why it is fast

1. **Collapse stations first.** The stack is a weighted sum, so all stations of an event
   collapse into one projected series P_e(t) once. A window then costs one read per event
   (90) instead of one per station (3,026).
2. **Exact gap handling without per-window work.** A station whose window has a gap is
   excluded, as in the paper. The set of excluded stations changes only at gap edges, so
   the possible window ends split into segments with a fixed excluded set. For each such
   segment P_e minus those stations is stored once (0.3 GB here). Every window is then a
   single contiguous read. Events that exceed the memory budget fall back to subtracting
   excluded stations per window, with identical results.
3. **Preprocess after summing.** Removing the window start, mean or linear trend is linear,
   so doing it on the summed window equals doing it on every station.
4. **Compiled and parallel.** numba kernels, parallel over windows; statistics are
   computed in batches and stacks are not kept in memory.

### Not verified yet

Their scripts are on Zenodo (record 8064086), which this workspace could not reach, so
the speedup against *their* code is not measured. The stack formula is from the paper's
main text. These choices come from the main text or are assumptions; each is a parameter
to set to match their scripts:

- window preprocessing: `mode="mean"` (also `start`, `linear`, `none`)
- moving average: trailing, 22 epochs (so the last value uses only pre-quake data)
- r: last moving-average value / max over [-48 h, -2 h]; SNR uses the std over
  [-48 h, -1 h 50 min]
- random windows: drawn independently per event, never containing or within 24 h before
  an earthquake (`draw_random_ends`)
- pass criterion: r > 1.82 and the last 23 moving-average values rise

## Use on real data

```python
import datetime as dt, numpy as np
from fastprecursor.kenv import build_grid, utc_to_epoch
from fastprecursor.core import StackProblem, FastStacker, draw_random_ends, window_stats

U, meta = build_grid({"SITE": ["SITE.2021.kenv.zip", ...], ...},
                     start_utc=dt.datetime(2021, 1, 1), n_epochs=N, out_dir="grid")
# one row per station-event series:
#   station = row of U, event = event index, weight = g_ij / s_ij**2
#   (g_ij from the Green's functions, s_ij the station noise level)
prob = StackProblem(U=U, station=station, event=event, weight=weight)
fast = FastStacker(prob)
ends = np.array([utc_to_epoch(t, meta["t0_gps_sec_j2000"]) for t in origin_times_utc])
S, n = fast.stacks(ends[None, :], mode="mean")             # the real-event stack
print(window_stats(S))
rand = draw_random_ends(prob.n_epochs, 100_000, prob.n_events, prob.window,
                        np.random.default_rng(0), forbidden=all_quake_epochs)
res = fast.random_test(rand, mode="mean")
print("fraction passing:", res["passed"].mean())
```

The converter uses kenv columns 9-10 (east and north from the reference position).
Columns 12-14 are relative to each day's mean, which on the quake day includes
post-quake positions, so they would leak post-event information. Epoch times are GPS
time; `utc_to_epoch` applies the GPS-UTC leap-second offset (18 s since 2017) when
placing a window end from a UTC catalog time.

## Files

- `fastprecursor/pmf.py`: the new detector
- `fastprecursor/core.py`: the paper's method (problem definition, both engines,
  statistics, random windows)
- `fastprecursor/kenv.py`: NGL `.kenv` (plain, .gz, .zip) to memory-mapped grid
- `fastprecursor/greens.py`: Okada point-source displacements (synthetic templates)
- `fastprecursor/synthetic.py`: synthetic data (`make_realistic` for the comparisons)
  and a `.kenv` writer
- `tests/`: `python -m tests.test_pmf`, `python -m tests.test_equivalence`,
  `python -m tests.test_kenv`
- `bench/compare.py`: accuracy head-to-head (`--cmn-mm 0|1|3`; about 1 minute each);
  `bench/plot_compare.py` draws `bench/compare.png`
- `bench/speed_pmf.py`: paper-scale runtime of both methods (about 3 minutes, about
  5 GB of RAM)
- `bench/benchmark.py`: paper-scale runtime of the paper's method only
- `realdata/`: the real-data pipeline (`realpipe.py`), analyses (`realanalyze.py`,
  `realanalyze2.py`), the critics' filter (`realcme.py`), the 8-variant comparison and
  its recheck on fresh samples (`realfar.py`, `realrecheck.py`), the figure
  (`plot_real.py`) and all results (`realdata/results/`)

`tests/test_pmf.py` checks that the fast PMF equals a direct per-window least-squares
implementation (every nuisance and noise option, heavy gaps; the far-field reference
against a direct per-window version, with its variance equal to D), that it is exactly blind to
common-mode noise (and is not when the nuisance model is wrong, as a control), that it is
unbiased for injected slip, that it reduces exactly to the paper's stack, that injected
signals end to end match the analytic response used in `bench/compare.py`, and that null
windows are drawn uniformly from exactly the allowed window ends.

Requires Python 3.10+, numpy, numba, pandas, scipy, matplotlib (figure only).
