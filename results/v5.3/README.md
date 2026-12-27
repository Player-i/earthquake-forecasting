# V5.3 • Can background shaking hide a smaller earthquake?

**Yes, for the weak signals and detectors tested here.** On four held-out
California sequences, PhaseNet recovered 543 of 768 probes in matched recordings
one week earlier and 0 of 768 when the same signals were added 10–60 seconds
after a larger earthquake. At 10–20 minutes recovery was 284/384 in the
comparison and 113/384 after the earthquake. A conventional trigger showed a
similar deficit.

**What to use next.** For estimating whether a signal will be detected, include
recent waveform noise alongside elapsed time. On the held-out post-event windows
this reduced PhaseNet recovery log loss from 0.2216 to 0.0833. It improved all four
test cases. We have not measured any change in earthquake forecast skill. The
[V5.2 results](../v5.2/README.md) and V3 reference remain unchanged.

![PhaseNet recovery by time interval](recovery.svg)

## Paired recovery

Each entry is the fraction of probes with **two or more new station matches**.
The denominator is 384 per column per interval, from four sequences, 16 timing
draws each and six signal levels. These trials share signals and overlapping
windows. The independent evidence is limited to four held-out cases. The seven-day
comparison can contain unrelated earthquakes.

| Time from large event | PhaseNet one week earlier | PhaseNet after | STA/LTA one week earlier | STA/LTA after |
|---|---:|---:|---:|---:|
| 10–30 s | 265/384 | 0/384 | 242/384 | 0/384 |
| 30–60 s | 278/384 | 0/384 | 261/384 | 0/384 |
| 1–3 min | 264/384 | 22/384 | 247/384 | 25/384 |
| 3–10 min | 281/384 | 93/384 | 249/384 | 101/384 |
| 10–20 min | 284/384 | 113/384 | 241/384 | 108/384 |

The gap varied substantially. At 10–20 minutes PhaseNet recovered 0/96
in Ridgecrest, 13/96 in Lamont, 42/96 in Malibu and 58/96 in South El Monte.
In South El Monte the matched count was already 59/96. Leaving out one test
sequence at a time, the pooled deficit ranged from 66.3 to 75.7 percentage
points early and 30.9 to 59.0 points late. These are sensitivity ranges.
The sample cannot establish a universal recovery time.

See the [sequence comparisons](summary.csv), [breakdown by strength](curves.csv)
and [probe quality](quality.csv). The sham column repeats the same untouched
window for all six levels. Count it once per timing draw. In the 128 early
post-event sham windows, PhaseNet had one coincidental two-station match
and STA/LTA had two. Crediting any raw match would have produced 6 and 12
apparent successes respectively.

## Predicting detection

We fitted separate logistic models for each detector on four earlier sequences.
All models include the injected strength. Noise is the median across three
stations of the ratio between the preceding five seconds of filtered vertical
RMS and a station reference measured before the week-earlier comparison.
The filter is causal. No sample from the artificial earthquake enters the
noise feature. The network picker itself runs offline on the whole window.

| Features | PhaseNet log loss | PhaseNet Brier | STA/LTA log loss | STA/LTA Brier |
|---|---:|---:|---:|---:|
| Strength | 0.5740 | 0.1976 | 0.5014 | 0.1739 |
| Strength and elapsed-time bin | 0.2617 | 0.0812 | 0.2303 | 0.0682 |
| Strength and prior noise | 0.2041 | 0.0632 | 0.1480 | 0.0413 |
| Strength, elapsed time and prior noise | 0.1890 | 0.0584 | 0.1464 | 0.0411 |

Lower is better. The table includes both backgrounds, 3,840 injection trials per
detector. The protocol's main comparison is the third row against the first.
On post-event windows alone, adding noise to the time model cut log loss by
62.4% for PhaseNet. It also changed the predicted average probability from
12.0% to 12.6% against 11.9% observed. The score improvement reflects finer
discrimination within the windows. Average calibration can still improve.
See [all scores](scores.csv) and [fitted coefficients](calibration.json).

## Controls added after the primary results

Because the early estimates were zero, we repeated the four test sequences at
0.01, 0.1 and 1 times the original template amplitudes. At full amplitude both
detectors recovered 128/128 on week-earlier recordings. PhaseNet recovered
3/128 and STA/LTA 24/128 in the early post-event windows. Stronger arrivals
can get through. No physical magnitude threshold follows from this test.

We also substituted a piece of each template recording starting 15 seconds
earlier, with no intended arrival. At the factor used for the highest primary
strength this yielded **zero** new two-station matches for either detector across
640 test windows. At full native amplitude the noise-only clips did create
matches, including 15/128 early comparison windows for PhaseNet and 19/128
for STA/LTA. The strong-signal check is sensitive to the background transferred
with a recorded template. See the [separate diagnostic](diagnostics/amplitude.csv).

## Panel and method

The [protocol and input hashes](https://github.com/Player-i/earthquake-forecasting/commit/3aca2b986233e201988ad8ae876c4e8affd7f29c)
and [implementation](https://github.com/Player-i/earthquake-forecasting/commit/04f4565074cf2201a1d3c3a5268f042aa2b4e0fa)
were committed before the primary run. The panel was selected for data availability,
signal quality and geographic variety. A candidate Ojai sequence lacked a suitable
complete three-station set. Malibu replaced it before the protocol was frozen.

| Split | Sequence | Anchor | Probe | CI stations |
|---|---|---|---|---|
| Calibration | Anza | ci15296281 | ci11273498 | DNR, PMD, TOR |
| Calibration | La Habra | ci15481673 | ci37281712 | BRE, SRN, PSR |
| Calibration | Borrego Springs | ci37374687 | ci37384655 | SLH, MTG, LKH |
| Calibration | Cabazon | ci38167848 | ci37976120 | MSC, SLR, DEV |
| Test | Ridgecrest | ci38457511 | ci38905359 | TOW2, SRT, WRC2 |
| Test | South El Monte | ci38695658 | ci39597271 | WTT2, USC, JPLS |
| Test | Lamont | ci40865184 | ci40809680 | CVW, MPI, TEJ |
| Test | Malibu | ci40731623 | ci40734823 | CHK, WSS, BLC |

* We used three complete 100 Hz components per station in raw counts and
  reference P picks from SCEDC. The [panel](../../forecast_v53/inputs.json)
  records origins, station locations, picks and hashes of decoded data. Probe
  events were selected from nearby M2.5–3.8 events within a year, excluding
  the immediate anchor and comparison windows. The probes span M2.90–3.76.
  Some occurred after the anchor. They supply test signals only.
* We taper each signal from 0.6 s before its reference P arrival to 11.4 s
  after it, retaining travel-time differences. We divide the RMS amplitude of the first second of
  the filtered vertical P wave by the median one-second RMS in a disjoint 120 s
  interval at the corresponding station. One common factor scales the median
  ratio across stations to 0.5, 1, 2, 4, 8 or 16. This preserves the relative
  amplitudes of each multistation probe. It does not simulate source scaling,
  sensor clipping, sub-sample propagation changes or instrument nonlinearities.
* We test separate fresh 30.01 s windows. PhaseNet uses the INSTANCE v2 weights,
  their default P threshold, peaks at least 0.5 s apart and 2.5 s edge exclusion.
  The second detector uses the ObsPy recursive short-term to long-term energy
  ratio on a 2–18 Hz vertical trace. Neither gets the truth at pick time.
  After picking we require a candidate within 0.5 s of the shifted P arrival
  and no corresponding candidate in the untouched copy at that station.
* These pickers and the two-of-three rule are experimental substitutes. The
  original network association, analyst review, live latencies and changing
  catalogs are outside the experiment. We cannot infer what percentage of
  real aftershocks the catalog missed. The time spans and scale grid were
  deliberately balanced, so the aggregate rates also depend on this design.

## Reproduce

Use a separate Python 3.12 environment from the repository root. Raw recordings
and weights stay outside version control. The download checks all 72 records
and both model files. Use a new output directory.

```bash
python3.12 -m venv /tmp/quake-v53
source /tmp/quake-v53/bin/activate
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r forecast_v53/requirements.txt
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
base=$(mktemp -d)
python -m forecast_v53.archive --data "$base/data"
python -m forecast_v53.run --data "$base/data" --output "$base/result"
python -m tools.check_v53_amplitude --data "$base/data" --output "$base/amplitude.csv"
python -m pytest -q forecast_v53
```

The final command recomputes the published results from the committed ledgers
without external downloads. The eight event CSVs encode station matches in the
order listed above, with bits 1, 2, 4. Field 0 is the sham and fields 1–6 are
increasing strength. Each pair of rows shares an origin delay and window start.
The [manifest](manifest.json) records the package versions, implementation
and 13 primary output hashes. Repeating the full run with two CPU threads in
place of four reproduced every primary output hash. Machine differences can
affect results near a picking threshold.

## Data and references

- [Southern California Earthquake Data Center (2013), Caltech](https://doi.org/10.7909/C3WD3xH1)
  and [Southern California Seismic Network, California Institute of Technology (1926)](https://doi.org/10.7914/SN/CI).
  We used the [FDSN archive](https://service.scedc.caltech.edu/) for records and
  phase picks and [USGS ComCat](https://earthquake.usgs.gov/fdsnws/event/1/) for event metadata.
- [Dark Energy Survey synthetic-source injection](https://arxiv.org/abs/2501.05683)
  inspired the paired controls. [Hainzl (2016)](https://doi.org/10.1002/2016JB013319)
  describes rate-dependent catalog incompleteness.
- [PhaseNet](https://doi.org/10.1093/gji/ggy423),
  [SeisBench](https://doi.org/10.1785/0220210324),
  [picker evaluation and weights](https://doi.org/10.1029/2021JB023499),
  [INSTANCE](https://doi.org/10.5194/essd-13-5509-2021)
  and [ObsPy](https://doi.org/10.1080/02724634.2016.1160251).
