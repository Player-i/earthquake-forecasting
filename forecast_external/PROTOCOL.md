# External challenge 1 · freeze before running new comparisons

Base model and historical scores are fixed at
`6719e4dcc5dfdcb1d29569cd768fad35a8669687`. Do not select a model,
interval or calibration seed based on the new scores. Preserve failures.
All runs are retrospective. Past development includes the original seven
tasks, the 2020–25 SCEDC outcomes and separate 2026 release experiments.
A benchmark win can establish a ranking only within that benchmark.

## A. Temporal transfer with no refitting

Continue the frozen 2020–25 Southern California Earthquake Data Center
(SCEDC) history through 2026-12-01 00:00 UTC, exclusive. Use the 12 December
2026 snapshot from the existing confirmation manifest, SHA-256
`558866798e2ad77cc99b23cb2f45a6491977e72a8d4e8ca23c17642e3004db1c`.
Apply the identical local-earthquake, raw M2 floor, rounding to tenths,
footprint, millisecond time and reporting-cell rules. Revised reports enter
at origin time. No claim of real-time availability.

Score January 1 through November 30 at M2.0, M2.5 and M3.0. Also report
November alone, a previously unscored target month to our knowledge. The
snapshot existed before this exercise. Earlier release studies covered
parts of January through October. Keep this separate from prospective testing.

Continue each scale with its own accumulated counts and exposure, including
the final two days of 2025 as a closed block. Use two independent controls
per expected event, rounded with a minimum of one, starting at seeds
5173 and 6173 for that block then incrementing by one. Use consecutive
30-day periods from January 1, close the partial October 28–31 period
at November 1 and score all November together. Assessment integration
uses five controls per expected event and seed 104. Keep the secondary
calibration stream as sensitivity only. Include all six original ETAS
competitors with matched history. No threshold or month is dropped for a
loss. Report the best whole-period rival for each threshold and the median
of three paired gains. Show event counts. November alone has too little
time coverage for a meaningful block interval.

## B. Independent neural architecture on a common catalog

Target the SCEDC M3.0 panel first. Use the official Deep-STPP implementation
and SCEDC configuration from ss15859/AutoSTPP at
`25aec04f9f9ce38c852a310970a7181e09701462`. Adapt the driver for CPU and
the observation model for common cells. Seed 1553, 20-event history, Adam
0.0003, batch 128, 100 epochs, StepLR every 50 epochs with factor 0.2 and
gradient clipping at 1. Use training ranges only for spatial coordinates
and inter-event gaps. Choose the minimum validation negative log likelihood.
Train in 1985–2004, validate in 2005–13, use 2014–19 as history, then score
2020–25. V5.10 uses pre-2014 fitted learners and had access to prior
development results. Disclose training or scoring deviations. This compares
an adapted architecture, not the original paper's score.

Use past reports only. Integrate the diagonal Gaussian mixture over the
same clipped reporting cells and regional polygon. Split the time integral
at report times and block edges, including both window boundaries. Compare
with and without the same completed-block update using its own exposure.
If technically possible continue into panel A without retuning. Include
the existing six ETAS alternatives when ranking. Rank by full log
likelihood on the common observations. For the six-year panel report
2,000 paired calendar block draws at 30 and 180 days, seed 1.

## C. Authors' published ST-NKF files

Separately replay the archived neural event catalog from
zhancx-edu/NeuralKernelFunction at
`febc15aefc316cf128ea217bbd60321c88fbaab1`. Begin with SCEDC M3.0 and
extend to M2.5 and M2.0 where the data permit. Check dates, coordinates,
event alignment and score identities before use. Use the authors' raw
thresholds, archived coordinates, histories and inter-event integration
window from the last validation event to the last test event. Fit the
V5.10 recipe on pre-2014 inputs from that catalog. Score a density per
day and projected square kilometre using the regional ETAS point rate,
the V5 multiplier at the reporting cell, the area Jacobian and the
regional integral. The V5 multiplier updates every completed 30 days,
using independent controls as before. Use assessment seed 104 and both
calibration streams. Compare the full archived joint scores. Disclose
any unmatched projection, jitter, history, endpoint or boundary convention.
The authors integrate triggering over the plane. A regional V5 score is
a sensitivity comparison only unless those boundary rules are matched.
Do not combine this track with the later cell-based results.

## Interpretation

For two models A and B report exp((LL_A − LL_B)/N). Use the best fixed
rival over the whole period, never a different rival per earthquake.
Use same-calendar resampling for overlapping cutoffs. All intervals are
descriptive and conditional on these catalogs, model choices and fits.
Prospective evidence requires frozen predictions issued before outcomes
and independently verifiable timestamps. Daily CSEP forecasts with no
within-day updates are a different target.
