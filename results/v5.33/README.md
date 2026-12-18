# V5.33 · Delayed small-event ETAS in two more regions

[Protocol freeze](https://github.com/Player-i/earthquake-forecasting/commit/d52633e512b554d734e61d60eed841cc5bd214b3) · [New Zealand](nz_summary.csv) · [China](china_summary.csv) · [California threshold test](../v5.34/README.md)

Both archived local learners beat their delayed ETAS controls on the
registered comparison. The benefit of adding smaller parents to ETAS
itself was considerably larger in southwest China.

| Study | Targets | Learner / delayed ETAS (paired 95%) | Second stream | Delayed / large-only ETAS |
|---|---:|---:|---:|---:|
| GeoNet M4+, 2016–25 | 2,414 | 1.588 (1.439–1.703) | 1.621 | 1.073 |
| CENC M3+, 2013–23 | 5,627 | 1.917 (1.745–2.103) | 1.957 | 1.564 |

The estimated gains were +1,116.76 and +3,662.76 natural log units in
total. Each ratio exponentiates the summed paired difference in full
space-time log likelihood divided by the target count. Both lower
bounds exceeded one, and the second numerical integrations gave the
same direction. The original California ensemble was evaluated separately
in [V5.34](../v5.34/README.md). This experiment tests a comparison
method across region-specific learners. It does not show that one set
of trained weights generalizes worldwide.

## Information and scoring

- In [New Zealand](nz_blocks.csv), a 50/50 tree and neural combination
  used GeoNet M2+ sources with a one-day delay below raw M4. It includes
  local depth features. A regional M4 kernel and the V5.27 small-event
  kernel define the ETAS alternative. Prior history starts in 2000.
  Both local fits use 2005–15. M4+ events enter the base immediately
  after origin. Some additional learner features use a one-second guard.
- In [southwest China](china_blocks.csv), a boosted tree used M1+
  history with the same one-day delay and small numerical guard below
  raw 2.95. The joined M3 catalog sets the targets. The M3 kernel was
  refitted using 1986–2012 after 1971–85 history. Applying its slopes
  to the smaller parents avoids importing California data through 2013.
  The cumulative count adjustment uses only completed blocks for each
  model. Removing it from delayed ETAS raised the learner ratio to
  2.234×, so the stronger updated control is important.
- Each fitted ETAS variant calibrates nonnegative component amplitudes
  on local pre-assessment targets and charges the full regional intensity
  over every block. The ablation recalibrates without small triggers.
  Eligibility uses strictly earlier reports and kernel age starts at
  origin. Models use the same catalogs and cutoffs, with different
  transformations and kernel constraints. These controls are not a
  search over all possible ETAS specifications.
- Scoring integrates over 0.001° clipped cells for GeoNet and 0.01°
  cells for CENC. CENC uses radial integration for co-located parents.
  The two numerical rules differed by less than 0.0005 nats per target
  on the assessment panels. The unscaled regional likelihood reproduced
  every archived block within 0.000001 nats. The summary tables also
  include the six-block sensitivity alongside the two-block intervals.
  All paired intervals use 10,000 circular resamples with seed 527.

These are revised records under simulated delays. Neither exact release
times nor independent new panels have been established. The intervals
condition on fitted models and sampled integrals. They omit selection
uncertainty and historical revisions. The China and New Zealand models
use separate training recipes. No operational USGS comparison follows.

## Reproduction

The first command needs only NumPy and pandas. It checks 30 comparison
rows, including interval endpoints in V5.33 and V5.34, with a separate
calculation from the committed block totals. It cannot authenticate
the original predictions by itself.

~~~bash
python -m forecast_v533.audit
~~~

The following rebuilds the CENC ETAS arms from public data, comparing
to the learner columns committed in the block ledger. Use the V5.27
environment with GCC, OpenMP, Shapely 2.1+ and the repository dependencies.

~~~bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=6
src=$(mktemp -d)
python -m forecast_v533.download "$src"
python -m forecast_v533.run china --source "$src"
~~~

With the private December 12 Earthquake10x archive extracted outside
the checkout, set archive to its root. These steps authenticate the
archived learner inputs and recompute their block scores from the
saved log rewards and integrated corrections. The GeoNet replay
requires the pinned extract and pre-assessment fit in that archive.
No model weights or raw event catalogs are part of this commit.

~~~bash
python -m forecast_v533.audit --archive "$archive"
python -m forecast_v533.run nz "$archive"
python -m forecast_v533.run china "$archive" --source "$src"
python -m pytest -q forecast_v527 forecast_v533 forecast_v534
~~~

Data credits include [GeoNet Aotearoa New Zealand Earthquake Catalogue](https://doi.org/10.21420/0S8P-TZ38),
© Earth Sciences New Zealand, [CC BY 3.0 NZ](https://creativecommons.org/licenses/by/3.0/nz/),
and China Earthquake Networks Center via [Weixi Tian](https://doi.org/10.5281/zenodo.16745818),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The downloader
uses the [author's pinned mirror](https://github.com/Weixi-tian/EarthquakeNPP-China-public/tree/508aa2d576f59e10bf0caf140ee50aac289368a3)
and checks the original release hashes.
