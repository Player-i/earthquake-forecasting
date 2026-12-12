# How far catalog data can beat ETAS (forecast v3, step 1)

## The cap

Using everything the earthquake catalog contains, the most a model added on top of strong ETAS, on years
it had never seen, was **1.19x per M6+ quake** (1-hour reporting delay, 57 subduction zones, 2005-2019,
1,396 M6+ quakes). A 5x gain needs ln 5 = 1.61 nats per quake; the catalog delivered 0.18. The gap,
about 1.43 nats or a further 4.2x per quake, has to come from information the catalog does not hold.

Models fitted with hindsight look far better, and that is the trap to avoid: the large model "beat" ETAS
by 6.3x per quake on the years it was fitted on, but only 1.05x on years it had not seen. Bigger models
memorise the quakes they were shown; that is not forecasting skill.

| Model | Held-out years | Years it was fitted on |
|---|---|---|
| Constant only (rescales ETAS's M6+ total) | 1.02x | 1.02x |
| Tiny (100 trees, 7 leaves) | 1.16x | 1.21x |
| Small (200 trees, 15 leaves) | **1.19x** | 1.43x |
| Medium (400 trees, 31 leaves) | 1.17x | 2.13x |
| Large (800 trees, 63 leaves) | 1.05x | 6.27x |

![Catalog cap over strong ETAS](etas_ceiling.png)

Figure 1. (a) Gain per M6+ quake over strong ETAS (1-hour delay, 2005-2019, 1,396 quakes) on held-out
years and on the years each model was fitted on, by model size; the dashed line is the 5x target. (b)
Held-out gain when the small model sees one group of features at a time (plus the zone).

## Where the held-out gain comes from

Almost all of it is short-term and local. Given one group of features at a time (plus the zone), the small
model reached 1.10x with the quakes of the last hours to days near the forecast point, 1.09x with ETAS's
own rate and background share, 1.00x with the long-term local history (years of counts, mean magnitude,
moment release) and 0.98x with worldwide M6+ activity. Together they give the 1.19x. So the catalog's extra
information is about the next few hours after quakes ETAS already knows about, not about where or when a
large quake starts out of quiet.

The constant alone is worth 1.02x because a forecast that waits an hour for each quake to be reported
misses the aftershocks of that first hour, which then trigger aftershocks of their own: observed M4.7+
counts ran 4% to 25% above ETAS's 1-hour-delay expectation in every year from 2005 to 2019. Features
about the last few hours near the forecast point let the correction put that missing rate back where it
belongs, which is why the small model gains more than the constant.

## How it was measured

- **Baseline:** the study's strong ETAS per zone (fitted on 2000-2019), rates from every quake reported at
  least one hour before the moment forecast.
- **Correction:** G = exp(f) multiplies ETAS's rate; f is boosted trees on 46 catalog features at each place
  and moment (counts, largest magnitudes and time since the last quake within 25 to 500 km over 1 day to
  10 years, distance to the latest quakes, local mean magnitude and depth, moment release, Slab2 depth,
  dip and distance to the trench, worldwide M6+ activity, ETAS's own rate and background share, zone).
  Every feature uses only quakes reported before the moment forecast.
- **Scoring:** the exact point-process score against ETAS: the sum over M6+ quakes of ln G, minus the
  change in expected M6+ count. The expected count is integrated with 150,000 control points drawn from
  ETAS's own intensity (4.8 per expected quake); the controls match ETAS's analytic expected counts year
  by year to within about 2%. f is fitted by telling M5+ quakes (16,520) from the controls with logistic
  loss, which gives the point-process fit when the controls follow the baseline intensity.
- **Held-out years:** five 3-year blocks (2005-07, 2008-10, 2011-13, 2014-16, 2017-19); each block is scored
  by a model fitted on the other four, with the constant also fitted on those four.
- **Optimism:** the held-out figure is the best of the sizes tried, so it is itself slightly optimistic.

## What this means

The plan goes on as approved: steps 3 to 8 build the best real model inside this cap and test it once on
1992-1999. A model that reaches 5x over ETAS would need a new kind of data that tells where and when large
quakes start, not more catalog statistics.
