# Sumatra replication: pre-registration

Written 2026-12-11 before any comparison of the replication's GPS detections with earthquakes.

## Question

In 2010-2023, Sumatra GPS alarms were followed by about 3 times the M5.5+ rate that strong ETAS expects (18 quakes vs 5.8 expected; no random date shift of 1,000 did as well). That pattern was found after the pre-registered worldwide test, by looking at regions one by one, so it needs data the search never saw. Does it hold in Sumatra 2005-2009?

## Data

- NGL IGS20 daily positions (tenv3) of the stations around the Slab2 `sum` interface. Window 2005-01-01 to 2009-12-31 (MJD 53371 to 55196). No 2010+ GPS data enter.
- Earthquakes: the same zone catalogues and strong-ETAS fits as the main study (fits use 2000-2020, so 2005-2009 is inside the fitting window, as 2010-2019 was).

## Detector (frozen)

- `slowslip/detector.py` unchanged (sha256 b554002bd8cc098d7af9ad70e95a2b2638435355b6911c839e4eb77f6b3d15ff): same ramps, causal fit, clipping, z >= 5, 20-day / 300-km separation.
- Two settings change only because the window moves: the window start (`MJD0`) is set to 2005-01-01 at run time, and step dates are counted from the window start (the frozen `step_mask` counts from 2010-01-01; the replication uses a copy with the start as a parameter, nothing else changed).
- Stations: all NGL stations within 500 km of a Slab2 `sum` point that have data in the window, kept or dropped by `load_series`' own rules (3 years of valid days).
- Sources: `slab_sources` on the replication's station set, region `sum` only.

## Alarms and forecast (frozen)

- `slowslip/forecast_test.py` unchanged: 150-km disk, weeks starting within 28 days after the detection, a detection within 300 km of a running alarm extends it.
- Week grid: 2005-01-01 + 7k. Expected counts: strong ETAS weekly forecasts for the alarm disks and weeks, M5.5+.

## Test

- Primary set: detections not within 60 days after an M6+ within 300 km (the main study's after-slip filter). Primary here because 2005-2009 Sumatra was dominated by the aftermath of the 2004 M9.1, 2005 M8.6 and 2007 M8.4 quakes, when after-slip near big aftershock sequences could fake a link.
- Statistic: R = observed / expected M5.5+ quakes over all alarm cells.
- Null: 1,000 cyclic date shifts of the detections (offsets uniform in [60, ND - 60], seed 20261211); p = (1 + shifts with R at least the observed) / 1001.
- Success: R > 1 and p < 0.05.
- Secondary: all detections; number of distinct alarm-months with a quake against the shifts; M6+ targets.
