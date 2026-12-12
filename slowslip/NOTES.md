# Overnight slow-slip test: working notes

User (Dec 11, 2026, going to bed): "Yes, do this and continue working towards our goal."
Plan: step 1 = does GPS slow slip add forecast power beyond strong ETAS? (then step 2 if yes, step 3 if no)

## Done
- Downloaded 1,573 NGL stations (2.0 GB) -> .cache/global/tenv3 now 3,261 stations; index .cache/global/gps_stations_all.csv
- Slab2 (USGS) unpacked: .cache/global/slab2/x/Slab2Distribute_Mar2018/Slab2_TXT/*_slab2_{dep,str,dip}_*.xyz
- Detector module: slowslip/detector.py (causal ramp ending on the day, PRE 90 d; Slab2 sources at
  20/35/50 km every 25 km; local common-motion removal 300 km; clip 3; z>=5; 20 d / 300 km separation)
- Cascadia validation of the causal detector: output .cache/cascadia/causal_validation.json (two-sided original: 30/45 major, 0 FA)

- Cascadia causal validation: 35/45 major episodes, 3 FA of 60 (null 11.6 / 18.5, p<0.001); original two-sided 30/45, 0/35
- Global run: 3,283 stations, 1,660 Slab2 sources, 413 detections 2010-2026 (.cache/global/slowslip/: detections.csv,
  sources.csv, zmax.npz, run_info.json; detector sha256 b554002b...)
- PRE-REGISTERED 2026-12-11 06:21 UTC: results/slow_slip_preregistration.md (fingerprints of detector, detections, test code)
- RESULT (pre-registered): worldwide p = 0.44 (G 0.97; test 15 vs 9.7), power 75% at 2x; alarms hold 33 of 4,590 M5.5+.
- Sumatra lead (post hoc): 18 vs 5.8 over 2010-2023, date-shift 0/1000; SuGAr ends in NGL 2023-03-30.
  Replication 2005-2009 (pre-registered results/sumatra_replication_preregistration.md): 1 vs 3.07, p 0.91 -> not repeated (weak test).
- Report: results/slow_slip_test_report.md + slow_slip_test.png
- Step 3 (AI correction to strong ETAS, results/ai_catalog_preregistration.md): PASSED, M6+ 1.057 (1.012-1.110),
  M5.5+ 1.067, M7+ 1.049; over map 2.19x (M6+), 1.52x (M7+). Code aicat/grid.py; cache .cache/aicat/.
  Report results/ai_catalog_report.md + ai_catalog_test.png. Test years 2020-2026 now spent for model comparisons.

## Forecast test design (pre-registered)
- alarm: disk 150 km around detection source, weeks of the strong-ETAS grid (7 d from 2010-01-01) starting in (d, d+28]
- merge: detections in time order; if an active alarm within 300 km -> extend its end to d+28; else new alarm (disjoint disks)
- expected counts from the study's strong ETAS (FITS, score_fast._Strong): E[j,w] = Pt*CF[w]*(7*BG_j + sum_i F_ij KT_iw),
  F_ij = share of parent i's kernel (256 equal-mass quadrature pts, flat offsets as fin_kernel) inside disk j AND zone;
  KT_iw = k0 e^{a m'} pi D^-rho/rho * TI_i(week); BG_j same with Gaussian bg kernels (bw 30 km)
- zone frame: zone catalogs use shifted longitudes (zones[z]["L0"]); convert sources lon' = ((lon - L0 + 180) % 360) - 180
- G = (N_train+1)/(E_train+1) on 2010-2019 alarm weeks; test Delta ll = N_te log G - (G-1) E_te on 2020-2026
- null: 1,000 cyclic date shifts of all detections (60 d .. span-60 d), merge again, same G fit; p = (1+#>=)/(1001)
- primary Mt 5.5 (or zone mc if higher); secondary 6.0, 7.0; secondary subset: drop detections within 60 d after an M6+
  within 300 km (afterslip)
