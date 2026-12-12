# Blind validation in Cascadia: GPS alone recovers the slow-slip episodes

**Result.** Run on daily GPS only, with its threshold fixed in advance, the detector found 30 of the 45 major tremor episodes of 2010 to 2025 in northern Cascadia and raised no false alarms. With the detection dates shifted at random, the same rules find 6.7 major episodes and give 14.5 false alarms out of 35 (both p < 0.001, 2,000 shifts).

![GPS detections against the PNSN tremor record](cascadia_blind_validation.png)

**a**, PNSN tremor windows within 75 km of the source line (grey), by date and along-strike position. Blue dots: the 35 GPS detections, at their ramp-centre date and best-fitting source. Orange diamonds: the 15 major episodes (at least 1,000 windows) with no matching detection. **b**, the detection statistic, the largest robust z over 21 sources and 3 ramp lengths; dashed line, the threshold z = 5. **c**, share of tremor episodes detected, by episode size (k/n episodes); grey ticks, the share reached with randomly shifted detection dates.

## Data
- GPS: Nevada Geodetic Laboratory daily positions (IGS20), 356 stations downloaded in 45.5 to 50.8 N, 127 to 120.5 W; 285 with at least 3 years of data in 2010 to 2025. Equipment and earthquake steps from NGL's step list.
- Tremor: PNSN tremor catalogue, 725,542 windows in 2010 to 2025, of which 227,805 lie within 75 km of the source line. Used only after the detections were fixed.

## Detector
1. For each station, component and day, fit a line plus a ramp of 10, 20 or 40 days in a window reaching 45 days beyond the ramp on each side. Windows with a step, under 60% data, or data on one side only are skipped.
2. Stack the ramp amplitudes against the surface motion from thrust slip on 21 point sources (Okada), every 25 km along the 35 km depth contour from 46.0 to 50.0 N. The network mean is removed, so motion common to all stations cannot trigger it, and each station's standardized amplitude is clipped at 3.
3. Robust z per source and ramp length. A detection is a peak with z of at least 5, more than 20 days from a stronger one.

The first version had no clipping. 12 of its 43 detections came from single stations with bad stretches of data (RPT5 and RPT6 in 2018 reached z = 1,730). The clipping was chosen from the GPS alone, before any comparison with tremor, and no rule changed after the comparison.

## Validation rules (fixed before the comparison)
- Episode: days with at least 50 tremor windows in the strip, joined across gaps of up to 3 quiet days. Major: at least 1,000 windows. Minor: 300 to 999.
- Hit: a detection within 10 days of the episode and within 50 km of its tremor extent along strike (5th to 95th percentile).
- False alarm: no episode of at least 300 windows within 20 days.

## Results
| | GPS detector | Random date shifts (mean) |
|---|---|---|
| Major episodes found | 30 of 45 | 6.7 |
| Minor episodes found | 0 of 32 | 2.8 |
| False alarms | 0 of 35 | 14.5 |

- By episode size: 300 to 999 windows 0/32; 1k to 3k 12/25; 3k to 10k 16/18; over 10k 2/2.
- Timing: detection date minus the median date of nearby tremor, median +1.0 days (interquartile range -1.0 to +3.0).
- Location: median along-strike error 21 km; 91% within 50 km.

## Limits
- This is a validation, not a discovery: every event found is already in the tremor record.
- Episodes under about 1,000 tremor windows are not detected at this threshold.
- 6 of the 15 missed major episodes lie entirely north of 48.75 N (Vancouver Island), at the edge of the station box and of the source line.

## Files
- cascadia_gps_detections.csv: the 35 detections, with the tremor episode each matches.
- cascadia_tremor_episodes.csv: the 77 tremor episodes of at least 300 windows, with whether GPS found each.
